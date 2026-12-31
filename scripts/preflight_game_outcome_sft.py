"""Check exact notebook/worker, weighted training sources and fixed loss panels."""
import ast
import base64
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from human_play.paths import configure_runtime
configure_runtime()
from scripts.prepare_game_outcome_sft import OUT
from human_sft_data import sha
from human_play.tower_bursts import dump


def check(root=OUT,*,data_loader=None,entrypoint='game_outcome_cycle.py'):
    OUT=Path(root)
    from game_outcome_cycle import load_records,row_record
    from structured_actions import validate_target,order_required
    from agent_runtime import format_request,canonical_target
    from transformers import AutoImageProcessor,AutoTokenizer
    from PIL import Image
    from context_budget import encode_with_budget
    from sft_loss import encode_fields
    import torch
    torch.set_num_threads(2)
    deployment=json.loads((OUT/'deployment.json').read_text());cfg=json.loads((OUT/'startup-config.json').read_text())
    records,validation,plan=(data_loader or load_records)(cfg)
    notebook=OUT/'deploy'/deployment['notebook_name'];nb=json.loads(notebook.read_text())
    if sha(notebook)!=deployment['notebook_sha256']:raise ValueError('notebook changed')
    sources=ast.literal_eval(next(''.join(c['source']).splitlines()[0].split(' = ',1)[1] for c in nb['cells']
        if ''.join(c.get('source',[])).startswith('SOURCES = ')))
    for name,digest in deployment['source_files_sha256'].items():
        if hashlib.sha256(sources[name].encode()).hexdigest()!=digest or sha(OUT/'isolated-controller'/name)!=digest:
            raise ValueError('controller source changed: '+name)
    for cell in nb['cells']:
        if cell['cell_type']=='code':compile(''.join(cell['source']),cell.get('id','cell'),'exec')
    if sha(deployment['human_archive_path'])!=deployment['human_archive_sha256']:raise ValueError('Input ZIP changed')
    errors=[];seen=set();packing={}
    def size(row):return sum(len(str(p)) for m in row['messages'] for p in m['content'])
    for row,root,origin,*_ in records+validation:
        key=(row['id'],str(root))
        if key in seen:continue
        seen.add(key)
        try:
            request={'response_schema':row['response_schema']} if row.get('interaction_harness') else format_request({'messages':row['messages'],'metadata':{'agent_role':row['role']}})
            validate_target(canonical_target(row['target']),request['response_schema'])
        except Exception as error:errors.append({'id':row['id'],'reason':str(error)[:300]})
        group=(row['game'],origin)
        if group not in packing or size(row)>size(packing[group][0]):packing[group]=(row,root)
        if row['game']=='general_memory_v1' and origin=='outcome-human':packing[key]=(row,root)
        if origin=='goal-chain-correction' and row.get('public_evidence',{}).get('used_returned_center'):packing[key]=(row,root)
    processor_path=ROOT/'.tools/branch-sft-round-v1/sources/flowkite/checkpoints/sft-final/processor'
    # This local CPU environment has no torchvision/video processor. Count
    # still-image grid tokens with the saved PIL processor + exact Qwen chat
    # template/tokenizer; do not pretend the Linux GPU processor was loaded.
    image_processor=AutoImageProcessor.from_pretrained(processor_path,local_files_only=True,backend='pil',max_pixels=cfg['max_pixels'],min_pixels=3136)
    tokenizer=AutoTokenizer.from_pretrained(processor_path,local_files_only=True)
    tokenizer.chat_template=(processor_path/'chat_template.jinja').read_text(encoding='utf-8')
    def still_image_token_estimate(request):
        messages=[];images=[]
        for message in request['messages']:
            content=message['content']
            if isinstance(content,list):
                parts=[]
                for part in content:
                    if part['type']=='image_url':
                        images.append(Image.open(io.BytesIO(base64.b64decode(part['image_url']['url'].split(',',1)[1]))).convert('RGB'))
                        parts.append({'type':'image'})
                    elif part['type']=='text':parts.append(part)
                content=parts
            messages.append({'role':message['role'],'content':content})
        text=tokenizer.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=False)
        if images:
            grids=image_processor(images=images,return_tensors='pt')['image_grid_thw']
            for grid in grids:
                n=int(grid.prod())//image_processor.merge_size**2
                text=text.replace('<|image_pad|>','<|cpu_image_placeholder|>'*n,1)
            text=text.replace('<|cpu_image_placeholder|>','<|image_pad|>')
        return tokenizer(text,return_tensors='pt',add_special_tokens=False)
    packed=[]
    for row,root in packing.values():
        record=row_record(row,root);request=record['request'];request['max_tokens']=512
        inputs=encode_with_budget(request,still_image_token_estimate,cfg['max_sequence_length'])
        target=order_required(record['target'],request['response_schema']);tokens,_=encode_fields(tokenizer,target)
        n=inputs['input_ids'].shape[-1]
        if len(tokens)>512 or n+len(tokens)+8>cfg['max_sequence_length']:raise ValueError('packed target/context overflow')
        packed.append({'id':row['id'],'game':row['game'],'prompt_tokens':n,'target_tokens':len(tokens)})
    dump(OUT/'packed-context-check.json',{'cases':packed,'model_weights_loaded':False,
        'scope':'CPU still-image grid/tokenizer estimate for selected Memory rows, all new grounded UI clicks and longest text requests per game/source; Linux full processor not run locally',
        'max_prompt_tokens':max(r['prompt_tokens'] for r in packed),'max_target_tokens':max(r['target_tokens'] for r in packed)})
    env=os.environ.copy()
    for name in ['PYTHONPATH','PYTHONHOME','GGA_HARNESS_ROOT']:env.pop(name,None)
    env.update(RANK='0',WORLD_SIZE='1',LOCAL_RANK='0')
    child=OUT/'isolated-controller'/entrypoint;output=OUT/'startup-check-output'
    attempt=1
    while output.exists():
        attempt+=1;output=OUT/f'startup-check-output-{attempt}'
    command=[sys.executable,'-X','utf8',str(child),'--config',str(OUT/'startup-config.json'),'--out',str(output),'--startup-check']
    with (OUT/'startup-worker.log').open('w',encoding='utf-8') as log:
        result=subprocess.run(command,cwd=OUT,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=180)
    if result.returncode:raise RuntimeError('exact isolated worker failed; see startup-worker.log')
    startup=json.loads((output/'startup-check.json').read_text())
    if not startup['passed'] or startup['records']!=len(records):raise ValueError('worker source counts differ')
    proof={'passed':not errors,'rejected':errors,'training_plan':plan,'validation_rows':len(validation),
        'planned_optimizer_steps':cfg['human_sft_epochs']*((len(records)+cfg['minibatch_calls_per_rank']-1)//cfg['minibatch_calls_per_rank']),
        'human_manifest_sha256':cfg['human_manifest_sha256'],'notebook_sha256':sha(notebook),
        'isolated_worker_startup_passed':True,'fresh_process':True,'packed_context_cases':len(packed),
        'scope':'exact artifact/source/data/grammar checks and sampled CPU still-image token estimates; full GPU processor deferred to actual worker before updates',
        'ppo_enabled':False}
    dump(OUT/'preflight.json',proof)
    print(json.dumps(proof,ensure_ascii=False,indent=2),flush=True)
    if errors:raise ValueError('concrete SFT preparation rejected')


if __name__=='__main__':check()
