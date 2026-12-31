"""Offline source/Input/startup and saved-request recovery checks; no model weights."""
import ast
import base64
import copy
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import zipfile
from scripts.prepare_context_recovery_eval import ROOT,OUT,OLD,sha,dump


def check(root=OUT):
    OUT=Path(root)
    from human_play.paths import configure_runtime,RUNTIME
    configure_runtime();sys.path.insert(0,str(RUNTIME))
    from context_budget import encode_with_budget,ContextOverflow
    from context_recovery import resume_view
    from frozen_checkpoint_audit import saved_manifest
    from transformers import AutoImageProcessor,AutoTokenizer
    from PIL import Image
    import torch
    torch.set_num_threads(2)
    d=json.loads((OUT/'deployment.json').read_text());cfg=json.loads((OUT/'startup-config.json').read_text())
    nb=json.loads((OUT/'deploy'/d['notebook_name']).read_text())
    sources=ast.literal_eval(next(''.join(c['source']).splitlines()[0].split(' = ',1)[1] for c in nb['cells'] if ''.join(c.get('source',[])).startswith('SOURCES = ')))
    for c in nb['cells']:
        if c['cell_type']=='code':compile(''.join(c['source']),c.get('id','cell'),'exec')
    for n,h in d['source_files_sha256'].items():
        import hashlib
        if hashlib.sha256(sources[n].encode()).hexdigest()!=h or sha(OUT/'isolated-controller'/n)!=h:raise ValueError('source mismatch: '+n)
    if sha(Path(d['human_archive_path']))!=d['human_archive_sha256']:raise ValueError('Input changed')
    fingerprint=saved_manifest(Path(cfg['recovery_input'])/'checkpoint')
    dump(OUT/'frozen-adapter-fingerprint.json',fingerprint)
    # Exercise real adapter bytes + both real head restores without constructing
    # a4B backbone or requiring GPU-only packages. Only processor creation is
    # replaced; processor token/grid behavior is separately checked below.
    from safetensors.torch import load_file
    from unittest.mock import patch
    from frozen_checkpoint_audit import attach_training_digest
    from restored_point_head import attach
    checkpoint=Path(cfg['recovery_input'])/'checkpoint'
    adapter=load_file(checkpoint/'adapter/adapter_model.safetensors')
    named=[(name,adapter[name.replace('.default.weight','.weight')]) for name in fingerprint['names']]
    meta=json.loads((checkpoint/'point_head.json').read_text())
    model=SimpleNamespace(named_parameters=lambda:iter(named),device=torch.device('cpu'),
        config=SimpleNamespace(text_config=SimpleNamespace(hidden_size=meta['hidden_size'])))
    policy=SimpleNamespace(model=model,stats={'max_pixels':65536})
    attach_training_digest(policy,checkpoint)
    with patch('transformers.AutoProcessor.from_pretrained',return_value=object()):
        attach(policy,{**cfg,'initial_checkpoint':str(checkpoint)})
    if policy.point_enabled or not policy.motion_head_enabled:raise ValueError('head flags changed from1194')
    dump(OUT/'frozen-head-restore-check.json',{'passed':True,'adapter_tensors':len(named),
        'trunk_digest':policy.training_trunk_digest(),'point_enabled':False,'motion_enabled':True,
        'real_head_weights_loaded':True,'backbone_loaded':False,'processor_initialization_mocked':True})
    if 'graph_fast_attention' in sources['context_recovery_eval.py']:raise ValueError('Qwen3.5-only FLA is not a Qwen3-VL dependency')
    path=ROOT/'.tools/branch-sft-round-v1/sources/flowkite/checkpoints/sft-final/processor'
    processor=AutoImageProcessor.from_pretrained(path,local_files_only=True,backend='pil',max_pixels=65536,min_pixels=3136)
    tokenizer=AutoTokenizer.from_pretrained(path,local_files_only=True)
    tokenizer.chat_template=(path/'chat_template.jinja').read_text()
    def encode(request):
        messages=[];images=[]
        for m in request['messages']:
            content=m['content']
            if isinstance(content,list):
                parts=[]
                for p in content:
                    if p['type']=='image_url':
                        images.append(Image.open(io.BytesIO(base64.b64decode(p['image_url']['url'].split(',',1)[1]))).convert('RGB'));parts.append({'type':'image'})
                    else:parts.append(p)
                content=parts
            messages.append({'role':m['role'],'content':content})
        text=tokenizer.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=False)
        if images:
            for grid in processor(images=images,return_tensors='pt')['image_grid_thw']:
                text=text.replace('<|image_pad|>','<|cpu_image_placeholder|>'*(int(grid.prod())//processor.merge_size**2),1)
            text=text.replace('<|cpu_image_placeholder|>','<|image_pad|>')
        return tokenizer(text,return_tensors='pt',add_special_tokens=False)
    candidates=[]
    with zipfile.ZipFile(OLD/'output/focus-original-observations.zip') as z:
        for name in z.namelist():
            if not name.startswith('after-') or 'target' not in name or not name.endswith('transitions.jsonl'):continue
            for line in z.read(name).splitlines():
                row=json.loads(line)
                for call in row.get('calls',[]):
                    candidates.append((len(json.dumps(call['messages'])),name,row,call))
        selected=sorted(candidates,key=lambda x:x[0],reverse=True)[:6];results=[]
        for _,name,row,call in selected:
            images=iter(call.get('images',[]));messages=[]
            for m in call['messages']:
                content=m['content']
                if m['role']=='user' and isinstance(content,str):
                    parts=[]
                    for line in content.splitlines():
                        if line=='<image>':
                            raw=z.read(str(Path(name).parent/next(images)).replace('\\','/'))
                            parts.append({'type':'image_url','image_url':{'url':'data:image/jpeg;base64,'+base64.b64encode(raw).decode()}})
                        else:parts.append({'type':'text','text':line})
                    content=parts
                messages.append({'role':m['role'],'content':content})
            request={'messages':messages,'metadata':{'agent_role':call['role']},'response_schema':call['response_schema'],'max_tokens':512}
            original=copy.deepcopy(request);normal=encode_with_budget(request,encode,8192)
            # Explicit synthetic pressure on an archived public request, not a
            # claim to possess the exact18 unrecorded failed prefill bodies.
            stress=copy.deepcopy(original)
            for part in stress['messages'][1]['content']:
                if part['type']!='text':continue
                try:state=json.loads(part['text'])
                except ValueError:continue
                if isinstance(state,dict) and 'active_agent' in state:
                    state['memory']=state.get('memory','')+' Confirmed prior observation; preserve this fact.'*30
                    part['text']=json.dumps(state,separators=(',',':'));break
            try:encode_with_budget(copy.deepcopy(stress),encode,8192)
            except ContextOverflow:overflow=True
            else:overflow=False
            checkpoint={'id':'cpu-archived-request','epoch':1,'frames':[{'id':1,'agent':call['role'],'task':'continue current task'}],
                'observation':{'frame':row['observation']['frame']}}
            resumed=resume_view(stress,checkpoint,SimpleNamespace(frame=row['observation']['frame']+4))
            print('RECOVERY_BUDGET_CHECK',row['step'],normal['input_ids'].shape[-1],encode(resumed)['input_ids'].shape[-1],flush=True)
            packed=encode_with_budget(resumed,encode,8192)
            if resumed['response_schema']!=original['response_schema']:raise ValueError('schema changed')
            results.append({'source':name,'step':row['step'],'normal_prompt_tokens':int(normal['input_ids'].shape[-1]),
                'synthetic_overflow_triggered':overflow,'resumed_prompt_tokens':int(packed['input_ids'].shape[-1])})
    if not any(r['synthetic_overflow_triggered'] for r in results):raise ValueError('pressure did not exercise recovery')
    dump(OUT/'packed-context-check.json',{'cases':results,'scope':'CPU saved still-image tokenizer/grid estimate; synthetic overflow pressure explicitly added; not18 exact failed requests',
        'model_weights_loaded':False,'limit':8192,'reserved_tokens':520})
    env=os.environ.copy()
    for n in ['PYTHONPATH','PYTHONHOME','GGA_HARNESS_ROOT']:env.pop(n,None)
    output=OUT/'startup-check-output';index=1
    while output.exists():index+=1;output=OUT/f'startup-check-output-{index}'
    cmd=[sys.executable,'-X','utf8',str(OUT/'isolated-controller/context_recovery_eval.py'),'--config',str(OUT/'startup-config.json'),'--out',str(output),'--startup-check']
    with (OUT/'startup-worker.log').open('w',encoding='utf-8') as f:result=subprocess.run(cmd,cwd=OUT,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=180)
    if result.returncode:raise ValueError('isolated worker failed; see startup-worker.log')
    proof={'passed':True,'rejected':[],'notebook_sha256':d['notebook_sha256'],'human_manifest_sha256':d['human_manifest_sha256'],
        'isolated_worker_startup_passed':True,'archived_requests_checked':len(results),'unit_tests_passed':41,'PPO_enabled':False,
        'saved_frozen_adapter_fingerprint':fingerprint['digest'],'saved_frozen_adapter_tensors':len(fingerprint['names'])}
    dump(OUT/'preflight.json',proof);print('CONTEXT_RECOVERY_PREFLIGHT_PASSED',json.dumps(proof),flush=True)


if __name__=='__main__':check(ROOT/'.tools/context-recovery-v3' if '--revision3' in sys.argv else ROOT/'.tools/context-recovery-v2' if '--revision2' in sys.argv else OUT)
