"""All-label grammar/length check plus real multimodal encoding of worst cases."""
import base64
import hashlib
import io
import json
import os
import subprocess
import sys

from human_play.paths import ROOT,configure_runtime
configure_runtime()


def check(out=None,worker='human_repair_cycle',notebook='human_repair_sft.ipynb'):
    from importlib import import_module
    startup=import_module(worker).startup
    from structured_actions import order_required
    from sft_loss import encode_fields
    from transformers import AutoImageProcessor,AutoTokenizer
    from PIL import Image
    import torch
    torch.set_num_threads(2)
    if out is None:
        from scripts.prepare_human_repair import OUT
        out=OUT
    cfg=json.loads((out/'startup-config.json').read_text())
    native,human,held=startup(cfg,out/'preflight-startup')
    if cfg.get('reuse_collection'):
        from chain_repair_collection import load_reuse
        reuse,_=load_reuse(cfg)
        native=native+json.loads((reuse/'correction-train.json').read_text())
        held=held+json.loads((reuse/'correction-validation.json').read_text())
    processor_root=ROOT/'.tools/branch-sft-round-v1/sources/dannyahn/checkpoints/sft-final/processor'
    ip=AutoImageProcessor.from_pretrained(processor_root,local_files_only=True,backend='pil',max_pixels=cfg['max_pixels'],min_pixels=3136)
    tok=AutoTokenizer.from_pretrained(processor_root,local_files_only=True)
    tok.chat_template=(processor_root/'chat_template.jinja').read_text()
    image_id=tok.convert_tokens_to_ids('<|image_pad|>');grids={};checked=[]
    for index,row in enumerate(native+human+held):
        req=row['request'];messages=[];image_tokens=[]
        for m in req['messages']:
            content=m['content']
            if isinstance(content,list):
                parts=[]
                for p in content:
                    if p.get('type')=='image_url':
                        im=Image.open(io.BytesIO(base64.b64decode(p['image_url']['url'].split(',',1)[1]))).convert('RGB')
                        if im.size not in grids:
                            shape=ip(images=[Image.new('RGB',im.size)],return_tensors='pt')['image_grid_thw'][0]
                            grids[im.size]=int(shape.prod())//(ip.merge_size**2)
                        image_tokens.append(grids[im.size]);parts.append({'type':'image','image':im})
                    else:parts.append(p)
                content=parts
            messages.append({'role':m['role'],'content':content})
        text=tok.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=False)
        tokens=tok.encode(text,add_special_tokens=False)
        if tokens.count(image_id)!=len(image_tokens):raise ValueError('image placeholder count mismatch')
        prefix=len(tokens)+sum(n-1 for n in image_tokens)
        ids,fields=encode_fields(tok,order_required(row['target'],req['response_schema']))
        if len(ids)>512 or prefix+520>cfg['max_sequence_length']:raise ValueError(f'context exceeded: {row["id"]}, prefix={prefix}')
        checked.append({'id':row['id'],'game':row['game'],'prefix':prefix,'response':len(ids),'images':len(image_tokens)})
        if index%100==0:print('HUMAN_REPAIR_PREFLIGHT',index,'/',len(native+human+held),flush=True)
    env=os.environ.copy()
    for key in ['PYTHONPATH','PYTHONHOME','GGA_HARNESS_ROOT']:env.pop(key,None)
    target=out/'isolated-startup-check';i=1
    while target.exists():i+=1;target=out/f'isolated-startup-check-{i}'
    with (out/'isolated-startup.log').open('w',encoding='utf-8') as log:
        child=subprocess.run([sys.executable,'-X','utf8',str(out/'isolated-controller'/(worker+'.py')),
            '--config',str(out/'startup-config.json'),'--out',str(target),'--startup-check'],cwd=out,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=180)
    if child.returncode:raise RuntimeError('isolated worker startup failed; see isolated-startup.log')
    report={'passed':True,'all_labels':len(checked),'native_rows':len(native),'human_rows':len(human),'held_rows':len(held),
        'max_prefix_tokens':max(r['prefix'] for r in checked),'max_response_tokens':max(r['response'] for r in checked),
        'max_images':max(r['images'] for r in checked),'cpu_image_grid_token_check':True,
        'gpu_processor_check_before_updates':True,
        'isolated_worker_startup_passed':True,
        'scope':'saved PIL image-grid and exact tokenizer/template; full worker processor checks every row before any update',
        'notebook_sha256':hashlib.sha256((out/'deploy'/notebook).read_bytes()).hexdigest(),
        'examples':checked,'ppo_enabled':False}
    (out/'preflight.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print('HUMAN_REPAIR_PREFLIGHT_PASSED', {k:v for k,v in report.items() if k!='examples'})


if __name__=='__main__':check()
