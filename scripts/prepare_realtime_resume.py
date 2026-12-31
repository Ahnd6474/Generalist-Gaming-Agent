"""Pin a75→84 SFT continuation, reuse48 baseline episodes, then native MSE/eval."""
import argparse
import ast
import copy
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys
import zipfile

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
OLD=ROOT/'.tools/realtime-repair-sft-v1';OUT=ROOT/'.tools/realtime-repair-resume-v2'
KERNEL='flowkite/gga-realtime-native-mse-resume';DATASET='flowkite/gga-realtime-mse-resume-input-v2'


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def dump(p,v):
    p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')


def fetch_baseline():
    from concurrent.futures import ThreadPoolExecutor
    import time
    import requests
    from scripts.kaggle_identity import api_for
    from scripts.fetch_ui_training_result import fetch
    api=api_for('flowkite');cache=OLD/'failed-output'
    names=['before.json','before-focused.json','validation-before-sft.json','fixed-loss-cases.json','environment.json']
    def get(name,expected=None):
        p=cache/name
        if p.is_file() and (not expected or sha(p)==expected):return
        for attempt in range(5):
            try:
                fetch(api,'flowkite',1,name,p,expected,slug='gga-realtime-native-mse-sft',prefix='gga-realtime-repair-results/');return
            except requests.HTTPError as error:
                if error.response.status_code!=429 or attempt==4:raise
                time.sleep(15*(attempt+1))
    for n in names:get(n)
    rows=json.loads((cache/'before.json').read_text())+json.loads((cache/'before-focused.json').read_text())
    selected=[r for r in rows if r['game'] in {'general_tower_v2','general_target_v1'}]
    folders=[f"{r['arm']}-{r['game']}-{r['seed']}" for r in selected]
    if len(folders)!=12:raise ValueError('expected12 baseline focus traces')
    for name in [f+'/'+n for f in folders for n in ['episode.json','transitions.jsonl']]:get(name)
    pictures=set()
    def discover(value,folder):
        if isinstance(value,str) and re.fullmatch(r'images/[a-f0-9]{64}\.(?:jpg|jpeg|png)',value):pictures.add(folder+'/'+value)
        elif isinstance(value,dict):
            for v in value.values():discover(v,folder)
        elif isinstance(value,list):
            for v in value:discover(v,folder)
    for folder in folders:
        for line in (cache/folder/'transitions.jsonl').read_text().splitlines():discover(json.loads(line),folder)
    missing={n for n in pictures if not (cache/n).is_file() or sha(cache/n)!=Path(n).stem}
    # Page signed output URLs once instead of issuing one authenticated API
    # download request per screenshot (which hits Kaggle's request-rate limit).
    from kagglesdk.kernels.types.kernels_api_service import ApiListKernelSessionOutputRequest
    urls={};token=None;prefix='gga-realtime-repair-results/'
    with api.build_kaggle_client() as client:
        for page in range(1000):
            if len(urls)==len(missing):break
            q=ApiListKernelSessionOutputRequest();q.user_name='flowkite';q.kernel_slug='gga-realtime-native-mse-sft'
            q.version_label=api._kernel_version_label('1');q.page_size=100
            if token:q.page_token=token
            for attempt in range(5):
                try:r=client.kernels.kernels_api_client.list_kernel_session_output(q);break
                except requests.HTTPError as error:
                    if error.response.status_code!=429 or attempt==4:raise
                    time.sleep(15*(attempt+1))
            for item in r.files or []:
                if item.file_name.startswith(prefix) and item.file_name[len(prefix):] in missing:urls[item.file_name[len(prefix):]]=item.url
            token=r.next_page_token
            if page%10==0:print('BASELINE_IMAGE_URLS',len(urls),len(missing),flush=True)
            if not token:break
            time.sleep(.5)
    if set(urls)!=missing:raise ValueError('baseline screenshots absent from source output')
    def download(name):
        response=requests.get(urls[name],timeout=90);response.raise_for_status();raw=response.content
        if len(raw)>5*1024**2 or hashlib.sha256(raw).hexdigest()!=Path(name).stem:raise ValueError('baseline image SHA differs')
        p=cache/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(raw)
    with ThreadPoolExecutor(max_workers=4) as pool:list(pool.map(download,sorted(urls)))
    OUT.mkdir(parents=True,exist_ok=True)
    dump(OUT/'baseline-retrieval.json',{'source_kernel':'flowkite/gga-realtime-native-mse-sft/1','episodes':48,
        'focus_traces':12,'public_images':len(pictures),'files':names+[f+'/'+n for f in folders for n in ['episode.json','transitions.jsonl']]+sorted(pictures)})
    print('BASELINE_RETRIEVED',len(pictures),'images',flush=True)


def prepare():
    from human_play.paths import configure_runtime
    configure_runtime()
    from realtime_repair_data import load_records
    from realtime_resume import training_schedule
    if (OUT/'deployment.json').exists():raise FileExistsError('preserve pinned resume deployment')
    prior=json.loads((OLD/'deployment.json').read_text());old_cfg=json.loads((OLD/'startup-config.json').read_text())
    records,validation,_=load_records(old_cfg);schedule,schedule_sha=training_schedule(records,old_cfg)
    if len(schedule)!=84:raise ValueError('original SFT schedule changed')
    checkpoint=OLD/'failed-output/checkpoints/sft-0075';cert=json.loads((checkpoint/'checkpoint.json').read_text())
    for name,digest in cert['files_sha256'].items():
        if sha(checkpoint/name)!=digest:raise ValueError('resume checkpoint changed')
    policy=json.loads((checkpoint/'policy.json').read_text())
    if policy['policy_version']!=1185:raise ValueError('checkpoint75 must be policy1185')
    progress=json.loads((checkpoint/'progress.json').read_text())['config']
    for k in ['sampling_seed','human_sft_epochs','minibatch_calls_per_rank','warmup_lr','human_manifest_sha256']:
        if progress[k]!=old_cfg[k]:raise ValueError('checkpoint schedule differs: '+k)
    stage=OUT/'input';shutil.copytree(OLD/'input',stage)
    resume=stage/'resume';shutil.copytree(checkpoint,resume/'checkpoint')
    retrieval=json.loads((OUT/'baseline-retrieval.json').read_text())
    for name in retrieval['files']:
        src=OLD/'failed-output'/name;target=resume/'before'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(src,target)
    shutil.copyfile(OLD/'selection.json',OUT/'selection.json')
    nb=json.loads((OLD/'deploy'/prior['notebook_name']).read_text())
    cell=next(c for c in nb['cells'] if ''.join(c.get('source',[])).startswith('SOURCES = '));text=''.join(cell['source'])
    original=ast.literal_eval(text.splitlines()[0].split(' = ',1)[1]);sources=dict(original)
    changed=['game_outcome_cycle.py','realtime_repair_cycle.py','target_motion_mse.py','realtime_resume.py']
    for n in changed:sources[n]=(ROOT/'kaggle'/n).read_text(encoding='utf-8')
    inference={n:hashlib.sha256(s.encode()).hexdigest() for n,s in original.items() if n not in changed}
    for n,d in inference.items():
        if hashlib.sha256(sources[n].encode()).hexdigest()!=d:raise ValueError('inference changed')
    # The nested evaluation view and motion predictor retain exactly the same
    # inference code. Only continuation, checkpoints and GT file loading differ.
    def nodes(source,names):
        return {n.name:hashlib.sha256(ast.dump(n,include_attributes=False).encode()).hexdigest()
            for n in ast.walk(ast.parse(source)) if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name in names}
    ast_proof={}
    for n,names in [('realtime_repair_cycle.py',{'PointEvaluationView','install'}),('target_motion_mse.py',{'predict','encode_public','TargetMotionHead'})]:
        old_nodes=nodes(original[n],names);new_nodes=nodes(sources[n],names)
        if old_nodes!=new_nodes:raise ValueError('inference behavior changed: '+n)
        ast_proof[n]=old_nodes
    dump(resume/'provenance.json',{'schema':'gga-realtime-resume-v1','source_kernel':retrieval['source_kernel'],
        'completed_batches':75,'total_batches':84,'schedule_sha256':schedule_sha,
        'baseline_weights_sha256':old_cfg['initial_trainable_sha256'],'baseline_config':progress,
        'resume_checkpoint_manifest_sha256':sha(resume/'checkpoint/checkpoint.json'),
        'inference_sources_sha256':inference,'inference_ast_sha256':ast_proof,
        'reuse_files_sha256':{p.relative_to(resume/'before').as_posix():sha(p) for p in (resume/'before').rglob('*') if p.is_file()},
        'optimizer_restored':True,'torch_cuda_rng_restored':True,'PPO_enabled':False})
    outer=json.loads((stage/'outcome-input-manifest.json').read_text())
    outer['files_sha256']={p.relative_to(stage).as_posix():sha(p) for p in stage.rglob('*') if p.is_file() and p.name!='outcome-input-manifest.json'}
    dump(stage/'outcome-input-manifest.json',outer)
    upload=OUT/'upload';upload.mkdir();archive=upload/'realtime-resume-input.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for p in stage.rglob('*'):
            if p.is_file():z.write(p,p.relative_to(stage).as_posix())
    with zipfile.ZipFile(archive) as z:
        if z.testzip():raise ValueError('resume archive CRC failed')
        for n,digest in outer['files_sha256'].items():
            if hashlib.sha256(z.read(n)).hexdigest()!=digest:raise ValueError('resume archive member changed')
    dump(upload/'dataset-metadata.json',{'id':DATASET,'title':'GGA Realtime MSE Resume Input V2','licenses':[{'name':'other'}],
        'description':'Private verified checkpoint75 + unchanged training data + reusable48 baseline episodes. PPO held.'})
    cfg=copy.deepcopy(prior['config']);cfg.update(resume_completed_batches=75,resume_policy_version=1185,
        resume_trainable_sha256=policy['trainable_sha256'],outcome_input_manifest_sha256=sha(stage/'outcome-input-manifest.json'),
        max_seconds=10800,evaluation_reserve_seconds=5100)
    cell['source']=('SOURCES = '+repr(sources)+'\n'+text.split('\n',1)[1]).splitlines(keepends=True)
    cell=next(c for c in nb['cells'] if c.get('id')=='branch-sft-config');old=''.join(cell['source'])
    suffix=old.split('\n',2)[2].replace("rglob('realtime-repair-input.zip')","rglob('realtime-resume-input.zip')")
    # Keep all original data/evaluation settings, but load the verified75-step
    # model+optimizer rather than the original1110 initialization.
    suffix=suffix.replace("initial_checkpoint=str(OUTCOME_INPUT/'selected-checkpoint')","initial_checkpoint=str(OUTCOME_INPUT/'resume/checkpoint')")
    if "OUTCOME_INPUT/'resume/checkpoint'" not in suffix:raise ValueError('resume checkpoint assignment not found')
    cell['source']=('CFG='+repr(cfg)+'\nARCHIVE_SHA='+repr(sha(archive))+'\n'+suffix).splitlines(keepends=True)
    for c in nb['cells']:
        if c['cell_type']=='code':
            code=''.join(c['source']).replace('/kaggle/working/gga-realtime-repair-results','/kaggle/working/gga-realtime-resume-results')
            compile(code,c.get('id','cell'),'exec');c.update(source=code.splitlines(keepends=True),outputs=[],execution_count=None)
    nb['cells'][0]['source']=['# Checkpoint75 continuation / native MSE / reused48 baselines\n',
        'Restore policy1185 and optimizer/RNG; train only9 remaining SFT batches, then coordinate MSE. Reuse fixed baseline results. PPO held.\n']
    name='realtime-resume-sft.ipynb';dump(OUT/'deploy'/name,nb);shutil.copyfile(OUT/'deploy'/name,ROOT/'kaggle'/name)
    km=json.loads((OLD/'deploy/kernel-metadata.json').read_text());km.update(id=KERNEL,title='GGA Realtime Native MSE Resume',code_file=name,
        dataset_sources=['flowkite/gga-ui-expansion-training-v1','flowkite/gga-ui-expansion-dependencies-v1',DATASET])
    dump(OUT/'deploy/kernel-metadata.json',km)
    for n,s in sources.items():
        p=OUT/'isolated-controller'/n;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(s,encoding='utf-8',newline='\n')
    dump(OUT/'startup-config.json',{**cfg,'runtime':old_cfg['runtime'],'retention_data':old_cfg['retention_data'],
        'outcome_input':str(stage),'initial_checkpoint':str(stage/'resume/checkpoint')})
    d={**prior,'kernel':KERNEL,'dataset':DATASET,'notebook_name':name,'config':cfg,'notebook_sha256':sha(OUT/'deploy'/name),
        'upload_directory':str(upload),'human_archive_path':str(archive),'human_archive_sha256':sha(archive),
        'input_manifest_sha256':cfg['outcome_input_manifest_sha256'],'source_files_sha256':{n:hashlib.sha256(s.encode()).hexdigest() for n,s in sources.items()},
        'result_prefix':'gga-realtime-resume-results/'}
    dump(OUT/'deployment.json',d);print('REALTIME_RESUME_PREPARED',archive.stat().st_size,'bytes',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--fetch',action='store_true');a=p.parse_args()
    fetch_baseline() if a.fetch else prepare()
