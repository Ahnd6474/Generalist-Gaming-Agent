"""Upload/submit exactly once; read-only monitor/download is a separate command."""
from __future__ import annotations
import argparse
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
OUT=ROOT/'.tools/human-mixed-sft-v1'
from scripts.kaggle_identity import api_for
from scripts.watch_branch_sft_round import dump,checked


def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def validate():
    import ast
    deployment=json.loads((OUT/'deployment.json').read_text(encoding='utf-8'))
    proof=json.loads((OUT/'preflight.json').read_text(encoding='utf-8'))
    if not proof['passed'] or proof['rejected']:raise ValueError('human/teacher grammar preflight failed')
    notebook=OUT/'deploy'/deployment.get('notebook_name','human-mixed-sft.ipynb')
    if proof['notebook_sha256']!=deployment['notebook_sha256'] or sha(notebook)!=deployment['notebook_sha256']:
        raise ValueError('notebook differs from preflight')
    if proof['human_manifest_sha256']!=deployment['human_manifest_sha256']:raise ValueError('human provenance changed')
    embedded=None
    if deployment.get('validate_embedded_sources'):
        nb=json.loads(notebook.read_text(encoding='utf-8'))
        code=next(''.join(c.get('source',[])) for c in nb['cells'] if ''.join(c.get('source',[])).startswith('SOURCES = '))
        embedded=ast.literal_eval(code.splitlines()[0].split(' = ',1)[1])
    for name,expected in deployment['source_files_sha256'].items():
        p=ROOT/'kaggle'/name
        # Notebook embeds decoded source text; compare that same representation
        # rather than Windows CRLF bytes against normalized LF notebook text.
        source=embedded[name] if embedded is not None else p.read_text(encoding='utf-8') if p.is_file() else None
        if source is not None and hashlib.sha256(source.encode()).hexdigest()!=expected:
            raise ValueError('tested notebook source changed: '+name)
    if sha(deployment['human_archive_path'])!=deployment['human_archive_sha256']:raise ValueError('human archive changed')
    if deployment['ppo_enabled'] is not False:raise ValueError('PPO must remain off')
    return deployment


def submit():
    d=validate();api=api_for('flowkite')
    if (OUT/'run-upload.json').exists():
        print('EXISTING_SUBMISSION',json.loads((OUT/'run-upload.json').read_text()),flush=True);return
    receipt=OUT/'dataset-upload.json'
    if not receipt.exists():
        intent=OUT/'dataset-upload-intent.json'
        if intent.exists():raise RuntimeError('ambiguous prior upload; inspect Dataset before retrying')
        dump(intent,{'dataset':d['dataset'],'archive_sha256':d['human_archive_sha256'],'automatic_duplicate_retry':False})
        result=api.dataset_create_new(d['upload_directory'],public=False,quiet=True,convert_to_csv=False)
        if getattr(result,'error',None):raise RuntimeError(result.error)
        dump(receipt,{'dataset':d['dataset'],'url':result.url,'private':True,'archive_sha256':d['human_archive_sha256']})
        print('HUMAN_DATASET_UPLOADED',result.url,flush=True)
    start=time.monotonic()
    while True:
        try:
            if str(api.dataset_status(d['dataset']))=='ready':break
        except Exception as error:
            if getattr(getattr(error,'response',None),'status_code',None) not in {403,429}:raise
        if time.monotonic()-start>1800:raise TimeoutError('Dataset processing not ready; no notebook submitted')
        print('WAITING_FOR_HUMAN_DATASET',flush=True);time.sleep(15)
    intent=OUT/'launch-intent.json'
    if intent.exists():raise RuntimeError('ambiguous notebook launch; inspect API before retrying')
    dump(intent,{'kernel':d['kernel'],'at':datetime.now(timezone.utc).isoformat(),'automatic_duplicate_retry':False})
    result=api.kernels_push(str(OUT/'deploy'),timeout='39600',acc='NvidiaRtxPro6000')
    if result.error:raise RuntimeError(result.error)
    saved={'kernel':d['kernel'],'url':result.url,'version':result.version_number,
        'submitted_at':datetime.now(timezone.utc).isoformat(),'max_seconds':39600,
        'gpu':'NvidiaRtxPro6000','internet':False,'ppo_enabled':False,'sft_optimizer_observed':False}
    dump(OUT/'run-upload.json',saved)
    status=json.loads(str(api.kernels_status(d['kernel']+'/'+str(result.version_number))))
    checked(OUT,'gpu-experiment',version=result.version_number,kernel_status=status,sft_optimizer_steps=0,
            before_completed=0,after_completed=0,expected_per_phase=76)
    print('HUMAN_MIXED_SFT_SUBMITTED',json.dumps(saved),flush=True)


def parse_log(path):
    from scripts.watch_branch_sft_round import parse_log as base
    data=base(path);events=[]
    for line in path.read_text(encoding='utf-8').splitlines():
        if line.startswith('data: '):
            try:events.append(json.loads(line[6:]))
            except ValueError:pass
    if not events:
        try:events=json.loads('\n'.join(s for s in path.read_text(encoding='utf-8').splitlines() if not s.startswith('SNAPSHOT_READ_ENDED ')))
        except ValueError:events=[]
    text=''.join(e.get('data','') for e in events);before=set();after=set()
    for line in text.splitlines():
        if line.startswith('HUMAN_SFT_PROGRESS '):
            try:data['sft_progress']=json.loads(line[len('HUMAN_SFT_PROGRESS '):])
            except ValueError:pass
        if line.startswith('GROUNDED_REAL_GAME '):
            try:
                r=json.loads(line[len('GROUNDED_REAL_GAME '):]);case=(r['game'],r['seed'])
                (before if r['arm']=='before-human' else after).add(case)
            except (ValueError,KeyError):pass
    data.update(before_completed=len(before),after_completed=len(after),expected_per_phase=76)
    return data


def monitor():
    from scripts.fetch_ui_training_result import fetch
    api=api_for('flowkite');receipt=json.loads((OUT/'run-upload.json').read_text())
    slug=receipt['kernel'].split('/')[1];version=receipt['version']
    for _ in range(750):
        try:
            status=json.loads(str(api.kernels_status(receipt['kernel']+'/'+str(version))))
            subprocess.run([sys.executable,'-X','utf8',str(ROOT/'scripts/fetch_ui_kaggle_logs.py'),
                '--slug',slug,'--gpu','--owner','flowkite','--profile','flowkite','--version',str(version),'--root',str(OUT)],
                cwd=ROOT,capture_output=True,timeout=35)
            log=OUT/'gpu-live.log';progress=parse_log(log) if log.exists() else {}
            checked(OUT,'gpu-experiment',version=version,kernel_status=status,**progress)
            if status.get('status') in {'COMPLETE','ERROR','CANCELLED','CANCELED','CANCEL_ACKNOWLEDGED'}:
                output=OUT/'output';prefix=json.loads((OUT/'deployment.json').read_text()).get('result_prefix','gga-human-mixed-results/')
                if status['status']=='COMPLETE':
                    for name in ['status.json','training-plan.json','sft-progress.json','comparison.json','analysis.md',
                                 'analysis.html','before.json','after.json','validation-before-sft.json','validation-after-sft.json']:
                        fetch(api,'flowkite',version,name,output/name,slug=slug,prefix=prefix)
                    for name in json.loads((OUT/'deployment.json').read_text()).get('extra_result_files',[]):
                        fetch(api,'flowkite',version,name,output/name,slug=slug,prefix=prefix)
                    folder=output/'checkpoints/sft-final'
                    fetch(api,'flowkite',version,'checkpoints/sft-final/checkpoint.json',folder/'checkpoint.json',slug=slug,prefix=prefix)
                    cert=json.loads((folder/'checkpoint.json').read_text())
                    for name,digest in cert['files_sha256'].items():
                        target=(folder/name).resolve()
                        if not target.is_relative_to(folder.resolve()):raise ValueError('unsafe checkpoint output')
                        fetch(api,'flowkite',version,'checkpoints/sft-final/'+name,target,digest,slug=slug,prefix=prefix)
                    checked(OUT,'finished',version=version,result=json.loads((output/'status.json').read_text()))
                return
        except Exception as error:
            dump(OUT/'monitor-error.json',{'type':type(error).__name__,'message':str(error).split('https://')[0][:500]})
        time.sleep(60)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--monitor',action='store_true');p.add_argument('--root',type=Path,default=OUT);a=p.parse_args()
    OUT=a.root.resolve()
    if not OUT.is_relative_to(ROOT/'.tools'):raise ValueError('project .tools run directory required')
    try:monitor() if a.monitor else submit()
    except Exception as error:
        checked(OUT,'blocked',error_type=type(error).__name__,reason=str(error).split('https://')[0][:500]);raise
