"""Wait for the exact evaluation, select verified weights, launch once and monitor.

User-authorized continuation only. No browser, cancellations, submissions to a
competition, account switching, duplicate GPU retries or PPO.
"""
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.prepare_curated_followup import OUT,prepare,dump,sha
from scripts.kaggle_identity import api_for
from scripts.fetch_ui_training_result import fetch
from scripts.select_branch_sft_start import select

SOURCE='flowkite/gga-efficient-model-sft/1'
CPU=ROOT/'.tools/lora-compat/venv/Scripts/python.exe'


def choose(report):
    if len(report.get('before',[]))!=76 or len(report.get('after',[]))!=76 or len(report.get('games',[]))!=38:
        raise ValueError('all38x2 source evaluations must finish')
    return select({'efficient-source':report})


def progress(root):
    # Monitor only actual source reports; polling itself is not a worker beat.
    path=ROOT/'.tools/efficient-model-sft-v1/round-state.json'
    d=json.loads(path.read_text()) if path.is_file() else {}
    return {'observed_at':d.get('checked_at'),'after_completed':d.get('after_completed'),
        'sft_steps':d.get('sft_progress',{}).get('optimizer_steps')}


def command(*args):
    subprocess.run([str(CPU),'-X','utf8','-u',*map(str,args)],cwd=ROOT,check=True)


def download(api,name,path,expected=None):
    for attempt in range(8):
        try:
            fetch(api,'flowkite',1,name,path,expected,slug='gga-efficient-model-sft',prefix='gga-model-tool-results/')
            time.sleep(1)
            return
        except Exception as error:
            status=getattr(getattr(error,'response',None),'status_code',None)
            if status not in {404,429,500,502,503,504} and attempt>=2:raise
            if attempt==7:raise
            retry_after=getattr(getattr(error,'response',None),'headers',{}).get('Retry-After')
            delay=min(60,int(retry_after)) if retry_after and str(retry_after).isdigit() else min(60,5*(attempt+1))
            time.sleep(delay)


def select_checkpoint(api):
    folder=OUT/'source-evaluation';folder.mkdir(exist_ok=True)
    download(api,'comparison.json',folder/'comparison.json');download(api,'status.json',folder/'status.json')
    report=json.loads((folder/'comparison.json').read_text());choice=choose(report)
    phase=choice['selected']['runs'][0]['phase']
    checkpoint=(ROOT/'.tools/grounded-resume-source-v1/source/checkpoints/sft-final') if phase=='before' else folder/'checkpoints/sft-final'
    if phase=='after':
        download(api,'checkpoints/sft-final/checkpoint.json',checkpoint/'checkpoint.json')
        cert=json.loads((checkpoint/'checkpoint.json').read_text())
        for name,digest in cert['files_sha256'].items():
            path=(checkpoint/name).resolve()
            if not path.is_relative_to(checkpoint.resolve()):raise ValueError('unsafe source checkpoint member')
            download(api,'checkpoints/sft-final/'+name,path,digest)
    cert=json.loads((checkpoint/'checkpoint.json').read_text())
    for name,digest in cert['files_sha256'].items():
        path=(checkpoint/name).resolve()
        if not path.is_relative_to(checkpoint.resolve()) or sha(path)!=digest:raise ValueError('selected checkpoint failed integrity')
    info=json.loads((checkpoint/'policy.json').read_text())
    if info['trainable_sha256']!=choice['selected']['trainable_sha256']:raise ValueError('report/weight identity mismatch')
    selection={**choice,'policy_version':info['policy_version'],'trainable_sha256':info['trainable_sha256'],
        'checkpoint':str(checkpoint),'checkpoint_manifest_sha256':sha(checkpoint/'checkpoint.json'),
        'all_checkpoint_files_verified':True,'source_kernel':SOURCE,'source_kernel_status':'COMPLETE',
        'complete_evaluation_cases':76,'source_comparison_sha256':sha(folder/'comparison.json'),
        'selected_after_complete_evaluation':True,'new_eval_seeds':[2925101,2925102]}
    dump(OUT/'selection.json',selection)
    return selection


def parse_followup(path):
    from scripts.watch_branch_sft_round import parse_log as base
    data=base(path);events=[]
    for line in path.read_text(encoding='utf-8').splitlines():
        if line.startswith('data: '):
            try:events.append(json.loads(line[6:]))
            except ValueError:pass
    if not events:
        try:events=json.loads('\n'.join(l for l in path.read_text(encoding='utf-8').splitlines() if not l.startswith('SNAPSHOT_READ_ENDED ')))
        except ValueError:events=[]
    combined=''.join(e.get('data','') for e in events)
    data['input_verified']='CURATED_INPUT_VERIFIED ' in combined
    data['worker_startup_passed']='CURATED_STARTUP_CHECK_OK ' in combined
    for line in combined.splitlines():
        if line.startswith('ALLOCATED_GPU '):data['allocated_gpu']=line[len('ALLOCATED_GPU '):]
    cases={name:set() for name in ['before-human','after-human','before-focused','after-focused']}
    for line in combined.splitlines():
        if line.startswith('HUMAN_SFT_PROGRESS '):data['sft_progress']=json.loads(line.split(' ',1)[1])
        if line.startswith('GROUNDED_REAL_GAME '):
            row=json.loads(line.split(' ',1)[1])
            if row['arm'] in cases:cases[row['arm']].add((row['game'],row['seed']))
    data.update(before_completed=len(cases['before-human']),after_completed=len(cases['after-human']),
        focus_before_completed=len(cases['before-focused']),focus_after_completed=len(cases['after-focused']),
        expected_per_phase=76,focus_expected_per_phase=8)
    return data


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    lock=OUT/'continuation-lock.json'
    if lock.exists():raise RuntimeError('continuation already claimed; inspect its process/state before restarting')
    with lock.open('x',encoding='utf-8') as f:json.dump({'pid':os.getpid(),'source':SOURCE,'automatic_duplicate_retry':False},f)
    api=api_for('flowkite')
    try:
        while not (OUT/'run-upload.json').is_file():
            try:state=json.loads(str(api.kernels_status(SOURCE)))
            except Exception as error:
                status=getattr(getattr(error,'response',None),'status_code',None)
                if status in {401,403}:raise
                dump(OUT/'continuation-state.json',{'phase':'waiting-read-only-status-retry',
                    'checked_at':datetime.now(timezone.utc).isoformat(),'error_type':type(error).__name__,
                    'source_progress':progress(OUT),'ppo_enabled':False,'new_gpu_launched':False})
                print('SOURCE_STATUS_RETRY',type(error).__name__,flush=True)
                time.sleep(30);continue
            dump(OUT/'continuation-state.json',{'phase':'waiting-for-source-evaluation','checked_at':datetime.now(timezone.utc).isoformat(),
                'source_status':state,'source_progress':progress(OUT),'ppo_enabled':False,'new_gpu_launched':False})
            if state.get('status')=='COMPLETE':break
            if state.get('status') not in {'RUNNING','QUEUED'}:raise RuntimeError('source evaluation did not finish successfully')
            print('WAITING_FOR_FULL_EVALUATION',progress(OUT),flush=True);time.sleep(60)
        if not (OUT/'run-upload.json').is_file():
            selection=select_checkpoint(api)
            dump(OUT/'continuation-state.json',{'phase':'selected-preparing-sft','policy':selection['policy_version'],'ppo_enabled':False})
            prepare();command('-m','scripts.preflight_curated_followup','--final')
        import scripts.run_human_mixed_sft as runner
        runner.OUT=OUT
        if not (OUT/'run-upload.json').is_file():runner.submit()
        dump(OUT/'continuation-state.json',{'phase':'submitted-monitoring','run':json.loads((OUT/'run-upload.json').read_text()),'ppo_enabled':False})
        runner.parse_log=parse_followup;runner.monitor()
    except BaseException as error:
        dump(OUT/'continuation-state.json',{'phase':'blocked','error_type':type(error).__name__,
            'reason':str(error).split('https://')[0][:500],'ppo_enabled':False,'automatic_retry_of_mutations':False})
        raise


if __name__=='__main__':main()
