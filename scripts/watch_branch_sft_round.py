"""Bounded authorized handoff: finish evaluation, select, launch SFT, fetch report.

Does not cancel existing jobs, make competition submissions, or run PPO.
Launch intent prevents an ambiguous request from creating a duplicate session.
"""
import argparse
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.kaggle_identity import api_for
from scripts.fetch_ui_training_result import fetch


def dump(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.partial');tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');tmp.replace(path)


def checked(root,phase,**values):
    data={'phase':phase,'checked_at':datetime.now(timezone.utc).isoformat(),'ppo_enabled':False,**values}
    receipt=root/'run-upload.json'
    if phase=='gpu-experiment' and values.get('kernel_status',{}).get('status')=='QUEUED' and receipt.is_file():
        submitted=json.loads(receipt.read_text()).get('submitted_at')
        data['allocation_watch']=allocation_watch(submitted,datetime.now(timezone.utc),values.get('latest_log_seconds',0))
    dump(root/'round-state.json',data);print('BRANCH_ROUND_STATE',json.dumps(data,ensure_ascii=False),flush=True)


def allocation_watch(submitted,now,log_seconds):
    elapsed=max(0,(now-datetime.fromisoformat(submitted)).total_seconds()) if submitted else None
    return {'worker_assignment_confirmed':False,'seconds_since_submission':elapsed,
        'no_progress_warning':bool(elapsed is not None and elapsed>=1800 and not log_seconds),
        'warning_threshold_seconds':1800,'threshold_is_local_heuristic_not_kaggle_expiry':True,
        'status_poll_is_not_worker_heartbeat':True,'automatic_resubmission':False}


def command(*args,default_identity=False):
    env=os.environ.copy()
    if default_identity:
        for key in ['KAGGLE_CONFIG_DIR','KAGGLE_API_TOKEN','KAGGLE_TOKEN','KAGGLE_USERNAME','KAGGLE_KEY']:env.pop(key,None)
    subprocess.run([sys.executable,'-X','utf8',*map(str,args)],cwd=ROOT,env=env,check=True)


def parse_log(path):
    events=[];raw=path.read_text(encoding='utf-8')
    for line in raw.splitlines():
        if line.startswith('data: '):
            try:events.append(json.loads(line[6:]))
            except ValueError:pass
    if not events:
        try:events=json.loads('\n'.join(l for l in raw.splitlines() if not l.startswith('SNAPSHOT_READ_ENDED ')))
        except ValueError:events=[]
    text=''.join(e.get('data','') for e in events);before=set();after=set();latest={};errors=[];reused_before=0
    for line in text.splitlines():
        for tag,key in [('BRANCH_SFT_DATA_GATE ','data_quality'),('BRANCH_SFT_PROGRESS ','sft_progress')]:
            if line.startswith(tag):
                try:latest[key]=json.loads(line[len(tag):])
                except ValueError:pass
        if line.startswith('GROUNDED_REAL_GAME '):
            try:
                value=json.loads(line[len('GROUNDED_REAL_GAME '):]);case=(value['game'],value['seed'])
                (after if value['arm']=='after-branch' else before).add(case)
            except (ValueError,KeyError):pass
        if line.startswith(('RuntimeError:','ValueError:','AssertionError:','ModuleNotFoundError:')):errors.append(line[:1000])
        if line.startswith('LANGUAGE_LORA_SCOPE_OK '):latest['model_loaded']=True
        if line.startswith('BRANCH_SFT_BEFORE_REUSED '):reused_before=int(line.split()[-1])
    return {'before_completed':max(len(before),reused_before),'before_reused':bool(reused_before),
            'after_completed':len(after),'expected_per_phase':76,
            'latest_log_seconds':max((e.get('time',0) for e in events),default=0),'errors_in_log':errors[-6:],**latest}


def monitor(api,root,version,*,slug='gga-failure-branch-sft',prefix='gga-branch-sft-results/'):
    started=time.monotonic()
    while time.monotonic()-started<12*3600:
        try:
            status=json.loads(str(api.kernels_status('flowkite/'+slug+'/'+str(version))))
            subprocess.run([sys.executable,'-X','utf8',str(ROOT/'scripts/fetch_ui_kaggle_logs.py'),
                '--slug',slug,'--gpu','--owner','flowkite','--profile','flowkite','--version',str(version),
                '--root',str(root)],cwd=ROOT,capture_output=True,timeout=35)
            snapshot=root/'gpu-live.log';progress=parse_log(snapshot) if snapshot.exists() else {}
            checked(root,'gpu-experiment',version=version,kernel_status=status,**progress)
            if status.get('status') in {'COMPLETE','ERROR','CANCELLED','CANCELED','CANCEL_ACKNOWLEDGED'}:
                if status.get('status')!='COMPLETE':return
                output=root/'output'
                fetch(api,'flowkite',version,'status.json',output/'status.json',slug=slug,prefix=prefix)
                final=json.loads((output/'status.json').read_text())
                names=['data-quality.json','collection-summary.json','correction-train.json','correction-validation.json']
                if slug=='gga-branch-recovery-sft':
                    names+=['before.json','training-clock-parity.json','reuse-summary.json','before-reuse.json','split-audit.json']
                if final.get('sft_executed'):names+=['comparison.json','analysis.md','analysis.html','sft-progress.json',
                    'retention-summary.json','training-plan.json','validation-before-sft.json','validation-after-sft.json']
                for name in names:fetch(api,'flowkite',version,name,output/name,slug=slug,prefix=prefix)
                if final.get('sft_executed'):
                    folder=output/'checkpoints/sft-final'
                    fetch(api,'flowkite',version,'checkpoints/sft-final/checkpoint.json',folder/'checkpoint.json',slug=slug,prefix=prefix)
                    cert=json.loads((folder/'checkpoint.json').read_text())
                    for name,digest in cert['files_sha256'].items():
                        target=(folder/name).resolve()
                        if not target.is_relative_to(folder.resolve()):raise ValueError('unsafe output checkpoint')
                        fetch(api,'flowkite',version,'checkpoints/sft-final/'+name,target,digest,slug=slug,prefix=prefix)
                checked(root,'finished',version=version,result=final);return
        except Exception as error:
            # Only read-only observations/downloads retry. Launch is outside this loop.
            dump(root/'monitor-error.json',{'type':type(error).__name__,'message':str(error)[:1000]})
            print('BRANCH_MONITOR_RETRY',type(error).__name__,flush=True)
        time.sleep(60)


def main(root):
    root=root.resolve()
    if not root.is_relative_to(ROOT/'.tools'):raise ValueError('project .tools required')
    root.mkdir(parents=True,exist_ok=True);api=api_for('flowkite')
    launch=root/'run-upload.json'
    if launch.exists():monitor(api,root,json.loads(launch.read_text())['version']);return
    source_deadline=time.monotonic()+4*3600
    while True:
        state=json.loads(str(api.kernels_status('flowkite/gga-ui-expansion-policy1110-sft/3')))
        checked(root,'waiting-for-current-evaluation',source=state)
        if state.get('status')=='COMPLETE':break
        if state.get('status') not in {'RUNNING','QUEUED'}:raise RuntimeError('source evaluation failed')
        if time.monotonic()>source_deadline:raise TimeoutError('source remains unfinished; no new GPU job launched')
        time.sleep(60)
    for owner in ['dannyahn','flowkite']:
        target=root/'sources'/owner
        if not (target/'retrieval.json').exists():
            args=[ROOT/'scripts/fetch_ui_training_result.py','--owner',owner,'--out',target]
            if owner=='flowkite':args+=['--profile','flowkite']
            command(*args,default_identity=owner=='dannyahn')
    smoke=json.loads((root/'local-browser-smoke/result.json').read_text())
    if smoke['root_corrections']<1 or not all(n in range(4,7) for n in smoke['candidate_counts']):
        raise ValueError('real browser branch/label smoke has not passed')
    for name in ['grounded_candidates.py','grounded_collection.py','branch_rollout.py','branch_sft_cycle.py']:
        if smoke.get('code_sha256',{}).get(name)!=hashlib.sha256((ROOT/'kaggle'/name).read_bytes()).hexdigest():
            raise ValueError('browser smoke is older than the current source: '+name)
    command(ROOT/'scripts/select_branch_sft_start.py','--root',root)
    command(ROOT/'scripts/prepare_branch_sft_round.py','--root',root)
    selected=json.loads((root/'selection.json').read_text())
    checked(root,'selected-and-prepared',selected_policy=selected['policy_version'],selected=selected['selected'])
    if not (root/'dataset-upload.json').exists():
        result=api.dataset_create_new(str(root/'upload'),public=False,quiet=True,convert_to_csv=False)
        if getattr(result,'error',None):raise RuntimeError(str(result.error))
        dump(root/'dataset-upload.json',{'url':result.url,'private':True})
    dataset_deadline=time.monotonic()+1800
    while True:
        try:
            if str(api.dataset_status('flowkite/gga-branch-sft-input-v1'))=='ready':break
        except Exception as error:
            # The owned, just-created private Dataset can briefly return403
            # before metadata replication. Retry only this same authenticated read.
            if getattr(getattr(error,'response',None),'status_code',None)!=403:raise
        if time.monotonic()>dataset_deadline:raise TimeoutError('input not ready')
        time.sleep(30)
    intent=root/'launch-intent.json'
    if intent.exists():raise RuntimeError('previous launch ambiguous; inspect remote status before retrying')
    dump(intent,{'requested_at':datetime.now(timezone.utc).isoformat(),'kernel':'flowkite/gga-failure-branch-sft',
                 'automatic_duplicate_retry':False,'ppo_enabled':False})
    result=api.kernels_push(str(root/'deploy'),timeout='39600',acc='NvidiaRtxPro6000')
    if result.error:raise RuntimeError(result.error)
    dump(launch,{'url':result.url,'version':result.version_number,'ppo_enabled':False,
                 'selected_policy':selected['policy_version'],'optimizer_step_observed':False})
    checked(root,'launched',url=result.url,version=result.version_number,selected_policy=selected['policy_version'])
    monitor(api,root,result.version_number)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,default=ROOT/'.tools/branch-sft-round-v1')
    args=parser.parse_args();main(args.root)
