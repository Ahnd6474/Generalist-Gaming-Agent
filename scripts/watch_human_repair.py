"""Low-frequency exact-version SFT monitoring and two-checkpoint recovery."""
import argparse
from datetime import datetime,timezone
import json
import subprocess
import sys
import time

from scripts.kaggle_identity import api_for
from scripts.prepare_human_repair import ROOT,OUT
from scripts.prepare_critic_ppo import dump
from scripts.watch_critic_ppo import snapshot_lock


def snapshot():
    with snapshot_lock(OUT/'monitor.lock') as acquired:
        if not acquired:return False
        r=json.loads((OUT/'run-upload.json').read_text());owner,slug=r['kernel'].split('/');api=api_for(r['profile'])
        deployment=json.loads((OUT/'deployment.json').read_text())
        state=json.loads(str(api.kernels_status(r['kernel']+'/'+str(r['version']))))
        command=[sys.executable,'-X','utf8',str(ROOT/'scripts/fetch_ui_kaggle_logs.py'),'--gpu','--owner',owner,'--profile',r['profile'],
                 '--slug',slug,'--version',str(r['version']),'--root',str(OUT)]
        with (OUT/'log-fetch.log').open('w',encoding='utf-8') as f:result=subprocess.run(command,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,timeout=65)
        events=[];path=OUT/'gpu-live.log'
        if path.exists():
            lines=path.read_text(encoding='utf-8').splitlines()
            for line in lines:
                if line.startswith('data: '):
                    try:events.append(json.loads(line[6:]))
                    except ValueError:pass
            if not events:
                try:events=json.loads('\n'.join(l for l in lines if not l.startswith('SNAPSHOT_READ_ENDED ')))
                except ValueError:pass
        text=''.join(e.get('data','') for e in events);parsed={}
        for line in text.splitlines():
            if line.startswith(('HUMAN_REPAIR_','STARTUP_PHASE ')):
                tag,_,body=line.partition(' ')
                try:parsed.setdefault(tag,[]).append(json.loads(body))
                except ValueError:pass
        statuses=parsed.get('HUMAN_REPAIR_STATUS',[]);evals=parsed.get('HUMAN_REPAIR_EVAL',[])
        report={'checked_at':datetime.now(timezone.utc).isoformat(),'kernel':r['kernel'],'version':r['version'],
                'kernel_status':state,'telemetry_available':result.returncode==0 and bool(events),
                'gpu_allocated':'ALLOCATED_GPU' in text,'latest_stage':statuses[-1] if statuses else None,
                'evaluations':evals,'validation':parsed.get('HUMAN_REPAIR_VALIDATION',[]),
                'traceback_observed':'Traceback (most recent call last)' in text,'ppo_enabled':False}
        dump(OUT/'latest-status.json',report);print(json.dumps(report),flush=True)
        terminal=state.get('status') in {'COMPLETE','ERROR','CANCELLED','CANCELED','CANCEL_ACKNOWLEDGED'}
        if not terminal:return False
        from scripts.fetch_ui_training_result import fetch
        output=OUT/'output';errors=[]
        names=['status.json','startup-check.json','actual-processor-preflight.json','baseline.json',
               'validation-baseline.json','validation-native-control.json','validation-human-repair.json',
               'native-control.json','human-repair.json','training-native-control.json','training-human-repair.json',
               'comparison.json','latest.json','training-audit.zip']
        names=deployment.get('result_names',names)
        if state.get('status')!='COMPLETE':names=['status.json','failure.json','startup-check.json','actual-processor-preflight.json','latest.json']
        def get(name,target,expected=None):
            return fetch(api,owner,r['version'],name,target,expected,slug=slug,prefix=deployment.get('output_prefix','gga-human-repair-results/'))
        for name in names:
            try:get(name,output/name)
            except Exception as error:errors.append({'file':name,'type':type(error).__name__})
        folders=['checkpoints/'+label for label in deployment.get('final_checkpoints',['native-control-final','human-repair-final'])]
        if (output/'latest.json').is_file():
            latest=json.loads((output/'latest.json').read_text()).get('checkpoint')
            if latest and latest not in folders:folders.append(latest)
        for folder in folders:
            try:
                get(folder+'/checkpoint.json',output/folder/'checkpoint.json')
                cert=json.loads((output/folder/'checkpoint.json').read_text())
                for name,digest in cert['files_sha256'].items():
                    target=(output/folder/name).resolve()
                    if not target.is_relative_to((output/folder).resolve()):raise ValueError('unsafe checkpoint path')
                    get(folder+'/'+name,target,digest)
            except Exception as error:errors.append({'file':folder,'type':type(error).__name__})
        dump(OUT/'retrieval.json',{'kernel_status':state,'errors':errors,'checked_at':report['checked_at']})
        return True


def main(once=False):
    for _ in range(200):
        try:
            if snapshot() or once:return
        except Exception as error:
            print('HUMAN_REPAIR_MONITOR_ERROR',type(error).__name__,flush=True)
            if once:return
        time.sleep(300)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--once',action='store_true');a=p.parse_args();main(a.once)
