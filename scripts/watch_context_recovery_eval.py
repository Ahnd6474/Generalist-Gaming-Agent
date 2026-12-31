"""Read-only API monitoring/retrieval of the pinned context recovery experiment."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import subprocess
import sys
import time
from scripts.prepare_context_recovery_eval import ROOT,OUT,dump


def snapshot():
    from scripts.kaggle_identity import api_for
    api=api_for('flowkite');receipt=json.loads((OUT/'run-upload.json').read_text())
    state=json.loads(str(api.kernels_status(receipt['kernel']+'/'+str(receipt['version']))))
    command=[sys.executable,'-X','utf8',str(ROOT/'scripts/fetch_ui_kaggle_logs.py'),'--gpu','--owner','flowkite',
        '--profile','flowkite','--slug',receipt['kernel'].split('/')[1],'--version',str(receipt['version']),'--root',str(OUT)]
    with (OUT/'log-fetch.log').open('w',encoding='utf-8') as f:subprocess.run(command,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,timeout=90)
    path=OUT/'gpu-live.log';events=[]
    if path.exists():
        raw=path.read_text(encoding='utf-8');lines=raw.splitlines()
        for line in lines:
            if line.startswith('data: '):
                try:events.append(json.loads(line[6:]))
                except ValueError:pass
        if not events:
            try:events=json.loads('\n'.join(l for l in lines if not l.startswith('SNAPSHOT_READ_ENDED ')))
            except ValueError:pass
    text=''.join(e.get('data','') for e in events);cases=[]
    for line in text.splitlines():
        if line.startswith('CONTEXT_RECOVERY_CASE '):
            try:cases.append(json.loads(line.split(' ',1)[1]))
            except ValueError:pass
    result={'checked_at':datetime.now(timezone.utc).isoformat(),'kernel_status':state,'gpu_allocated':'ALLOCATED_GPU' in text,
        'model_loaded':'CONTEXT_RECOVERY_MODEL_READY' in text,'cases_completed':len(cases),'expected':11,'cases':cases,
        'training':False,'PPO_enabled':False}
    dump(OUT/'latest-status.json',result);print(json.dumps(result),flush=True)
    if state.get('status') in {'COMPLETE','ERROR','CANCELLED'}:
        from scripts.fetch_ui_training_result import fetch
        failures=[]
        for name in ['status.json','recovery-results.json','recovery-traces.zip','environment.json']:
            target=OUT/'output'/name
            if target.is_file():continue
            try:fetch(api,'flowkite',receipt['version'],name,target,slug=receipt['kernel'].split('/')[1],prefix='gga-context-recovery-results/')
            except Exception as error:failures.append({'file':name,'type':type(error).__name__})
        dump(OUT/'retrieval.json',{'state':state,'download_errors':failures,'checked_at':result['checked_at']})
        if state.get('status')=='COMPLETE' and not failures:
            from scripts.report_context_recovery_eval import report
            report(OUT)
        return True
    return False


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--once',action='store_true');p.add_argument('--root',type=Path);a=p.parse_args()
    if a.root:OUT=a.root.resolve()
    for _ in range(120):
        try:finished=snapshot()
        except Exception as error:
            print('MONITOR_RETRY',type(error).__name__,flush=True);finished=False
        if finished or a.once:break
        time.sleep(60)
