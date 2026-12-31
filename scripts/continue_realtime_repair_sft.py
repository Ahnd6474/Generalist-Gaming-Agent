"""Durable one-time continuation: verified live collection→SFT/MSE→paired report."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));OUT=ROOT/'.tools/realtime-repair-sft-v1'


def advance():
    from scripts.watch_branch_sft_round import dump
    deadline=time.monotonic()+2*3600
    while True:
        p=OUT/'collection/manifest.json'
        try:episodes=json.loads(p.read_text())['episodes']
        except (FileNotFoundError,json.JSONDecodeError):episodes=[]
        if len(episodes)==28:break
        log=OUT/'collection.log'
        if log.exists() and 'Traceback (most recent call last)' in log.read_text()[-5000:]:raise RuntimeError('collection failed; preserve data and inspect before launch')
        dump(OUT/'continuation-state.json',{'phase':'collecting-live-repairs-and-native-labels','episodes':len(episodes),'expected':28,'GPU_launched':False,'ppo_enabled':False})
        if time.monotonic()>deadline:raise TimeoutError('collection incomplete; no partial GPU launch')
        time.sleep(20)
    data_py=ROOT/'.tools/lora-compat/venv/Scripts/python.exe';api_py=ROOT/'.tools/kaggle-cli/venv/Scripts/python.exe'
    for phase,module,python,timeout in [('prepare','scripts.prepare_realtime_repair_sft',data_py,900),
        ('preflight','scripts.preflight_realtime_repair_sft',data_py,900),('submit','scripts.run_realtime_repair_sft',api_py,2400)]:
        if phase=='prepare' and (OUT/'deployment.json').exists():continue
        if phase=='preflight' and (OUT/'preflight.json').exists():
            proof=json.loads((OUT/'preflight.json').read_text());deployment=json.loads((OUT/'deployment.json').read_text())
            if proof.get('passed') and proof.get('isolated_worker_startup_passed') and proof.get('notebook_sha256')==deployment['notebook_sha256']:
                continue
        dump(OUT/'continuation-state.json',{'phase':phase,'ppo_enabled':False})
        with (OUT/(phase+'.log')).open('a',encoding='utf-8') as log:
            r=subprocess.run([str(python),'-X','utf8','-u','-m',module],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,timeout=timeout)
        if r.returncode:raise RuntimeError(phase+' failed; no automatic mutation retry; see '+phase+'.log')
    receipt=json.loads((OUT/'run-upload.json').read_text());children=[]
    for label,module,arg in [('monitor','scripts.run_realtime_repair_sft','--monitor'),('report','scripts.report_realtime_repair_sft','--wait')]:
        with (OUT/(label+'.log')).open('a',encoding='utf-8') as log:
            child=subprocess.Popen([str(api_py),'-X','utf8','-u','-m',module,arg],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
        children.append({'role':label,'pid':child.pid,'read_only_network':True})
    dump(OUT/'continuation-state.json',{'phase':'submitted-and-monitoring','kernel':receipt['kernel'],'version':receipt['version'],'helpers':children,'ppo_enabled':False})


if __name__=='__main__':
    try:advance()
    except Exception as error:
        from scripts.watch_branch_sft_round import dump
        dump(OUT/'continuation-state.json',{'phase':'blocked','type':type(error).__name__,'reason':str(error).split('https://')[0][:500],'automatic_retry':False});raise
