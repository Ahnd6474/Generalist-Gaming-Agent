"""Finish the authorized collection-to-SFT sequence once, with durable API monitoring."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
OUT=ROOT/'.tools/goal-chain-sft-v1'


def advance():
    from scripts.watch_branch_sft_round import dump
    manifest=OUT/'collection-v1/manifest.json';deadline=time.monotonic()+2*3600
    expected={('general_tower_v2','train'):16,('general_tower_v2','validation'):6,
        ('general_target_v1','train'):32,('general_target_v1','validation'):8}
    while True:
        try:spec=json.loads(manifest.read_text());episodes=spec['episodes']
        except (FileNotFoundError,json.JSONDecodeError):episodes=[]
        if any(not e['accepted'] for e in episodes):raise RuntimeError('rejected demonstration requires inspection; no GPU launch')
        complete=all(sum((e['game'],e['split'])==key for e in episodes)==n for key,n in expected.items())
        if complete:break
        dump(OUT/'continuation-state.json',{'phase':'waiting-for-verified-collection','episodes':len(episodes),
            'expected':62,'ppo_enabled':False,'GPU_launched':False})
        if time.monotonic()>deadline:raise TimeoutError('collection incomplete; no partial-data GPU launch')
        time.sleep(20)
    data_python=ROOT/'.tools/lora-compat/venv/Scripts/python.exe'
    api_python=ROOT/'.tools/kaggle-cli/venv/Scripts/python.exe'
    for module,label,python,timeout in [
        ('scripts.prepare_goal_chain_sft','prepare',data_python,900),
        ('scripts.preflight_goal_chain_sft','preflight',data_python,900),
        ('scripts.run_goal_chain_sft','submit',api_python,2400)]:
        if label=='prepare' and (OUT/'deployment.json').exists():continue
        dump(OUT/'continuation-state.json',{'phase':label,'ppo_enabled':False})
        with (OUT/(label+'.log')).open('a',encoding='utf-8') as log:
            code=subprocess.run([str(python),'-X','utf8','-u','-m',module],cwd=ROOT,
                stdout=log,stderr=subprocess.STDOUT,timeout=timeout).returncode
        if code:raise RuntimeError(label+' failed; inspect '+label+'.log; no automatic mutation retry')
    receipt=json.loads((OUT/'run-upload.json').read_text());children=[]
    for module,args,label in [('scripts.run_goal_chain_sft',['--monitor'],'monitor'),
        ('scripts.report_goal_chain_sft',['--wait'],'report')]:
        with (OUT/(label+'.log')).open('a',encoding='utf-8') as log:
            child=subprocess.Popen([str(api_python),'-X','utf8','-u','-m',module,*args],cwd=ROOT,
                stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
        children.append({'role':label,'pid':child.pid,'read_only_network':True})
    dump(OUT/'continuation-state.json',{'phase':'submitted-and-monitoring','kernel':receipt['kernel'],
        'version':receipt['version'],'helpers':children,'ppo_enabled':False})
    print('GOAL_CHAIN_CONTINUATION',json.dumps(receipt),flush=True)


if __name__=='__main__':
    try:advance()
    except Exception as error:
        from scripts.watch_branch_sft_round import dump
        dump(OUT/'continuation-state.json',{'phase':'blocked','type':type(error).__name__,
            'reason':str(error).split('https://')[0][:500],'automatic_retry':False});raise
