"""Exactly-once two-account three-round continuation, verified handoff and comparison."""
import hashlib,json,subprocess,sys,zipfile
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
CPU=ROOT/'.tools/lora-compat/venv/Scripts/python.exe'
FIRST=ROOT/'.tools/credit-long-ppo-v1';SECOND=ROOT/'.tools/credit-long-ppo-v2'
from scripts.prepare_critic_ppo import dump


def command(python,module,*args,folder=FIRST):
    with (folder/(module.split('.')[-1]+'-controller.log')).open('a',encoding='utf8') as log:
        result=subprocess.run([str(python),'-X','utf8','-m',module,*args],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
    if result.returncode:raise RuntimeError(module+' failed; inspect '+str(folder))


def verify_complete(root,rounds,policy):
    retrieval=json.loads((root/'retrieval.json').read_text())
    state=json.loads((root/'output/sequential-state.json').read_text())
    if retrieval['download_errors'] or state['status']!='complete':raise ValueError('source output recovery incomplete; no automatic relaunch')
    if state['round']!=rounds or state['optimizer_steps']!=rounds or state['identity']['policy']!=policy:
        raise ValueError('wrong number of committed all-game updates')
    for report in state['round_reports']:
        if len(report['coverage'])!=37 or any(not r['eligible_calls'] for r in report['coverage'].values()):
            raise ValueError('an update omitted game calls')
    with zipfile.ZipFile(root/'output/training-audit.zip') as z:
        if z.testzip():raise ValueError('training audit CRC failed')
    for label in ['final']+[f'round-{i}' for i in range(1,rounds+1)]:
        folder=root/'output/checkpoints'/label;cert=json.loads((folder/'checkpoint.json').read_text())
        for name,want in cert['files_sha256'].items():
            if hashlib.sha256((folder/name).read_bytes()).hexdigest()!=want:raise ValueError('checkpoint changed: '+label+'/'+name)
    return state


def compare(roots):
    baseline=json.loads((FIRST/'output/before-ppo.json').read_text())
    if len(baseline)!=24:raise ValueError('paired24 baseline required')
    cases={(r['game'],r['seed']) for r in baseline};versions={'230601':baseline}
    for root in roots:
        rows=json.loads((root/'output/after-ppo.json').read_text())
        if {(r['game'],r['seed']) for r in rows}!=cases:raise ValueError('comparison holdout mismatch')
        versions[str(rows[0]['policy_version'])]=rows
    report=[]
    for group in ['existing','new']:
        for game in sorted({r['game'] for r in baseline}):
            arms={}
            for version,rows in versions.items():
                selected=sorted([r for r in rows if r['game']==game and r.get('eval_group')==group],key=lambda r:r['seed'])
                if len(selected)!=3:raise ValueError('three seeds per group/game required')
                arms[version]={'seeds':[r['seed'] for r in selected], 'raw':[r['raw_score'] for r in selected],
                    'mean_normalized':sum(r['normalized_score'] for r in selected)/3,
                    'started':sum(bool(r['started']) for r in selected),
                    'last_details':[r['last_details'] for r in selected],
                    'tools':[r['tools'] for r in selected]}
            report.append({'group':group,'game':game,'policies':arms})
    dump(FIRST/'three-round-comparison.json',{'by_game':report,'requested_rounds':3,
        'completed_rounds':sum(json.loads((r/'output/sequential-state.json').read_text())['round'] for r in roots),
        'scope':'4games × existing3/new3 paired holdouts; real-time variance; not official Kaggle score',
        'checkpoints_preserved':True,'automatic_promotion':False})


def main():
    from scripts.watch_critic_ppo import snapshot_lock
    with snapshot_lock(FIRST/'continuation-controller.lock') as acquired:
        if not acquired:raise RuntimeError('continuation controller already running')
        paths=['scripts/prepare_credit_long_ppo.py','scripts/preflight_critic_ppo.py','scripts/run_critic_ppo.py',
               'scripts/watch_critic_ppo.py','scripts/continue_credit_long_ppo.py',
               'kaggle/sequential_ppo_cycle.py','kaggle/synchronous_ppo.py','kaggle/guarded_outcome_cycle.py']
        pin=FIRST/'controller-source-manifest.json'
        current={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in paths}
        if pin.exists() and json.loads(pin.read_text())!=current:raise ValueError('controller source changed')
        dump(pin,current)
        def status(stage,**details):
            dump(FIRST/'continuation-status.json',{'stage':stage,'at':datetime.now(timezone.utc).isoformat(),**details})
            print(stage,json.dumps(details),flush=True)
        if not (FIRST/'run-upload.json').exists():
            status('launching-first-two-rounds',profile='hyeonsoo15')
            command(sys.executable,'scripts.run_critic_ppo','--root',str(FIRST))
        status('monitoring-first-two-rounds',receipt=json.loads((FIRST/'run-upload.json').read_text()))
        command(sys.executable,'scripts.watch_critic_ppo','--root',str(FIRST),'--poll-seconds','300')
        verify_complete(FIRST,2,230603);compare([FIRST])
        if any(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()!=want for p,want in current.items()):
            raise ValueError('pinned handoff source changed while first session ran')
        SECOND.mkdir(parents=True,exist_ok=True)
        if not (SECOND/'run-upload.json').exists():
            status('preparing-third-round',profile='flowkite',policy=230603)
            command(CPU,'scripts.prepare_credit_long_ppo','--part','2',folder=SECOND)
            command(CPU,'scripts.preflight_critic_ppo','--root',str(SECOND),folder=SECOND)
            # Exact-once launcher checks quota and all offline Input processing.
            command(sys.executable,'scripts.run_critic_ppo','--root',str(SECOND),folder=SECOND)
        status('monitoring-third-round',receipt=json.loads((SECOND/'run-upload.json').read_text()))
        command(sys.executable,'scripts.watch_critic_ppo','--root',str(SECOND),'--poll-seconds','300',folder=SECOND)
        verify_complete(SECOND,1,230604);compare([FIRST,SECOND])
        status('complete',completed_additional_rounds=3,policy=230604,
               comparison=str(FIRST/'three-round-comparison.json'),automatic_promotion=False)


if __name__=='__main__':
    try:main()
    except BaseException as error:
        dump(FIRST/'continuation-error.json',{'type':type(error).__name__,'error':str(error),
            'at':datetime.now(timezone.utc).isoformat(),'automatic_duplicate_retry':False})
        raise
