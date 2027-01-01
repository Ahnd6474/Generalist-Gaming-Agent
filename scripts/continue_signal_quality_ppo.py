"""Wait for current paired evaluation, then run the validated low-compute trial.

Reads the existing monitor locally; does not poll Kaggle or interrupt its job.
The standard exact-once launcher owns all upload/launch receipts and quota checks.
"""
import json,subprocess,sys,time
import hashlib
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.prepare_critic_ppo import dump
CONTROL=ROOT/'.tools/full-buffer-ppo-v1';OUT=ROOT/'.tools/signal-quality-ppo-v1'
CPU=ROOT/'.tools/lora-compat/venv/Scripts/python.exe'


def ready():
    try:s=json.loads((CONTROL/'latest-status.json').read_text())
    except (OSError,ValueError):return False
    status=s.get('kernel_status',{}).get('status')
    if status in {'ERROR','CANCEL_ACKNOWLEDGED','CANCELLED','CANCELED'}:raise RuntimeError('control did not finish normally; inspect saved data before launching')
    if status!='COMPLETE' or not (CONTROL/'retrieval.json').is_file():return False
    retrieval=json.loads((CONTROL/'retrieval.json').read_text())
    if retrieval['download_errors']:raise RuntimeError('control recovery has errors; do not launch on unverified source')
    return (CONTROL/'output/comparison.json').is_file()


def command(python,module,*args):
    log=OUT/(module.split('.')[-1]+'-followup.log')
    with log.open('w',encoding='utf8') as f:
        result=subprocess.run([str(python),'-X','utf8','-m',module,*args],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
    if result.returncode:raise RuntimeError(module+' failed; see '+str(log))


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    from scripts.watch_critic_ppo import snapshot_lock
    with snapshot_lock(OUT/'followup.lock') as acquired:
        if not acquired:raise RuntimeError('follow-up controller already running')
        dump(OUT/'followup-status.json',{'status':'waiting-control','source':'hyeonsoo15/gga-full-buffer-ppo/1',
            'cancel_source':False,'started_at':datetime.now(timezone.utc).isoformat()})
        pin_paths=['scripts/prepare_signal_quality_ppo.py','scripts/preflight_critic_ppo.py','scripts/run_critic_ppo.py',
            'scripts/audit_signal_quality.py','.tools/signal-quality-v1/input/signal-state.json','.tools/signal-quality-v1/cached-public-rows.json',
            'kaggle/guarded_outcome_cycle.py','kaggle/synchronous_ppo.py','kaggle/sequential_ppo_cycle.py',
            'kaggle/clipped_call_ppo.py','kaggle/balanced_level_replay.py','kaggle/batch_stability.py',
            'kaggle/signal_quality.py','kaggle/noise_allocation.py']
        pinned={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in pin_paths}
        dump(OUT/'followup-source-manifest.json',pinned)
        for _ in range(600):
            if ready():break
            time.sleep(60)
        else:raise TimeoutError('control not ready after10h; no new launch')
        if any(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()!=want for p,want in pinned.items()):
            raise ValueError('follow-up source changed while waiting; do not launch a different experiment')
        command(CPU,'scripts.prepare_signal_quality_ppo')
        command(CPU,'scripts.preflight_critic_ppo','--root',str(OUT))
        command(sys.executable,'scripts.run_critic_ppo','--root',str(OUT))
        dump(OUT/'followup-status.json',{'status':'submitted','submitted_at':datetime.now(timezone.utc).isoformat(),
            'receipt':json.loads((OUT/'run-upload.json').read_text()),'source_results_preserved':True})
        command(sys.executable,'scripts.watch_critic_ppo','--root',str(OUT),'--poll-seconds','300')


if __name__=='__main__':
    try:main()
    except BaseException as error:
        dump(OUT/'followup-error.json',{'type':type(error).__name__,'error':str(error),
            'at':datetime.now(timezone.utc).isoformat(),'automatic_duplicate_retry':False})
        raise
