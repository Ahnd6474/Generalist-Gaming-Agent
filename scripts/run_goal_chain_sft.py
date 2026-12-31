"""API-only, one private correction experiment; never restarts old runs."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
OUT=ROOT/'.tools/goal-chain-sft-v1'
KERNEL='flowkite/gga-goal-chain-correction-sft'


def parse_log(path):
    from scripts.run_game_outcome_sft import parse_log as base
    data=base(path);data.update(expected_per_phase=38,focus_expected_per_phase=10)
    events=[]
    for line in path.read_text(encoding='utf-8').splitlines():
        if line.startswith('data: '):
            try:events.append(json.loads(line[6:]))
            except ValueError:pass
    if not events:
        try:events=json.loads('\n'.join(l for l in path.read_text().splitlines() if not l.startswith('SNAPSHOT_READ_ENDED ')))
        except ValueError:events=[]
    text=''.join(e.get('data','') for e in events)
    data['worker_startup_passed']='OUTCOME_SFT_PLAN ' in text
    for line in text.splitlines():
        if line.startswith('OUTCOME_VALIDATION_SUMMARY '):
            value=json.loads(line.split(' ',1)[1]);data.setdefault('loss_summaries',{})[value['label']]=value
    return data


def submit():
    import scripts.run_human_mixed_sft as runner
    from scripts.kaggle_identity import api_for
    from scripts.watch_branch_sft_round import dump,checked
    runner.OUT=OUT;deployment=runner.validate()
    if (OUT/'run-upload.json').exists():print('EXISTING_SUBMISSION',json.loads((OUT/'run-upload.json').read_text()));return
    api=api_for('flowkite')
    try:state=json.loads(str(api.kernels_status(KERNEL)))
    except ValueError:state=None
    if state is not None:raise RuntimeError('new target slug already exists; inspect before submitting any version')
    proof=json.loads((OUT/'preflight.json').read_text())
    if not proof.get('isolated_worker_startup_passed'):raise ValueError('clean worker check required')
    budget=deployment['config']['max_seconds'];quota=json.loads(str(api.quota_view()));dump(OUT/'quota-at-launch.json',quota)
    q=quota['gpuQuota'];seconds=lambda x:float(x.rstrip('s'))
    if seconds(q['totalTimeAllowed'])-seconds(q['timeUsed'])-seconds(q.get('timeReserved','0s'))<budget:raise RuntimeError('insufficient unreserved quota for declared budget')
    if not (OUT/'dataset-upload.json').exists():
        if (OUT/'dataset-upload-intent.json').exists():raise RuntimeError('ambiguous Dataset upload; no automatic mutation retry')
        dump(OUT/'dataset-upload-intent.json',{'dataset':deployment['dataset'],'archive_sha256':deployment['human_archive_sha256']})
        result=api.dataset_create_new(deployment['upload_directory'],public=False,quiet=True,convert_to_csv=False)
        if getattr(result,'error',None):raise RuntimeError(result.error)
        dump(OUT/'dataset-upload.json',{'dataset':deployment['dataset'],'url':result.url,'private':True})
        print('GOAL_DATASET_UPLOADED',result.url,flush=True)
    started=time.monotonic()
    while True:
        try:
            if str(api.dataset_status(deployment['dataset']))=='ready':break
        except Exception as error:
            if getattr(getattr(error,'response',None),'status_code',None) not in {403,429}:raise
        if time.monotonic()-started>1800:raise TimeoutError('Dataset processing pending; notebook not submitted')
        print('WAITING_FOR_GOAL_DATASET',flush=True);time.sleep(15)
    if (OUT/'launch-intent.json').exists():raise RuntimeError('ambiguous launch; no automatic duplicate retry')
    dump(OUT/'launch-intent.json',{'kernel':KERNEL,'at':datetime.now(timezone.utc).isoformat(),'budget_seconds':budget})
    result=api.kernels_push(str(OUT/'deploy'),timeout=str(budget),acc='NvidiaRtxPro6000')
    if result.error:raise RuntimeError(result.error)
    receipt={'kernel':KERNEL,'url':result.url,'version':result.version_number,'submitted_at':datetime.now(timezone.utc).isoformat(),
        'max_seconds':budget,'gpu':'NvidiaRtxPro6000','internet':False,'ppo_enabled':False,'initial_policy':1110}
    dump(OUT/'run-upload.json',receipt)
    status=json.loads(str(api.kernels_status(KERNEL+'/'+str(result.version_number))))
    checked(OUT,'gpu-experiment',version=result.version_number,kernel_status=status,sft_optimizer_steps=0,
        before_completed=0,after_completed=0,expected_per_phase=38,focus_expected_per_phase=10)
    print('GOAL_CHAIN_SFT_SUBMITTED',json.dumps(receipt),flush=True)


def monitor():
    import scripts.run_human_mixed_sft as runner
    runner.OUT=OUT;runner.parse_log=parse_log;runner.monitor()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--monitor',action='store_true');a=p.parse_args()
    try:monitor() if a.monitor else submit()
    except Exception as error:
        from scripts.watch_branch_sft_round import checked
        checked(OUT,'blocked',error_type=type(error).__name__,reason=str(error).split('https://')[0][:500]);raise
