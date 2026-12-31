"""Submit the checked private notebook once; monitor the exact version by API."""
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
OUT=ROOT/'.tools/game-outcome-sft-v2'
KERNEL='flowkite/gga-outcome-human-sft'
from scripts.continue_curated_followup import parse_followup


def parse_log(path):
    data=parse_followup(path);events=[]
    for line in path.read_text(encoding='utf-8').splitlines():
        if line.startswith('data: '):
            try:events.append(json.loads(line[6:]))
            except ValueError:pass
    if not events:
        try:events=json.loads('\n'.join(l for l in path.read_text(encoding='utf-8').splitlines() if not l.startswith('SNAPSHOT_READ_ENDED ')))
        except ValueError:events=[]
    combined=''.join(e.get('data','') for e in events)
    data['input_verified']='OUTCOME_INPUT_VERIFIED ' in combined
    for line in combined.splitlines():
        if line.startswith('OUTCOME_SFT_PLAN '):data['training_plan']=json.loads(line.split(' ',1)[1])
        if line.startswith('OUTCOME_VALIDATION_PROGRESS '):
            data.setdefault('loss_validation',{}).update({json.loads(line.split(' ',1)[1])['label']:json.loads(line.split(' ',1)[1])})
            data['model_loaded']=True
    return data


def main(monitor=False):
    import scripts.run_human_mixed_sft as runner
    from scripts.kaggle_identity import api_for
    runner.OUT=OUT;runner.parse_log=parse_log
    if monitor:runner.monitor();return
    if not (OUT/'run-upload.json').exists():
        proof=json.loads((OUT/'preflight.json').read_text())
        if not proof['passed'] or not proof['isolated_worker_startup_passed']:raise ValueError('exact worker preflight required')
        # A separate slug preserves old completed experiments and avoids
        # cancelling or replacing any currently running notebook.
        api=api_for('flowkite')
        try:state=json.loads(str(api.kernels_status(KERNEL)))
        except ValueError:state=None
        if state is not None:raise RuntimeError('target slug already exists; inspect exact version before any mutation')
        from scripts.watch_branch_sft_round import dump
        quota=json.loads(str(api.quota_view()));dump(OUT/'quota-at-launch.json',quota)
        seconds=lambda x:float(x.rstrip('s'))
        q=quota['gpuQuota'];available=seconds(q['totalTimeAllowed'])-seconds(q['timeUsed'])-seconds(q.get('timeReserved','0s'))
        if available<39600:raise RuntimeError('insufficient unreserved GPU quota for the declared11-hour budget')
        runner.submit()
    print('OUTCOME_RUN_RECEIPT',json.dumps(json.loads((OUT/'run-upload.json').read_text())),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--monitor',action='store_true');args=p.parse_args();main(args.monitor)
