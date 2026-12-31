"""One private75-step continuation; read-only monitoring after receipt."""
import argparse
import json
from scripts.prepare_realtime_resume import OUT,KERNEL
from scripts.run_realtime_repair_sft import parse_log as old_parse_log


def parse_log(path):
    data=old_parse_log(path);raw=path.read_text(encoding='utf-8');events=[]
    try:
        if raw.lstrip().startswith('['):events=json.loads('\n'.join(l for l in raw.splitlines() if not l.startswith('SNAPSHOT_READ_ENDED ')))
        else:events=[json.loads(l[6:]) for l in raw.splitlines() if l.startswith('data: {')]
    except ValueError:pass
    for line in ''.join(e.get('data','') for e in events).splitlines():
        if line.startswith('OUTCOME_BEFORE_REUSED '):
            r=json.loads(line.split(' ',1)[1]);data.update(before_reused=True,before_completed=r['before_completed'],focus_before_completed=r['focus_before_completed'],resumed_optimizer_steps=75)
    return data


def run(monitor=False):
    import scripts.run_goal_chain_sft as base
    base.OUT=OUT;base.KERNEL=KERNEL;base.parse_log=parse_log
    if monitor:base.monitor()
    else:
        base.submit()
        path=OUT/'run-upload.json'
        if path.exists():
            receipt=json.loads(path.read_text());receipt.update(initial_policy=1185,baseline_policy=1110,resumed_optimizer_steps=75,new_optimizer_steps_planned=9)
            from scripts.watch_branch_sft_round import dump
            dump(path,receipt)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--monitor',action='store_true');a=p.parse_args()
    try:run(a.monitor)
    except Exception as error:
        from scripts.watch_branch_sft_round import checked
        checked(OUT,'blocked',error_type=type(error).__name__,reason=str(error).split('https://')[0][:500]);raise
