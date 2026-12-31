"""One API-only private1110 SFT/MSE run; subsequent monitor is read-only."""
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
OUT=ROOT/'.tools/realtime-repair-sft-v1'
from scripts.run_goal_chain_sft import parse_log as goal_parse_log


def parse_log(path):
    result=goal_parse_log(path);events=[];raw=path.read_text(encoding='utf-8')
    for line in raw.splitlines():
        if line.startswith('data: '):
            try:events.append(json.loads(line[6:]))
            except ValueError:pass
    if not events:
        try:events=json.loads('\n'.join(l for l in raw.splitlines() if not l.startswith('SNAPSHOT_READ_ENDED ')))
        except ValueError:events=[]
    for line in ''.join(e.get('data','') for e in events).splitlines():
        for tag,key in [('POINT_MSE_PROGRESS ','point_head_progress'),('TARGET_NATIVE_MSE_PROGRESS ','target_native_mse_progress')]:
            if line.startswith(tag):result[key]=json.loads(line[len(tag):])
    return result


def main(monitor=False):
    import scripts.run_goal_chain_sft as runner
    runner.OUT=OUT;runner.KERNEL='flowkite/gga-realtime-native-mse-sft';runner.parse_log=parse_log
    if monitor:runner.monitor()
    else:runner.submit()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--monitor',action='store_true');a=p.parse_args()
    try:main(a.monitor)
    except Exception as error:
        from scripts.watch_branch_sft_round import checked
        checked(OUT,'blocked',error_type=type(error).__name__,reason=str(error).split('https://')[0][:500]);raise
