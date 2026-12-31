"""Short policy1110 correction SFT. Evaluation harness remains unchanged."""
import argparse
import json
from pathlib import Path
from pipeline_common import dump


def run(cfg,out):
    from game_outcome_cycle import run as base_run
    from goal_chain_data import load_records
    from goal_chain_metrics import export
    return base_run(cfg,out,data_loader=load_records,analysis_export=export)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--startup-check',action='store_true');a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False);cfg=json.loads(a.config.read_text())
    if a.startup_check:cfg['_startup_check']=True
    try:run(cfg,a.out)
    except BaseException as error:
        dump(a.out/'status.json',{'status':'failed','error':repr(error),'ppo_enabled':False,'partial_checkpoints_retained':True});raise
