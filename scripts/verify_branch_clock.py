"""Compare exact public/native frames under 1x and training-only 3x pacing."""
import argparse
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'kaggle'),str(ROOT),str(ROOT/'.tools/official-relay-check/site')]


from clock_validation import verify


def main():
    p=argparse.ArgumentParser();p.add_argument('--games',nargs='+');args=p.parse_args()
    runtime=ROOT/'.tools/ui-expansion-training-v1/game-runtime'
    os.environ['GGA_HARNESS_ROOT']=str(runtime/'generalist-gaming-agent')
    from scripts.prepare_branch_sft_round import configuration
    from offline_ocr import OCRProcess
    from pipeline_common import dump
    cfg=configuration({'selected':{'trainable_sha256':'scripted'},'selection_eval_seeds':[2675001,2675002]})
    cfg['runtime']=str(runtime)
    with OCRProcess(ROOT/'.tools/perception/venv/Scripts/python.exe',ROOT/'.tools/perception/bundle') as ocr:
        result=verify(cfg,ocr,args.games)
    dump(ROOT/'.tools/branch-sft-recovery-v1/clock-parity.json',result)


if __name__=='__main__':main()
