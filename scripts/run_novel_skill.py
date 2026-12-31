"""Prepare/check/submit/monitor the independent new-skill SFT experiment."""
import argparse
from scripts.build_novel_skill_data import OUT


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','check','submit','watch','snapshot']);a=p.parse_args()
    if a.action=='prepare':
        from scripts.prepare_novel_skill import prepare
        prepare()
    elif a.action=='check':
        from scripts.check_human_repair import check
        check(OUT,'novel_skill_cycle','novel_skill_sft.ipynb')
    elif a.action=='submit':
        from scripts.run_human_repair import submit
        submit(OUT)
    else:
        import scripts.watch_human_repair as watcher
        watcher.OUT=OUT;watcher.main(once=a.action=='snapshot')
