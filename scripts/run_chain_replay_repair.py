import argparse,json
from scripts.prepare_chain_replay_repair import OUT,prepare

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','check','submit','snapshot','watch']);a=p.parse_args()
    if a.action=='prepare':prepare()
    elif a.action=='check':
        from scripts.check_human_repair import check
        check(OUT,'chain_sft_cycle','chain_replay_repair_sft.ipynb')
    elif a.action=='submit':
        from scripts.run_human_repair import submit
        proof=json.loads((OUT/'browser-replay-check.json').read_text())
        if not proof['passed']:raise ValueError('actual browser regression required')
        submit(OUT)
    else:
        import scripts.watch_human_repair as watcher
        watcher.OUT=OUT;watcher.main(once=a.action=='snapshot')
