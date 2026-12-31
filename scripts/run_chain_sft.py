import argparse
from scripts.prepare_chain_sft import OUT

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','check','submit','watch','snapshot']);a=p.parse_args()
    if a.action=='prepare':
        from scripts.prepare_chain_sft import prepare
        prepare()
    elif a.action=='check':
        from scripts.check_human_repair import check
        check(OUT,'chain_sft_cycle','balanced_chain_sft.ipynb')
    elif a.action=='submit':
        import json
        proof=json.loads((OUT/'browser-replay-check.json').read_text())
        if len(proof['results'])!=3 or not all(r['replay_verified'] for r in proof['results']):raise ValueError('actual browser prefix replay check required')
        from scripts.run_human_repair import submit
        submit(OUT)
    else:
        import scripts.watch_human_repair as watcher
        watcher.OUT=OUT;watcher.main(once=a.action=='snapshot')
