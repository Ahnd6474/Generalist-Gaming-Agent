"""Exactly-once private uploads of immutable offline project assets."""
import json
from pathlib import Path
from scripts.prepare_critic_ppo import ROOT,sha,dump


def main():
    from scripts.kaggle_identity import api_for
    profile='hyeonsoo15';out=ROOT/f'.tools/critic-ppo-{profile}-v1';api=api_for(profile)
    for plan in json.loads((out/'offline-upload-plan.json').read_text()):
        kind=plan['asset'];receipt=out/(kind+'-upload.json');intent=out/(kind+'-upload-intent.json')
        if receipt.exists():continue
        if intent.exists():raise RuntimeError('ambiguous upload; inspect dataset before retry: '+plan['dataset'])
        if sha(Path(plan['directory'])/plan['filename'])!=plan['sha256']:raise ValueError('offline upload changed')
        dump(intent,plan)
        result=api.dataset_create_new(plan['directory'],public=False,quiet=True,convert_to_csv=False)
        if getattr(result,'error',None):raise RuntimeError(result.error)
        dump(receipt,{'dataset':plan['dataset'],'url':result.url,'sha256':plan['sha256'],'private':True})
        print('PPO_OFFLINE_ASSET_UPLOADED',kind,result.url,flush=True)


if __name__=='__main__':main()
