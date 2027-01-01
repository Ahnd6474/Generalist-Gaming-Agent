"""Audit actual retained call/episode/seed masses without loading6GB tensors."""
import json,zipfile
from human_play.paths import ROOT,configure_runtime
configure_runtime()
from guarded_outcome_reward import advantages
from batch_stability import profile,ess
from synchronous_ppo import full_game_batches,write_json


def main():
    root=ROOT/'.tools/guarded-outcome-ppo-v1'
    cfg=json.loads((root/'deployment.json').read_text())['config']
    cfg['cost_multipliers']=cfg['initial_cost_multipliers'];records=[]
    with zipfile.ZipFile(root/'output/training-audit.zip') as z:
        for n in z.namelist():
            if n.startswith('round-0-') and n.endswith('call-value-credit.json'):
                records.extend(json.loads(z.read(n))['calls'])
    actor=advantages(records,cfg);report=profile(actor)
    report['total_recorded_calls']=len(records)
    report['discarded_ineligible_calls']=len(records)-len(actor)
    report['candidate_actual_call_batches']={str(n):[len(b) for b in full_game_batches(actor,cfg['train_games'],cfg['sampling_seed'],n)] for n in [1,2,4]}
    report['independent_seed_shortages']={g:r['unique_seeds'] for g,r in report['by_game'].items() if r['unique_seeds']<2}
    report['gradient_stability_measured']=False
    report['total_episodes']=sum(v['episodes'] for v in report['by_game'].values())
    report['total_unique_game_seed_clusters']=sum(v['unique_seeds'] for v in report['by_game'].values())
    report['weighted_call_ess']=ess([r['weight'] for r in actor])
    write_json(ROOT/'.tools/full-buffer-ppo-v1/record-profile.json',report)
    print(json.dumps({k:v for k,v in report.items() if k!='by_game'},ensure_ascii=False))
    for g in ['general_tower_v2','general_target_v1']:print(g,json.dumps(report['by_game'][g]))


if __name__=='__main__':main()
