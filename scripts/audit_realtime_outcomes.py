"""Verify physical outcomes behind points, and applied-head results in traces."""
from collections import Counter
import json
import statistics
import zipfile
from scripts.prepare_realtime_resume import OUT,dump


def audit():
    output=OUT/'output';read=lambda n:json.loads((output/n).read_text())
    comp=read('comparison.json');focus=read('focused/comparison.json');cases=comp['after']+focus['after']
    errors=Counter()
    for row in cases:errors.update(row.get('fallback_errors',{}))
    context=sum(n for e,n in errors.items() if 'context exceeds budget' in e)
    tower=[];applied=[]
    with zipfile.ZipFile(output/'focus-original-observations.zip') as z:
        for name in z.namelist():
            if not name.endswith('/transitions.jsonl') or not name.startswith('after-'):continue
            folder=name.split('/')[0];rows=[json.loads(l) for l in z.read(name).decode().splitlines()]
            if 'general_tower_v2' in folder:
                last=rows[-1]['reading_after']
                tower.append({'episode':folder,'final':last,'max_towers':max(r['reading_after'].get('details',{}).get('towers',0) for r in rows),
                    'max_kill_points':max(r['reading_after'].get('details',{}).get('kill_points',0) for r in rows),
                    'score_increases_without_kills':sum(r['reading_after'].get('value',0)>r['reading_before'].get('value',0)
                        and r['reading_after'].get('details',{}).get('kill_points',0)==r['reading_before'].get('details',{}).get('kill_points',0) for r in rows)})
            if 'general_target_v1' in folder:
                for r in rows:
                    m=r['action'].get('meta',{});proof=m.get('target_motion_head',{})
                    if not proof.get('accepted'):continue
                    before=r['reading_before'].get('details',{});after=r['reading_after'].get('details',{})
                    applied.append({'episode':folder,'step':r['step'],'physical_tool':r['action']['tool'],
                        'hit':after.get('hits',0)>before.get('hits',0),'miss':after.get('misses',0)>before.get('misses',0),
                        'estimated_horizon_s':proof.get('horizon_s'),
                        'actual_dispatch_s':(r['execution']['frame']-r['observation']['frame'])/20 if r.get('execution',{}).get('frame') is not None else None})
    groups={}
    for arm in ['before','after']:
        rows=comp[arm]+focus[arm];target=[r for r in rows if r['game']=='general_target_v1']
        groups[arm]={'target_raw_mean':statistics.mean(r['raw_score'] for r in target),'target_raw_scores':[r['raw_score'] for r in target]}
    value={'training_complete':True,'new_sft_steps':9,'cumulative_sft_steps':84,'policy':1194,'PPO_enabled':False,
        'target':groups,'tower_traces':tower,'tower_kill_success_episodes':sum(r['max_kill_points']>0 for r in tower),
        'tower_any_placement_episodes':sum(r['max_towers']>0 for r in tower),'tower_lives_zero_episodes':sum(r['final']['details'].get('lives')==0 for r in tower),
        'applied_target_head':{'actions':len(applied),'hit_increases':sum(r['hit'] for r in applied),'miss_increases':sum(r['miss'] for r in applied),
            'hit_fraction':sum(r['hit'] for r in applied)/len(applied) if applied else None,'actions_detail':applied,
            'selection_is_uncertain_cases_not_randomized_causal_ablation':True},
        'context_overflow_fallbacks':context,'all_fallback_error_counts':dict(errors),
        'tower_score_is_not_kill_success':True,'default_policy_promoted':False}
    dump(OUT/'outcome-audit.json',value)
    print(json.dumps({k:value[k] for k in ['tower_kill_success_episodes','tower_any_placement_episodes','tower_lives_zero_episodes','context_overflow_fallbacks']},ensure_ascii=False))
    return value


if __name__=='__main__':audit()
