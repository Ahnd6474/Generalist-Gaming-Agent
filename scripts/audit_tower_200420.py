"""Read-only audit of the completed policy200300/200420 local artifacts."""
import collections
import json
import zipfile
from human_play.paths import ROOT


def transitions(experiment,arm,game,seed):
    with zipfile.ZipFile(ROOT/'.tools'/experiment/'output/training-audit.zip') as z:
        return [json.loads(line) for line in z.read(f'{arm}-{game}-{seed}/transitions.jsonl').decode().splitlines()]


def main():
    out=ROOT/'.tools/chain-replay-repair-v2';panels={}
    for arm,experiment in [('baseline','balanced-chain-sft-v1'),('after','chain-replay-repair-v2')]:
        panels[arm]=[]
        metrics=json.loads((out/'output'/(arm+'.json')).read_text())
        for row in metrics:
            if row['game'] not in {'general_tower_v2','general_target_v1'}:continue
            ts=transitions(experiment,arm,row['game'],row['seed'])
            r={k:row.get(k) for k in ['game','seed','policy_version','raw_score','last_details','latency_mean_s','repeated_steps']}
            r['action_histogram']=dict(collections.Counter(
                t['action']['params'].get('key') if t['action']['tool']=='press_key' else t['action']['tool'] for t in ts))
            if row['game']=='general_tower_v2':
                details=[t['reading_after'].get('details',{}) for t in ts]
                r['first_tower_s']=next((t['elapsed_s'] for t,d in zip(ts,details) if d.get('towers',0)>0),None)
                r['third_tower_s']=next((t['elapsed_s'] for t,d in zip(ts,details) if d.get('towers',0)>=3),None)
                r['first_wave_s']=next((t['elapsed_s'] for t,d in zip(ts,details) if d.get('wave',0)>=1),None)
                r['wave_bonus_points']=row['raw_score']-row['last_details']['kill_points']
                r['toolbar_clicks']=[{'step':t['step'],'t':t['elapsed_s'],'params':t['action']['params']}
                    for t in ts if t['action']['tool']=='click' and t['action']['params'].get('y',0)>=710]
            panels[arm].append(r)
    reports=[]
    for f in [ROOT/'.tools/balanced-chain-sft-v1/output/collection-reports.json',out/'output/collection-reports.json']:
        reports+=json.loads(f.read_text())
    counts=collections.Counter();labels=[]
    for row in json.loads((out/'output/correction-train.json').read_text()):
        if row['game']!='general_tower_v2':continue
        e=row['evidence'];found=[]
        for report in reports:
            if report['game']!=row['game'] or report['seed']!=row['seed'] or report.get('node')!=e['parent_call']:continue
            for os in report.get('outcomes',{}).values():
                for o in os:
                    if not o.get('valid') or o.get('suffix_seed')!=e['suffix_seed']:continue
                    aa=o['actions']
                    for i,a in enumerate(aa):
                        if a['step']!=e['window_steps'][0] or a['reading'].get('details',{}).get('kill_points')!=e['native_after']:continue
                        if not any(d.get('value')==row['target'] for d in a.get('model_decisions',[])):continue
                        before=aa[i-1]['reading'].get('details',{}) if i else {}
                        if before.get('kill_points')!=e['native_before']:continue
                        found.append((before['towers'],a['reading']['details']['towers']))
        states={b>a for a,b in found}
        category='placement_during_gain' if states=={True} else 'no_tower_count_increase' if states=={False} else 'unresolved'
        counts[category]+=1;labels.append({'id':row['id'],'target':row['target'],'matching_tower_counts':found,'category':category})
    report={'source_policy':200300,'after_policy':200420,'panels':panels,'tower_local_labels':dict(counts),'labels':labels,
        'clock_confound':{'baseline_seed':9845002,'source':'downloaded SHA-verified actual screenshots',
            'observed_speed':{'baseline-step10.jpg':'1x','baseline-step11.jpg':'2x','baseline-step12.jpg':'3x','after-step39.jpg':'1x'},
            'score2072':{'kill_points':672,'wave_clear_bonus':1400,'wave':8,'towers':5,'final_lives':0}},
        'causal_limit':'No controlled retraining ablation; label co-occurrence is not proof of individual action contribution.'}
    target=out/'tower-audit/analysis.json';target.parent.mkdir(exist_ok=True);target.write_text(json.dumps(report,indent=2),encoding='utf8')
    print('TOWER_AUDIT_SAVED',target,'label_quality',dict(counts))


if __name__=='__main__':main()
