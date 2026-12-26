"""Local CPU-only reuse audit and SFT/preference export. Does not train."""
import argparse
import hashlib
import json
import sys
import zipfile
from collections import Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'kaggle'),str(ROOT)]
from pipeline_common import dump
from record_mining import mine_node,merge_rows,sampling_plan
from grounded_collection import suffix_rows
from collection_efficiency import usable
from branch_credit import Candidate,action_key
from correction_data import teacher_winner


def run(records,base,budget,out):
    out=out.resolve()
    if not out.is_relative_to(ROOT) or out.exists():raise ValueError('new project output required')
    for item in json.loads((records/'retrieval.json').read_text()):
        path=(records/item['file']).resolve()
        if not path.is_relative_to(records.resolve()) or hashlib.sha256(path.read_bytes()).hexdigest()!=item['sha256']:
            raise ValueError('retrieved log changed')
    train=json.loads((base/'correction-train.json').read_text());validation=json.loads((base/'correction-validation.json').read_text())
    holdouts={(r['game'],r['seed']) for r in validation};eval_seeds={1975001,1975002}
    additions=[];pairs=[];contexts={};coverage=[];cost={'full_suffixes':0,'screened_suffixes':0,'public_only_four_candidate_suffixes':0}
    nodes=json.loads((records/'source/correction-collection.json').read_text())
    inputs=[(row['game'],row['seed'],records/'source/correction-data'/row['game']/str(row['seed'])/'factual.json',row['reports']) for row in nodes]
    ppo=json.loads((budget/'ppo-nodes.json').read_text());groups={}
    for node in ppo:groups.setdefault((node['game'],node['seed']),[]).append(node)
    inputs.extend((game,seed,records/'budget/ppo-data'/game/str(seed)/'factual.json',reports) for (game,seed),reports in groups.items())
    skipped=0;unrecoverable=0;events=[]
    sft_cost={'full_suffixes':0,'screened_suffixes':0,'wall_seconds_full':0.,'wall_seconds_screened':0.,'nodes':0,'same_root_winner':0}
    for game,seed,path,reports in inputs:
        if (game,seed) in holdouts or seed in eval_seeds:skipped+=len(reports);continue
        factual=json.loads(path.read_text());assert factual['game']==game and factual['seed']==seed
        for step_index,step in enumerate(factual['steps']):
            if step.get('unexecuted') or 'after' not in step:continue
            before=step['before']['reading'];after=step.get('after',{}).get('reading',{})
            delta=(after['value']-before['value'] if before.get('metric_valid') and after.get('metric_valid') else None)
            if (delta not in (None,0)) or before.get('state')!=after.get('state'):
                events.append({'game':game,'seed':seed,'step':step_index,'action':step.get('action'),
                    'native_delta':delta,'state_before':before.get('state'),'state_after':after.get('state'),
                    'pixels_before':step['before']['pixels'],'pixels_after':step.get('after',{}).get('pixels'),
                    'source_policy':factual['version'],'sft_eligible':False,
                    'note':'observed transition; exact controller request was not recorded; not individual causal proof'})
        for node in reports:
            if not node.get('candidates'):continue
            rows,preferences,context=mine_node(factual,node)
            additions.extend(rows);pairs.extend(preferences)
            if context:contexts[context['id']]=context
            candidates=node['candidates'];outcomes=node['outcomes'];base_rows=outcomes[candidates[0]['key']]
            cost['full_suffixes']+=sum(len(outcomes[c['key']]) for c in candidates)
            screened=2
            for candidate in candidates[1:]:
                result=outcomes[candidate['key']]
                screened+=1+int(bool(result and base_rows and usable(result[0]) and usable(base_rows[0]) and result[0]['task_return']-base_rows[0]['task_return']>1e-4))
            cost['screened_suffixes']+=screened
            if node.get('continuation_source')=='public-teacher':
                from collection_efficiency import screened_comparisons
                objects=[Candidate(**c) for c in candidates]
                screened_outcomes,_,_=screened_comparisons(objects,lambda c,rep:(outcomes[c.key][rep],[]),margin=1e-4)
                original_winner=teacher_winner(objects,outcomes,1e-4)
                screened_winner=teacher_winner(objects,screened_outcomes,1e-4)
                sft_cost['same_root_winner']+=int((original_winner.key if original_winner else None)==(screened_winner.key if screened_winner else None))
                sft_cost['nodes']+=1
                sft_cost['full_suffixes']+=sum(len(outcomes[c['key']]) for c in candidates)
                sft_cost['screened_suffixes']+=screened
                for ci,candidate in enumerate(candidates):
                    results=outcomes[candidate['key']]
                    sft_cost['wall_seconds_full']+=sum(r.get('wall_s',0) for r in results)
                    sft_cost['wall_seconds_screened']+=sum(r.get('wall_s',0) for rep,r in enumerate(results)
                        if not ci or not rep or (usable(results[0]) and usable(base_rows[0]) and results[0]['task_return']-base_rows[0]['task_return']>1e-4))
            # Replay estimate for a public-only shortlist; not a measured GPU speedup.
            public=[candidates[0],*[c for c in candidates[1:] if c['source']=='forced']][:4]
            if len(public)==4:
                cost['public_only_four_candidate_suffixes']+=2+sum(1+int(usable(outcomes[c['key']][0]) and usable(base_rows[0]) and outcomes[c['key']][0]['task_return']-base_rows[0]['task_return']>1e-4) for c in public[1:])
            for candidate in candidates:
                results=outcomes.get(candidate['key'],[])
                coverage.append({'game':game,'seed':seed,'call_index':node['call_index'],'role':context['role'],
                    'candidate_source':candidate['source'],'target':candidate['value'],
                    'native_returns':[r.get('task_return') for r in results],
                    'verified':all(usable(r) for r in results),'wall_seconds':sum(r.get('wall_s',0) for r in results)})
                if node.get('continuation_source')=='public-teacher' and any(usable(r) and r['task_return']>=.05 for r in results):
                    # Old reports have actions but lack teacher request contexts.
                    # Do not recreate them from the root or current model.
                    if 'teacher_records' not in node:unrecoverable+=1
    for path in (records/'source/public-demonstrations').rglob('factual.json'):
        factual=json.loads(path.read_text());game,seed=factual['game'],factual['seed']
        if (game,seed) in holdouts or seed in eval_seeds:continue
        if factual.get('source')!='public-teacher' or factual.get('outcome',0)<.05:continue
        if factual['initial']['reading'].get('value') not in (0,None):continue
        teacher=[c['call_record'] for c in factual['calls']]
        actions=[{'trace':s['trace']} for s in factual['steps'] if not s.get('unexecuted')]
        recovered=suffix_rows(teacher,actions,game,seed,{'source':'recorded positive public teacher','individual_call_causal_effect_verified':False})
        for row in recovered:row['supervision_kind']='verified-positive-demonstration'
        additions.extend(recovered)
    merged,changes=merge_rows(train,additions,validation)
    assert not ({r['id'] for r in merged}&{r['id'] for r in validation})
    pairs=[p for p in pairs if p['context_id'] not in {r['id'] for r in validation}]
    unique={}
    for pair in pairs:
        key=(pair['context_id'],action_key(pair['chosen']),action_key(pair['rejected']),pair['continuation_source'])
        if key not in unique:unique[key]={**pair,'evidence_repetitions':[]}
        unique[key]['evidence_repetitions'].append({k:pair[k] for k in ['game','seed','source_call','paired_gains']})
    contradictory=[key for key in unique if (key[0],key[2],key[1],key[3]) in unique]
    preference_conflicts=[unique.pop(key) for key in contradictory]
    out.mkdir(parents=True)
    dump(out/'correction-train.json',merged);dump(out/'correction-validation.json',validation)
    dump(out/'preferences.json',list(unique.values()));dump(out/'contexts.json',list(contexts.values()))
    dump(out/'preference-conflicts.json',preference_conflicts)
    dump(out/'candidate-outcomes.json',coverage);dump(out/'sampling-plan.json',sampling_plan(merged))
    dump(out/'native-events.json',events)
    report={'existing_train_rows':len(train),'mined_candidates':len(additions),'merged_train_rows':len(merged),
        'validation_rows_unchanged':len(validation),'changes':changes,'preference_pairs':len(unique),
        'preference_evidence_comparisons':sum(len(p['evidence_repetitions']) for p in unique.values()),
        'preference_conflicts':len(preference_conflicts),
        'preference_contexts':len({p['context_id'] for p in pairs}),
        'training_games':dict(Counter(r['game'] for r in merged)),
        'action_strata':sampling_plan(merged)['counts'],'cost_replay':cost,'sft_screening_replay':sft_cost,
        'observed_native_events_without_training_context':len(events),
        'heldout_nodes_excluded':skipped,'positive_candidate_paths_missing_teacher_contexts':unrecoverable,
        'fresh_game_rollouts':0,'gpu_training_started':False,'performance_improvement_tested':False}
    dump(out/'report.json',report);print(json.dumps(report,ensure_ascii=False,indent=2))
    dump(out/'record-reuse-manifest.json',{'schema':'gga-record-reuse-v1','training_started':False,
        'original_validation_preserved':True,
        'files_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out.glob('*.json')}})
    upload=out/'upload';upload.mkdir()
    with zipfile.ZipFile(upload/'record-reuse.zip','w',zipfile.ZIP_DEFLATED,compresslevel=1) as archive:
        for path in out.glob('*.json'):archive.write(path,path.name)
    dump(upload/'package.json',{'manifest_sha256':hashlib.sha256((out/'record-reuse-manifest.json').read_bytes()).hexdigest(),
        'zip_sha256':hashlib.sha256((upload/'record-reuse.zip').read_bytes()).hexdigest(),'gpu_training_started':False})


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--records',type=Path,default=ROOT/'.tools/record-reuse-v1')
    parser.add_argument('--base',type=Path,default=ROOT/'.tools/grounded-resume-source-v1/source')
    parser.add_argument('--budget',type=Path,default=ROOT/'.tools/grounded-budget-v4/output/gga-grounded-budget-results')
    parser.add_argument('--out',type=Path,required=True);a=parser.parse_args();run(a.records,a.base,a.budget,a.out)
