"""Executed-success correction gates and small role-balanced retention replay."""
import json
from pathlib import Path
import random
from collections import Counter,defaultdict
from human_sft_data import inside,sha,lines


def accepted_reading(game,reading):
    d=reading.get('details',{})
    if reading.get('metric_valid') is not True:return False
    if game=='general_tower_v2':
        return d.get('towers',0)>=2 and d.get('kill_points',0)>=120 and d.get('lives',0)>=18 and d.get('wave',0)>=2 and d.get('phase')=='prep'
    return game=='general_target_v1' and d.get('hits',0)>=8 and reading.get('value',0)>=500


def load_corrections(root,expected):
    root=Path(root)
    if sha(inside(root,'manifest.json'))!=expected:raise ValueError('correction manifest changed')
    spec=json.loads((root/'manifest.json').read_text())
    if spec['schema']!='gga-goal-chain-correction-v1':raise ValueError('wrong correction schema')
    for name,digest in spec['files_sha256'].items():
        if sha(inside(root,name))!=digest:raise ValueError('correction file changed: '+name)
    result={}
    for split in ['train','validation']:
        rows=lines(root/(split+'.jsonl'))
        if len(rows)!=spec['rows' if split=='train' else 'validation_rows']:raise ValueError('correction count changed')
        for row in rows:
            if row['split']!=split or row.get('collector_injected_failure') or row.get('ppo_eligible') is not False or row.get('native_event_verified') is not True:
                raise ValueError('injected/rejected action cannot become positive SFT')
            if not accepted_reading(row['game'],row['verification']['final']):raise ValueError('missing native whole-goal success')
            if row['supervision']['future_results_in_prompt'] is not False or row['supervision']['teacher_private_state_in_prompt'] is not False:
                raise ValueError('future or privileged teacher prompt')
            evidence=row.get('public_evidence',{})
            if evidence.get('actual_find_ui_result'):
                target=row['target'];point=evidence['used_returned_center']
                public=evidence['actual_find_ui_result'];candidates=[public['target']] if public.get('target') else public.get('candidates',[])
                if not any(c.get('center') and [round(v) for v in c['center']]==point for c in candidates):raise ValueError('coordinates absent from actual UI result')
                from agent_runtime import payloads
                state,_,_=payloads(row['messages'])
                if public.get('observed_frame')!=state.get('frame'):raise ValueError('stale UI geometry in correction')
                if target.get('name')!='click' or [target['args']['x'],target['args']['y']]!=point:raise ValueError('UI result was not used')
                executed=row['execution_proof']
                if executed['physical_tool']!='click' or [executed['physical_params']['x'],executed['physical_params']['y']]!=point:
                    raise ValueError('UI result click was not actually executed')
            if '__ggaTeacher' in json.dumps(row['messages']) or 'native_after' in json.dumps(row['messages']):raise ValueError('private outcome leaked into messages')
        result[split]=rows
    if {r['split_group'] for r in result['train']}&{r['split_group'] for r in result['validation']}:raise ValueError('episode split leakage')
    if {r['id'] for r in result['train']}&{r['id'] for r in result['validation']}:raise ValueError('prompt split leakage')
    return result,spec


def retained_subset(rows,per_game,seed):
    groups=defaultdict(lambda:defaultdict(list))
    for row in rows:groups[row['game']][row['role']].append(row)
    rng=random.Random(seed);selected=[]
    for game,roles in sorted(groups.items()):
        for pool in roles.values():rng.shuffle(pool)
        names=sorted(roles);count=0
        while count<per_game and any(roles.values()):
            for name in names:
                if count>=per_game:break
                if roles[name]:selected.append(roles[name].pop());count+=1
    return selected


def load_records(cfg):
    from train_multigame import load_data
    from human_sft_cycle import fixed_validation
    from game_outcome_cycle import verify_input
    root=Path(cfg['outcome_input']);input_spec=verify_input(root,cfg['outcome_input_manifest_sha256'])
    correction=root/'correction';splits,spec=load_corrections(correction,cfg['human_manifest_sha256'])
    retention=Path(cfg['retention_data'])
    if sha(inside(retention,'manifest.json'))!=cfg['retention_manifest_sha256']:raise ValueError('retention identity changed')
    teacher,_=load_data(retention)
    teacher_spec=json.loads((retention/'manifest.json').read_text())
    if set(cfg['retention_games'])!={r['game'] for r in teacher}:raise ValueError('retention coverage changed')
    kept=retained_subset(teacher,cfg['retention_per_game'],cfg['sampling_seed'])
    records=[(r,retention,'existing-demonstration',1.) for r in kept]
    records += [(r,correction,'goal-chain-correction',2. if r.get('public_evidence',{}).get('used_returned_center') else r['sft_weight']) for r in splits['train']]
    validation=[(r,correction,'goal-chain-correction','native-goal-new-episode-and-viewport') for r in splits['validation']]
    validation += [(r,retention,'existing-demonstration','native-episode-holdout') for r in fixed_validation(lines(retention/'validation.jsonl'),2,cfg['validation_seed'])]
    extra=root/'loss-validation'
    validation += [(r,extra,'native-loss-reuse','shared-pixels-diagnostic' if r.get('shares_any_training_pixels') else 'native-episode-holdout') for r in lines(extra/'validation.jsonl')]
    def pictures(row,data_root):
        values=set()
        for message in row['messages']:
            if not isinstance(message['content'],list):continue
            for part in message['content']:
                if part['type']!='image':continue
                if data_root==retention:digest=teacher_spec['files_sha256'][part['path']]
                elif data_root==correction:digest=spec['files_sha256'][part['path']]
                else:digest=input_spec['files_sha256']['loss-validation/'+part['path']]
                values.add(digest)
        return values
    training_images=set().union(*(pictures(r,data_root) for r,data_root,_,_ in records))
    marked=[]
    for row,data_root,origin,panel in validation:
        if pictures(row,data_root)&training_images:
            if origin=='goal-chain-correction':raise ValueError('new correction validation screenshot overlaps training')
            panel='shared-pixels-diagnostic'
        marked.append((row,data_root,origin,panel))
    validation=marked
    covered={r['game'] for r,_,_,_ in validation}
    for game in sorted(set(cfg['retention_games'])-covered):
        validation += [(r,retention,'training-probe','train-diagnostic-not-validation') for r in fixed_validation([r for r in kept if r['game']==game],2,cfg['validation_seed'])]
    ids={r['id'] for r,_,_,_ in records}
    if any(r['id'] in ids for r,_,_,p in validation if p!='train-diagnostic-not-validation'):raise ValueError('held-out ID in training')
    evaluation=set(cfg['eval_seeds'])|set(cfg['focus_eval_seeds'])
    if any(r.get('seed') in evaluation for r,_,_,_ in records+validation):raise ValueError('data/eval seed overlap')
    plan={'teacher_rows':len(kept),'teacher_games':len({r['game'] for r in kept}),'correction_rows':len(splits['train']),
        'correction_validation_rows':len(splits['validation']),'effective_rows_per_epoch':len(records),
        'source_counts':dict(Counter(o for _,_,o,_ in records)),'loss_panel_counts':dict(Counter(p for _,_,_,p in validation)),
        'loss_games':len({r['game'] for r,_,_,_ in validation}),'correction_kinds':dict(Counter(r['kind'] for r in splits['train'])),
        'correction_scenarios':dict(Counter(r['failure_context_kind'] for r in splits['train'])),
        'grounded_click_weight':2.,'other_weight':1.,'productive_wait_weight':.25,'old_human_actor_included':False,
        'injected_failure_targets_included':False,'ppo_enabled':False}
    return records,validation,plan
