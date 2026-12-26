"""Extract paired SFT labels/preferences from immutable training records.

Never turn missing contexts, evaluation episodes, costs alone, or stale PPO
probabilities into training labels. Positive trajectory labels remain weaker
than paired root corrections.
"""
import copy
import hashlib
import itertools
import json
from collections import Counter
from pathlib import Path
from branch_credit import action_key
from correction_data import correction_row,context_key
from collection_efficiency import usable


def paired_gain(better,worse,margin):
    if len(better)!=2 or len(worse)!=2 or not all(usable(r) for r in better+worse):return None
    gains=[a['task_return']-b['task_return'] for a,b in zip(better,worse)]
    if not all(g>margin for g in gains):return None
    # Common random numbers are required. Missing pair identities cannot be
    # inferred from list positions or similar-looking native scores.
    if any(a.get('suffix_seed') is None or a.get('suffix_seed')!=b.get('suffix_seed') for a,b in zip(better,worse)):
        return None
    if len({r['suffix_seed'] for r in better})!=2:return None
    return gains


def mine_node(factual,node,*,margin=1e-4):
    index=node['call_index'];call=factual['calls'][index];request=call['request']
    candidates=node.get('candidates',[]);outcomes=node.get('outcomes',{})
    if not candidates:return [],[],None
    if factual.get('source','policy')!='policy':raise ValueError('policy factual trajectory required')
    if any(c['key']!=action_key(c['value']) for c in candidates):raise ValueError('candidate identity mismatch')
    original=candidates[0]
    actual=json.loads(call['response']['choices'][0]['message']['content'])
    if action_key(original['value'])!=action_key(actual):raise ValueError('root request/choice mismatch')
    context={'id':context_key(request),'request':request,'game':factual['game'],'seed':factual['seed'],
        'role':request['metadata']['agent_role'],'parent_call':index}
    pairs=[]
    for left,right in itertools.combinations(candidates,2):
        for chosen,rejected in [(left,right),(right,left)]:
            gain=paired_gain(outcomes.get(chosen['key'],[]),outcomes.get(rejected['key'],[]),margin)
            if gain is not None:
                pairs.append({'context_id':context['id'],'game':factual['game'],'seed':factual['seed'],
                    'chosen':chosen['value'],'rejected':rejected['value'],'paired_gains':gain,
                    'continuation_source':node.get('continuation_source','frozen-policy'),
                    'ppo_eligible':False,'source_call':index})
    eligible=[]
    for candidate in candidates[1:]:
        gain=paired_gain(outcomes.get(candidate['key'],[]),outcomes.get(original['key'],[]),margin)
        if gain is not None:eligible.append((candidate,gain))
    rows=[]
    if eligible:
        winner,gains=max(eligible,key=lambda x:min(x[1]))
        row=correction_row(request,winner['value'],factual['game'],factual['seed'],kind='root-correction',
            evidence={'source':'immutable paired training record','parent_call':index,'paired_gains':gains,
                'prefix_verified':True,'continuation_source':node.get('continuation_source','frozen-policy'),
                'policy_version':factual['version'],'not_a_policy_value_estimate':True})
        row['origin']='record-mined-paired';rows.append(row)
    return rows,pairs,context


def merge_rows(existing,additional,validation):
    protected={r['id'] for r in validation};merged={r['id']:copy.deepcopy(r) for r in existing}
    conflicts=[];blocked=0;added=0;upgraded=0
    groups={}
    for row in additional:groups.setdefault(row['id'],[]).append(row)
    for key,group in groups.items():
        if key in protected:blocked+=len(group);continue
        roots=[r for r in group if r['supervision_kind']=='root-correction']
        choices={action_key(r['target']) for r in roots}
        old=merged.get(key)
        if old and old['supervision_kind']=='root-correction':choices.add(action_key(old['target']))
        if len(choices)>1:
            conflicts.append({'id':key,'reason':'incompatible paired root labels; retain existing and quarantine additions',
                'targets':[r['target'] for r in roots]});continue
        chosen=(roots or group)[0]
        if old is None:merged[key]=chosen;added+=1
        elif old['supervision_kind']!='root-correction' and roots:
            merged[key]=chosen;upgraded+=1
    return list(merged.values()),{'new_unique_rows':added,'upgraded_contexts':upgraded,
        'blocked_validation_contexts':blocked,'conflicts':conflicts}


def action_stratum(value):
    if value.get('op') in {'call','return'}:return value['op']
    name=value.get('name','unknown');args=value.get('args',{})
    if args.get('key')=='Enter' or args.get('keys')==['Enter']:return 'startup-key'
    if name in {'click','object_action','hold_pointer','drag'}:return 'pointer-input'
    if name in {'press_key','hold_keys','input_program','sequence','navigate_maze','track_paddle','run_skill'}:return 'input-or-controller'
    return 'read-or-other'


def sampling_plan(rows):
    counts=Counter((r['game'],r['role'],action_stratum(r['target'])) for r in rows)
    maximum=max(counts.values(),default=1)
    return {'counts':{'/'.join(k):v for k,v in sorted(counts.items())},
        'weights':[{'id':r['id'],'stratum':action_stratum(r['target']),
            'suggested_weight':min(4.,(maximum/counts[r['game'],r['role'],action_stratum(r['target'])])**.5)} for r in rows],
        'applied_to_training':False,'note':'bounded suggested curriculum; no evaluation contexts used'}


def load_reuse_dataset(folder,expected_sha256,cfg):
    from correction_data import data_gate
    folder=Path(folder).resolve();manifest=folder/'record-reuse-manifest.json'
    if not expected_sha256 or hashlib.sha256(manifest.read_bytes()).hexdigest()!=expected_sha256:
        raise ValueError('reuse manifest must match pinned SHA')
    proof=json.loads(manifest.read_text())
    if proof['schema']!='gga-record-reuse-v1':raise ValueError('unknown reuse dataset')
    if not {'correction-train.json','correction-validation.json'}<=proof['files_sha256'].keys():
        raise ValueError('reuse manifest must certify both splits')
    for name,expected in proof['files_sha256'].items():
        path=(folder/name).resolve()
        if not path.is_relative_to(folder) or hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
            raise ValueError('reuse dataset changed: '+name)
    train=json.loads((folder/'correction-train.json').read_text())
    validation=json.loads((folder/'correction-validation.json').read_text())
    if {r['id'] for r in train}&{r['id'] for r in validation}:raise ValueError('reuse context split leakage')
    if {(r['game'],r['seed']) for r in train}&{(r['game'],r['seed']) for r in validation}:raise ValueError('reuse seed split leakage')
    if any(r['game'] not in cfg['train_games'] or r['seed'] in cfg['eval_seeds'] for r in train+validation):
        raise ValueError('evaluation game/seed cannot enter SFT')
    quality={'train':data_gate(train,cfg['train_games'],cfg['dataset']['train_gate']),
             'validation':data_gate(validation,cfg['train_games'],cfg['dataset']['validation_gate'])}
    if not all(gate['passed'] for gate in quality.values()):raise ValueError('reused SFT data gate failed')
    return train,validation,quality
