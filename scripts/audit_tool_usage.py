"""Read-only audit of policy choices, execution evidence and proposal coverage."""
import argparse
import ast
from collections import Counter,defaultdict
import copy
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'.tools/branch-sft-recovery-v1/tool-usage-audit'
FOCUS=['notes','run_skill','remember_skill','skill_library','inspect_experiment',
       'scene_snapshot','verify_transition','find_ui','track_objects','track_paddle','navigate_maze']
EXECUTABLE={'click','move','press_key','hold_keys','key_down','key_up','drag','scroll','hold_pointer',
            'input_program','sequence','object_action','navigate_maze','track_paddle','release_inputs'}


def decode(call):
    try:return json.loads(call['response']['choices'][0]['message']['content'])
    except (ValueError,KeyError,TypeError):return {}


def name_of(value):
    if value.get('op')=='call':return 'subagent:'+str(value.get('agent'))
    return value.get('name',value.get('tool',value.get('op','unknown')))


def allowed(request):
    result=set()
    for branch in request.get('response_schema',{}).get('oneOf',[]):
        p=branch.get('properties',{})
        result.update(p.get('name',{}).get('enum',[]))
        result.update('subagent:'+a for a in p.get('agent',{}).get('enum',[]))
    return result


def summarize_factuals(factuals):
    choices=Counter();available=Counter();states=defaultdict(Counter);roles=Counter();by_game={}
    outcomes=defaultdict(Counter);query_inputs=defaultdict(Counter);examples=[];memory=[]
    for factual in factuals:
        game=factual['game'];local=Counter()
        event_index={e.get('sample_id'):(step,e) for step in factual['steps']
                     for e in step.get('trace',{}).get('events',[]) if e.get('sample_id') is not None}
        for call in factual['calls']:
            value=decode(call);name=name_of(value);choices[name]+=1;local[name]+=1
            available.update(allowed(call['request']));roles[call['request'].get('metadata',{}).get('agent_role','unknown')]+=1
            native=(call.get('clock_before') or factual['steps'][call['step']]['before'])['reading']
            states[name][native.get('state','unknown')]+=1
            if value.get('memory'):memory.append({'game':game,'value':value['memory']})
            found=event_index.get(call['response'].get('_sample_id'))
            if found and name in FOCUS:
                step,event=found;result=event.get('tool_result',{})
                status=result.get('status','returned_without_status') if isinstance(result,dict) else 'nonobject_result'
                outcomes[name][str(status)]+=1
                physical=step.get('action') or {};ack=step.get('after',{}).get('last_action',{})
                query_inputs[name]['same_step_input' if physical.get('tool') in EXECUTABLE else 'same_step_no_physical_input']+=1
                if physical.get('tool') in EXECUTABLE and ack.get('ok') is True:query_inputs[name]['same_step_acknowledged_input']+=1
                if len(examples)<20:
                    examples.append({'game':game,'seed':factual['seed'],'call_step':call['step'],'choice':value,
                        'result_summary':{k:v for k,v in (result.items() if isinstance(result,dict) else []) if k in ['status','reason','center','snapshot_id','ambiguous']},
                        'same_step_action':physical,'ack':ack,
                        'reading_before':step['before']['reading'],'reading_after':step['after']['reading']})
        by_game[game]=by_game.get(game,Counter())+local
    return {'scope':'30 real policy1110 factual episodes / 6 focused games; no teacher suffixes or new queued run',
        'episodes':len(factuals),'games':len(by_game),'model_calls':sum(choices.values()),'choices':dict(choices),
        'availability':dict(available),'roles':dict(roles),'by_game':{g:dict(c) for g,c in by_game.items()},
        'native_state_at_call':{k:dict(v) for k,v in states.items()},'tool_results':{k:dict(v) for k,v in outcomes.items()},
        'query_input_chain':{k:dict(v) for k,v in query_inputs.items()},'examples':examples,
        'memory_updates':len(memory),'memory_examples':memory[:6],
        'input_chain_warning':'same-step acknowledged input is sequence evidence, not proof of causal tool benefit'}


def baseline(rows):
    counters={k:Counter() for k in ['choices','tools','roles','sources','categories']}
    for row in rows:
        audit=row.get('action_audit',{})
        counters['choices'].update(audit.get('model_choices',{}));counters['tools'].update(row.get('tools',{}))
        counters['roles'].update(row.get('roles',{}));counters['sources'].update(audit.get('sources',{}));counters['categories'].update(audit.get('categories',{}))
    return {'scope':'policy1110 full before evaluation, real time,38games*2seeds; not official Kaggle score',
        'episodes':len(rows),'games':len({r['game'] for r in rows}),'model_calls':sum(r.get('model_calls',0) for r in rows),
        **{k:dict(v) for k,v in counters.items()},'started':sum(bool(r.get('started')) for r in rows),
        'accepted_non_skip_inputs':sum(r.get('action_audit',{}).get('accepted_non_skip_inputs',0) for r in rows),
        'fallback_steps':sum(r.get('fallback_steps',0) for r in rows),'rejected_inputs':sum(r.get('rejected_inputs',0) for r in rows),
        'cached_read_repeats':sum(r.get('action_audit',{}).get('cached_read_repeats',0) for r in rows)}


def replay_candidates(factuals,cfg,ocr):
    from failure_sampling import select_failures
    from grounded_candidates import proposal_pool
    from branch_credit import make_candidates,action_key
    from unittest.mock import patch
    pool_counts=Counter();forced=Counter();all_selected=Counter();available=Counter();categories=Counter()
    cases=[];duplicates=[];rejections=Counter();kind=Counter()
    for factual in factuals:
        local=copy.deepcopy(cfg)
        split='validation' if factual['seed'] in {s+cfg['train_games'].index(factual['game'])*100 for s in cfg['branch_validation_seeds']} else 'train'
        count=1 if split=='validation' else cfg['branch']['nodes_per_episode']
        for selection in select_failures(factual,count,local):
            index=selection['index'];call=factual['calls'][index];request=call['request'];seed=factual['seed']+index
            original=decode(call);available.update(allowed(request));kind[selection['kind']]+=1
            proposals,evidence=proposal_pool(request,seed=seed,ocr=ocr)
            unique={action_key(p['value']):p for p in proposals}
            pool_counts.update(name_of(p['value']) for p in unique.values())
            case={'game':factual['game'],'seed':factual['seed'],'split':split,'call_index':index,
                'failure_kind':selection['kind'],'available_focus':[t for t in FOCUS if t in allowed(request)],
                'pool_names':dict(Counter(name_of(p['value']) for p in unique.values()))}
            try:
                # Reuse the actual computed proposals, avoiding a duplicate OCR.
                # Candidate selection is the production make_candidates function.
                with patch('grounded_candidates.grounded_pool',return_value=(proposals,{'source':'recorded public observation audit'})):
                    candidates=make_candidates(request,original,[],count=4,seed=seed,ocr=ocr)
                names=[name_of(c.value) for c in candidates]
                all_selected.update(names)
                forced.update(name_of(c.value) for c in candidates if c.source=='forced')
                categories.update(c.evidence.get('category','factual') for c in candidates)
                case.update(selected_names=names,selected_values=[c.value for c in candidates],
                            selected_distinct_names=len(set(names)))
                if len(set(names))<len(names):duplicates.append(case)
            except ValueError as error:
                case['rejected']=str(error);rejections[str(error)]+=1
            cases.append(case)
            print('TOOL_CANDIDATE_AUDIT',len(cases),factual['game'],case.get('selected_names',case.get('rejected')),flush=True)
    return {'scope':'CPU replay of new deployed 4-candidate generator over recorded failure contexts; real OCR, no new model/game rollout',
        'nodes':len(cases),'failure_kinds':dict(kind),'available_requests':dict(available),'pool_names':dict(pool_counts),
        'forced_candidate_names':dict(forced),'selected_including_factual':dict(all_selected),'categories':dict(categories),
        'rejections':dict(rejections),'same_name_multiple_candidates':len(duplicates),'cases':cases,
        'same_name_warning':'same tool with different targets can be useful; name repetition alone is not an error',
        'split_ownership_filter_applied':False}


def retention(cfg):
    from branch_sft_cycle import retention_rows
    folder=ROOT/'.tools/ui-expansion-training-v1/data'
    excluded=set(cfg['eval_seeds'])|set(cfg['selection_eval_seeds'])
    rows=retention_rows(folder,cfg['retention_games'],excluded,cfg['dataset']['retention_per_game'],cfg['sampling_seed'])
    return {'scope':'planned old native-success retention before new validation-context exclusion, not newly collected labels',
        'rows':len(rows),'games':len({r['game'] for r in rows}),
        'choices':dict(Counter(name_of(r['target']) for r in rows)),
        'roles':dict(Counter(r['role'] for r in rows))}


def pinned_provenance(root,names):
    """Compare audited logic with the submitted notebook, normalizing newlines."""
    path=root/'deploy/branch-recovery.ipynb'
    deployment=json.loads((root/'deployment.json').read_text(encoding='utf-8'))
    sources=None
    for cell in json.loads(path.read_text(encoding='utf-8'))['cells']:
        text=''.join(cell.get('source',[]))
        if cell.get('cell_type')!='code' or 'SOURCES' not in text:continue
        for statement in ast.parse(text).body:
            if isinstance(statement,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='SOURCES' for t in statement.targets):
                sources=ast.literal_eval(statement.value)
    if sources is None:raise ValueError('missing pinned notebook sources')
    matches={name:sources[name].replace('\r\n','\n')==(ROOT/'kaggle'/name).read_text(encoding='utf-8') for name in names}
    notebook_matches=hashlib.sha256(path.read_bytes()).hexdigest()==deployment['notebook_sha256']
    if not notebook_matches or not all(matches.values()):raise ValueError('audit logic differs from pinned deployment')
    return {'notebook_sha256_matches_deployment':notebook_matches,'source_text_matches_after_newline_normalization':matches}


def main():
    p=argparse.ArgumentParser();p.add_argument('--candidates',action='store_true');args=p.parse_args()
    sys.path[:0]=[str(ROOT/'kaggle'),str(ROOT),str(ROOT/'.tools/official-relay-check/site')]
    os.environ['GGA_HARNESS_ROOT']=str(ROOT/'.tools/ui-expansion-training-v1/game-runtime/generalist-gaming-agent')
    root=ROOT/'.tools/branch-sft-recovery-v1';OUT.mkdir(parents=True,exist_ok=True)
    facts=[json.loads(f.read_text(encoding='utf-8')) for f in sorted((root/'source/collection').rglob('factual.json'))]
    if any(f.get('source','policy')!='policy' or f['version']!=1110 for f in facts):raise ValueError('wrong factual policy')
    cfg=json.loads((root/'deployment.json').read_text())['config']
    report={'factual':summarize_factuals(facts),'real_baseline':baseline(json.loads((root/'source/before.json').read_text())),
        'retention':retention(cfg),'source_sha256':{n:hashlib.sha256((ROOT/'kaggle'/n).read_bytes()).hexdigest()
            for n in ['grounded_candidates.py','branch_credit.py','grounded_collection.py','skill_runtime.py']}}
    report['pinned_provenance']=pinned_provenance(root,report['source_sha256'])
    target=OUT/'report.json';target.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    if args.candidates:
        from offline_ocr import OCRProcess
        cache={}
        with OCRProcess(ROOT/'.tools/perception/venv/Scripts/python.exe',ROOT/'.tools/perception/bundle') as worker:
            def ocr(image):
                key=hashlib.sha256(image).hexdigest()
                if key not in cache:cache[key]=worker(image)
                return copy.deepcopy(cache[key])
            report['candidate_replay']=replay_candidates(facts,cfg,ocr)
        target.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print('TOOL_USAGE_REPORT',target,flush=True)


if __name__=='__main__':main()
