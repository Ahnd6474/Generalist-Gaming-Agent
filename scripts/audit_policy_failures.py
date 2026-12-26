"""CPU audit of recorded observations and original model replies, not inference.

Replays the actual harness around fixed recorded responses to locate evidence
lost by adapters. It cannot measure what an LLM would choose under new prompts.
"""
import collections,copy,json,sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'.tools/official-relay-check/site'),str(ROOT/'.tools/score-calibration-v4/cpu-agent-runtime'),
    str(ROOT/'kaggle'),str(ROOT/'generalist-gaming-agent'),str(ROOT)]


def state(request):
    value={}
    for message in request['messages']:
        if not isinstance(message['content'],list):continue
        for part in message['content']:
            if part.get('type')!='text':continue
            try:item=json.loads(part['text'])
            except (ValueError,KeyError):continue
            if isinstance(item,dict):value.update(item)
    return value


def static_evidence(rows):
    from gga.scoring import normalize,floor_of
    from structured_actions import validate_target
    read=lambda p:json.loads(p.read_text(encoding='utf-8'))
    root=ROOT/'.tools/failure-cause-audit-v1'
    first=rows[0]['model_calls'][0]['request']
    validate_target({'op':'tool','name':'click','args':{'x':798,'y':630,'button':'left'}},first['response_schema'])
    coordinate_changes=[];correct_candidates=0;raw_hit=0
    for row in rows:
        if row['public_game_id']!='asteroid_capitalist':continue
        raw=json.loads(row['model_calls'][-1]['response']['choices'][0]['message']['content'])['args']
        physical=row['requested_action']['params']
        if (raw['x'],raw['y'])!=(physical['x'],physical['y']):
            coordinate_changes.append({'decision':row['decision_id'],'model_xy':[raw['x'],raw['y']],
                'physical_xy':[physical['x'],physical['y']],'grounding':row['requested_action']['meta'].get('ui_grounding')})
        raw_hit+=674<=raw['x']<=926 and 582<=raw['y']<=668
        d=state(row['model_calls'][0]['request'])
        correct_candidates+=any(674<=r['center'][0]<=926 and 582<=r['center'][1]<=668 for r in d.get('public_ui',{}).get('rectangles',[]))
    games=read(ROOT/'generalist-gaming-agent/games.json');games=games.get('games',games)
    comparisons=[]
    for model in ['policy1110','gemma4']:
        before=read(ROOT/f'.tools/score-calibration-v2/{model}/output/calibration/comparison.json')
        after=read(ROOT/f'.tools/score-calibration-v4/{model}/output/calibration/comparison.json')
        for old in before['results']:
            new=next((r for r in after['results'] if r['game_id']==old['game_id']),None)
            raw=old['render_stats']['best_by_minute'][0];sc=games[old['game_id']]['scoring']
            value=0 if raw is None else normalize(raw,sc['reference'],sc['direction'],floor_of(sc))
            comparisons.append({'model':model,'game':old['game_id'],'old_ten_minutes':old['normalized_score'],
                'old_first_minute':value,'new_first_minute':new['normalized_score'] if new else None,
                'matched_minute_delta':new['normalized_score']-value if new else None,'paired_seed':old['seed']})
    data=ROOT/'.tools/grounded-budget-v4/output/gga-grounded-budget-results'
    train=read(data/'correction-train.json');validation=read(data/'correction-validation.json')
    progress=read(data/'checkpoints/sft-final/progress.json');policy=read(data/'checkpoints/sft-final/policy.json')
    tokens=[c['response']['usage']['prompt_tokens'] for r in rows for c in r['model_calls']]
    roles=collections.Counter(c['request']['metadata'].get('agent_role') for r in rows for c in r['model_calls'])
    report={'kind':'saved data/code audit, not model counterfactual inference','new_gpu_runs':0,
        'score_comparisons':comparisons,
        'asteroid':{'human_button_region':[674,582,926,668],
            'region_provenance':'original public screenshots plus successful local native click fixture; no DOM/model oracle',
            'correct_target_allowed_by_schema':True,'correct_candidate_present_decisions':correct_candidates,
            'raw_model_clicks_in_button':raw_hit,'physical_clicks_in_button':0,'ui_refinement_changes':coordinate_changes},
        'model_boundary':{'prompt_tokens':[min(tokens),max(tokens)],'context_limit':8192,
            'model_replies':len(tokens),'finish_reasons':dict(collections.Counter(c['response']['choices'][0].get('finish_reason') for r in rows for c in r['model_calls'])),
            'roles':dict(roles)},
        'latest_sft':{'unique_corrections':len(train),'validation_rows':len(validation),
            'games':dict(collections.Counter(x['game'] for x in train)),
            'target_operations':dict(collections.Counter(x['target'].get('name',x['target']['op']) for x in train)),
            'call_agents':dict(collections.Counter(x['target'].get('agent') for x in train if x['target']['op']=='call')),
            'validation_ce_before':read(data/'validation-before-sft.json')['mean_ce'],
            'validation_ce_after':read(data/'validation-after-sft.json')['mean_ce'],
            'dataset_config':progress['config']['dataset'],'train_games':progress['config']['train_games'],
            'point_head_status':policy['stats'].get('point_head'),
            'scope':'latest correction set only; earlier checkpoint training history is not inferred absent'},
        'limits':['All113 replayed model choices were fixed recorded replies; removing feedback loss has not been tested with a real model.',
            'No same-duration ten-minute rerun, matched-seed distribution or one-factor model ablation; cannot establish regression causality.',
            'Local browser input checks verify event semantics, not the neural policy performance.']}
    (root/'evidence-audit.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    return report


def main():
    from gga.protocol import Observation,tools
    from submission.delegation import DelegationConfig
    from submission.llm_interface import LLMConfig
    from skill_runtime import install_classes
    import context_feedback
    folder=ROOT/'.tools/score-calibration-v4/policy1110/output/calibration/trace'
    rows=[json.loads(x) for x in (folder/'decisions.jsonl').read_text(encoding='utf-8').splitlines()]
    responses=[c['response'] for row in rows for c in row['model_calls']]
    captures=[];original=context_feedback.adapt
    def observe(request,variant):
        before=state(request);changed=original(request,variant);after=state(changed)
        captures.append({'before':{k:before.get(k) for k in ['public_action_feedback','public_effect','execution_flow']},
            'after':{k:after.get(k) for k in ['public_action_feedback','public_effect','execution_flow','execution_feedback']}})
        return changed
    context_feedback.adapt=observe
    class Backend:
        supports_tool_ppo=False
        def __init__(self):self.calls=[];self.index=0
        def complete(self,request):
            response=copy.deepcopy(responses[self.index]);self.index+=1
            self.calls.append({'request':request,'response':response});return response
    backend=Backend();cls=install_classes(ocr=lambda image:[],preserve_controllers=True)[0]
    agent=cls(backend,LLMConfig(model='test',max_images=1,max_tokens=192),
        DelegationConfig(max_calls=4,max_depth=3,max_tokens=192,max_time_s=30,max_frame_actions=8))
    agent.diagnostic_decision_id=None
    records=[]
    for row in rows:
        obs=Observation(image=(folder/row['screenshot']['path']).read_bytes(),elapsed_s=row['elapsed_s'],
            info=row['public_info'],held=row['held'],program_left_s=row['program_left_s'],
            last_action=row['previous_execution_ack'],frame=row['frame'])
        start=len(captures);action=agent.step(obs,tools(obs.info['width'],obs.info['height']))
        expected=row['requested_action']
        assert action.tool==expected['tool'] and action.params==expected['params'],(row['decision_id'],action,expected)
        decoded=state(row['model_calls'][0]['request']);rects=decoded.get('public_ui',{}).get('rectangles',[])
        point=action.params
        ranks=[i for i,r in enumerate(rects) if r['center']==[point.get('x'),point.get('y')]]
        records.append({'game':row['public_game_id'],'decision':row['decision_id'],'elapsed_s':row['elapsed_s'],
            'action':{'tool':action.tool,'params':action.params},'ui_candidate_indices':ranks,
            'guard_idle_decisions':decoded.get('current_decision',{}).get('idle_decisions'),
            'held':row['held'],'program_left_s':row['program_left_s'],
            'feedback_stages':captures[start:]})
        backend.calls.clear()
    assert backend.index==len(responses)
    summary={}
    for game in sorted({r['game'] for r in records}):
        rr=[r for r in records if r['game']==game]
        stages=[s for r in rr for s in r['feedback_stages']]
        get=lambda s,k:(s['before'].get(k) or {})
        summary[game]={'replayed_decisions':len(rr),
            'exact_output_matches':len(rr),'model_calls':sum(len(r['feedback_stages']) for r in rr),
            'input_repetition_warnings_before_compact':sum('stagnation_review' in get(s,'public_action_feedback') for s in stages),
            'effect_repetition_warnings_before_compact':sum(bool(get(s,'public_effect').get('warning')) for s in stages),
            'max_same_action_before_compact':max(get(s,'public_effect').get('same_action_count',0) for s in stages),
            'repetition_warnings_after_compact':sum(bool(s['after'].get('public_action_feedback')) or bool((s['after'].get('public_effect') or {}).get('warning')) for s in stages),
            'guard_nonzero_idle_decisions':sum(bool(r['guard_idle_decisions']) for r in rr),
            'neutral_held_but_active_program':sum(r['program_left_s']>0 and not r['held'].get('keys') and not r['held'].get('buttons') for r in rr),
            'click_matches_ui_center':sum(bool(r['ui_candidate_indices']) for r in rr),
            'matched_ui_ranks':dict(collections.Counter(str(i) for r in rr for i in r['ui_candidate_indices']))}
    out=ROOT/'.tools/failure-cause-audit-v1';out.mkdir(exist_ok=True)
    report={'kind':'scripted CPU harness replay of recorded replies; no new model decisions or scores',
        'decisions':len(rows),'model_replies':backend.index,'summary':summary,'records':records}
    (out/'feedback-replay.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    static_evidence(rows)
    print(json.dumps({'decisions':len(rows),'model_replies':backend.index,'summary':summary},ensure_ascii=False))

if __name__=='__main__':main()
