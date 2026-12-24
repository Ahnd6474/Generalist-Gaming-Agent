"""Observed tool choices and bounded physical follow-ups; never reward labels."""
import json
from collections import Counter
from action_audit import parsed_reply


def physical(row):
    if not row.get('execution',{}).get('ok'):return False
    action=row.get('action',{})
    if action.get('tool') in {'click','move','press_key','scroll'}:return True
    return action.get('tool')=='sequence' and any(s.get('keys') or s.get('buttons')
        for s in action.get('params',{}).get('steps',[]))


def summarize(folder):
    rows=[json.loads(line) for line in (folder/'transitions.jsonl').read_text().splitlines()]
    choices=Counter();followups=Counter();verifications=Counter();origins=Counter();statuses=Counter();seen=set();errors=[];budgets=[]
    for i,row in enumerate(rows):
        origins[row.get('action',{}).get('meta',{}).get('source','unknown')]+=1
        for call in row.get('calls',[]):
            if call.get('context_budget'):budgets.append(call['context_budget'])
            value=parsed_reply(call)
            if value and value.get('op')=='tool':
                name=value.get('name','unknown');choices[name]+=1
                if name in {'find_ui','track_objects','verify_transition'} and any(physical(r) for r in rows[i:i+4]):
                    followups[name]+=1
        for event in row.get('trace',{}).get('events',[]):
            result=event.get('tool_result') or event.get('result') or {}
            if event.get('tool_call',{}).get('name')=='verify_transition':verifications[result.get('status','unknown')]+=1
            if result.get('status')=='tool_error':errors.append(result.get('error'))
            if result.get('tool')=='run_skill':result=result.get('result',{})
            experiment=result.get('experiment_id')
            if experiment and result.get('status') not in {'pending','running'} and experiment not in seen:
                statuses[result.get('status','unknown')]+=1;seen.add(experiment)
    return {'model_tool_choices':dict(choices),'queries_with_accepted_input_within_4_steps':dict(followups),
        'verification_outcomes':dict(verifications),'experiment_outcomes':dict(statuses),
        'physical_origins':dict(origins),'tool_errors':errors,
        'context_budget':{'compacted_calls':len(budgets),'peak_before_tokens':max((b['before_tokens'] for b in budgets),default=None),
            'peak_after_tokens':max((b['after_tokens'] for b in budgets),default=None)},
        'scope':'descriptive counts only; follow-up is not causality, predicate/completed is not native success'}
