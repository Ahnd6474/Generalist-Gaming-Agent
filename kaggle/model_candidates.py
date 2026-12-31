"""Model-authored, capability-stratified SFT interventions; never PPO draws."""
import copy
import json
import time

VERSION='model-diverse-candidates-v1'
DIRECT={'click','press_key','move','drag','hold_keys','hold_pointer','key_down','key_up',
        'object_action','sequence','input_program','scroll'}
OBSERVE={'scene_snapshot','find_ui','track_objects','vision','crop','predict_point','recall_observation'}
REFLECT={'verify_transition','notes','remember_skill','skill_library','inspect_experiment'}
CONTROLLERS={'track_paddle','navigate_maze'}


def information_free(request,value):
    """Known-empty library reads and read-only nonexistent notes are not fixes."""
    from agent_runtime import payloads
    state,_,_=payloads(request['messages'])
    if value.get('name')=='skill_library':
        return state.get('interaction_state',{}).get('option_count')==0
    if value.get('name')=='notes' and 'value' not in value.get('args',{}):
        notes=state.get('notes')
        return isinstance(notes,dict) and value.get('args',{}).get('key') not in notes
    return False


def useful_schema(request,family):
    schema=family_schema(request['response_schema'],family)
    if schema is None:return None
    if family in {'reflect','alternative'}:
        kept=[]
        for b in schema['oneOf']:
            p=b.get('properties',{});names=p.get('name',{}).get('enum',[])
            if names==['skill_library'] and information_free(request,{'name':'skill_library'}):continue
            if names==['notes']:
                args=p['args'];args['required']=list(dict.fromkeys([*args.get('required',[]),'value']))
            kept.append(b)
        schema['oneOf']=kept
    return schema if schema['oneOf'] else None


def tool_name(value):
    return ('call:'+value.get('agent','')) if value.get('op')=='call' else value.get('name',value.get('op',''))


def family_schema(schema,family):
    branches=[]
    for original in schema.get('oneOf',[]):
        branch=copy.deepcopy(original);p=branch.get('properties',{})
        op=p.get('op',{}).get('enum',[]);names=set(p.get('name',{}).get('enum',[]))
        selected=(names & DIRECT if family=='direct' else names & (OBSERVE|{'run_skill'}|CONTROLLERS) if family=='tool_route' else names & OBSERVE if family=='observe'
            else names & {'run_skill'} if family=='experiment' else names & REFLECT if family=='reflect'
            else names & CONTROLLERS if family=='controller' else names if family=='alternative' else set())
        if selected:
            p['name']['enum']=sorted(selected);branches.append(branch)
        elif 'call' in op and family in {'delegate','alternative'}:branches.append(branch)
        elif 'return' in op and family=='alternative':branches.append(branch)
    return {**copy.deepcopy(schema),'oneOf':branches} if branches else None


INSTRUCTIONS={
 'direct':'Choose one useful immediate game input using only the CURRENT screenshot and documented controls. Do not query a tool or delegate. This is the no-inspection baseline.',
 'observe':'Resolve one specific uncertainty with an advertised observation tool. The current screenshot is already supplied: do not request another snapshot of the same evidence. If motion matters, select a visible region and suitable prediction horizon yourself; if a past observation matters, choose relevant available archived frame IDs. Use only documented tool capabilities.',
 'tool_route':'Choose a materially useful observation or bounded run_skill experiment grounded in the current scene and controls. For motion, consider an advertised prediction/tracking tool on your own selected region; for forgotten evidence, consider a specific available past observation. Do not query merely to use a tool or repeat the current screenshot. After the real result, the same model must explicitly choose an executable input. A note alone is not an experiment.',
 'experiment':'Propose your own short run_skill probe/plan with actual primitive actions, a prediction, and a measurable public goal when possible. Use current visible geometry and documented keys. Do not invent IDs or claim the experiment has succeeded. image_change alone cannot verify a task.',
 'reflect':'Use only an existing result to check a saved scene, record a concise factual note, or retrieve a relevant observed option. Never invent snapshot/experiment IDs or unobserved success.',
 'delegate':'Delegate a concrete unresolved task to an available sub-agent; it must lead to an executable action or an observed finding returned to the caller.',
 'controller':'Choose a relevant advertised controller grounded in the current scene; a controller is not a substitute for starting a game.',
 'alternative':'Choose a materially different, useful next operation. Change the strategy or information used, rather than only spelling, a note, or an arbitrary coordinate.',
}


def guided_request(request,schema,instruction,*,max_tokens=384):
    value=copy.deepcopy(request);value['response_schema']=schema
    # Keep the original observation and role contract. Guidance is collection-
    # only and is removed from the canonical SFT input, not used at evaluation.
    value['messages'].insert(0,{'role':'system','content':
        'TRAINING CANDIDATE REQUEST: '+instruction+' Return only the next valid operation JSON. '
        'Use only supplied public evidence. This instruction supplies no tool result or game reward.'})
    value['max_tokens']=max_tokens
    return value


def behavior_key(value):
    """A note-only change cannot manufacture another physical strategy."""
    from branch_credit import action_key
    value=copy.deepcopy(value);value.pop('memory',None)
    return action_key(value)


def repair_proposal_error(value):
    """Reject empty/degenerate proposals; never replace them with a rule action."""
    if value.get('name')=='scene_snapshot':
        return 'current screenshot already supplied; snapshot alone adds no evidence'
    if value.get('name')=='predict_point':
        box=value.get('args',{}).get('box',[])
        if len(box)!=4 or box[2]<=box[0] or box[3]<=box[1]:return 'empty prediction region'
    if value.get('op')=='call':
        task=value.get('task','')
        if not task.strip() or task.count('{')!=task.count('}') or task.count('[')!=task.count(']'):
            return 'unfinished or malformed delegation task'
    return None


def generate_candidates(policy,request,original,*,count,seed,cfg):
    from branch_credit import Candidate
    from branch_rollout import choice
    from structured_actions import validate_target,order_required
    from eval_inference import EvaluationPolicyView
    if not 4<=count<=6:raise ValueError('4..6 model candidate limit')
    validate_target(original,request['response_schema'])
    view=EvaluationPolicyView(policy,seed)
    candidates=[Candidate(copy.deepcopy(original),'factual')];seen={behavior_key(original)}
    report={'version':VERSION,'attempts':[],'source':'same frozen model; schema-stratified interventions',
            'policy_distributed_draws':False,'ppo_eligible':False}
    families=(['direct','tool_route','direct','alternative','delegate'] if cfg.get('candidate_plan')=='repair-diverse' else
              ['direct','tool_route','delegate','alternative'] if cfg.get('candidate_plan')=='compact-diverse'
              else ['direct','observe','experiment','reflect','delegate','controller','alternative'])
    for family in families+['alternative']*cfg.get('candidate_retry_budget',2):
        if len(candidates)>=count:break
        if time.time()>cfg.get('collection_deadline_unix',float('inf')):
            raise InterruptedError('candidate generation wall-time cap')
        schema=useful_schema(request,family)
        if schema is None:continue
        existing=[{'name':tool_name(c.value),'value':c.value} for c in candidates]
        prompt=INSTRUCTIONS[family]+' Already proposed (avoid duplicates): '+json.dumps(existing,separators=(',',':'))[:2400]
        auxiliary=guided_request(request,schema,prompt,max_tokens=cfg.get('candidate_max_tokens',384))
        response=view.complete(auxiliary)
        entry={'family':family,'sampling_seed':view.calls[-1].get('sampling_seed'),
               'finish_reason':response['choices'][0].get('finish_reason')}
        report['attempts'].append(entry)
        try:
            target=order_required(choice(response),request['response_schema'])
            validate_target(target,schema);validate_target(target,request['response_schema'])
            if information_free(request,target):entry['rejected']='known information-free query';continue
            if cfg.get('candidate_plan')=='repair-diverse':
                error=repair_proposal_error(target)
                if error:entry['rejected']=error;continue
            key=behavior_key(target)
            if key in seen:entry['rejected']='duplicate behavior';continue
            entry['accepted']=True;entry['value']=target;seen.add(key)
            # Family-conditioned proposals are forced SFT interventions, not
            # samples of pi(a|s) for a Monte Carlo value baseline.
            candidates.append(Candidate(target,'forced',evidence={'proposal_source':VERSION,
                'family':family,'sampling_seed':entry['sampling_seed'],'policy_version':policy.version,
                'public_observation_only':True,'ppo_eligible':False}))
        except (ValueError,TypeError,KeyError) as error:entry['rejected']=str(error)[:300]
        finally:
            view.samples.clear();view.calls.clear()
    report['candidate_count']=len(candidates)
    report['selected_names']=[tool_name(c.value) for c in candidates]
    if len(candidates)<4:raise ValueError('insufficient distinct model-authored candidates')
    if family_schema(request['response_schema'],'direct') and not any(c.value.get('name') in DIRECT for c in candidates):
        raise ValueError('model candidates lack a no-inspection direct input')
    return candidates,report
