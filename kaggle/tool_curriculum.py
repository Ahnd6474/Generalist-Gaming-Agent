"""Public-result scaffolding and conservative evidence for tool-chain SFT.

The model supplies every operation. No game ID, reward, hidden state or scripted
input enters its prompt. This collector-only scaffold is never evaluation code.
"""
import copy

VERSION='public-tool-chain-v1'
OBSERVATION={'scene_snapshot','find_ui','track_objects','vision','crop','predict_point'}
MEMORY={'notes','remember_skill'}
DIRECT={'click','press_key','move','drag','hold_keys','hold_pointer','key_down','key_up',
        'object_action','sequence','input_program'}


class ToolCurriculum:
    def __init__(self,initial_phase='idle'):
        if initial_phase not in {'idle','observe','delegate'}:raise ValueError('unknown curriculum initial phase')
        self.phase=initial_phase;self.experiment_id=None;self.result=None;self.verify_result=None
        self.seen_experiments=set()

    def prepare(self,request):
        from agent_runtime import payloads
        from model_candidates import family_schema,guided_request
        state,_,_=payloads(request['messages'])
        # Only public tool results, never native score/readings, choose guidance.
        results=state.get('returned_results',[])
        experiments=state.get('interaction_state',{}).get('recent_experiments',[])
        for item in results:
            if item.get('tool')=='run_skill' and isinstance(item.get('result'),dict):experiments=[*experiments,item['result']]
        completed=[r for r in experiments if r.get('status') in {'completed','predicate_observed','failed','uncertain'}
                   and r.get('experiment_id') not in self.seen_experiments]
        if completed:
            self.result=completed[-1];self.experiment_id=self.result.get('experiment_id');self.phase='verify'
            self.seen_experiments.update(r.get('experiment_id') for r in completed)
        for item in results:
            if item.get('tool')=='verify_transition' and isinstance(item.get('result'),dict):
                result=item['result']
                if self.phase=='await_verify' and result.get('snapshot_id')==self.experiment_id:
                    self.verify_result=result;self.phase='remember'
        family=None;instruction=None
        if self.phase=='delegate':
            family='delegate';instruction='Ask the skill sub-agent to observe the current scene, test one useful bounded input, verify the real result, record an honest finding, then act or return the observed result. Supply no invented tool result or game reward.'
        elif self.phase=='observe':
            family='observe';instruction='Make one purposeful observation of the current scene before testing a short input. A scene_snapshot can support a later verification. Use the current public screen; do not repeat stale evidence.'
        elif self.phase=='probe':
            family='experiment';instruction='Use the current observation to test ONE uncertain input with run_skill. Supply the primitive, your prediction and a measurable goal. Use current coordinates/IDs; no assumed success.'
        elif self.phase=='verify':
            family='reflect';instruction=('Inspect the actual completed experiment '+str(self.experiment_id)+
                '. Use verify_transition with that exact snapshot ID and a public measurable predicate if available. '
                'Acknowledge uncertainty or no effect honestly; never equate completed, image change, or a predicate with game success.')
        elif self.phase=='remember':
            family='reflect';instruction=('Record ONE concise factual notes(key,value) entry about the returned experiment/verification. '
                'State what was observed, including failure or uncertainty. Do not claim reward, causality or a learned rule. '
                'remember_skill may store a valid completed option, but notes is appropriate for an inconclusive test.')
        elif self.phase=='act':
            family='direct';instruction='Use the observed experiment result and the recorded note to choose the next useful actual input. Do not inspect or repeat the note; act using the CURRENT screen and documented controls.'
        if family:
            schema=family_schema(request['response_schema'],family)
            if schema:
                if self.phase=='delegate':
                    for branch in schema['oneOf']:
                        agents=branch.get('properties',{}).get('agent',{}).get('enum',[])
                        if 'skill' in agents:branch['properties']['agent']['enum']=['skill']
                # Restrict each stage to its meaningful next operation, while
                # keeping all original argument schemas/episode IDs intact.
                names=({'verify_transition'} if self.phase=='verify' else MEMORY if self.phase=='remember' else None)
                if names:
                    schema['oneOf']=[b for b in schema['oneOf'] if set(b.get('properties',{}).get('name',{}).get('enum',[]))&names]
                if self.phase=='remember':
                    for branch in schema['oneOf']:
                        if branch['properties']['name']['enum']==['notes']:
                            args=branch['properties']['args']
                            args['required']=list(dict.fromkeys([*args.get('required',[]),'value']))
                if schema['oneOf']:return guided_request(request,schema,instruction,max_tokens=384)
        return copy.deepcopy(request)

    def observe_choice(self,target):
        name=target.get('name')
        if self.phase=='delegate' and target.get('op')=='call':self.phase='observe'
        elif name in OBSERVATION and self.phase in {'idle','observe'}:self.phase='probe'
        elif name=='run_skill':self.phase='await_experiment'
        elif name=='verify_transition':self.phase='await_verify'
        elif name in MEMORY and self.phase=='remember':self.phase='act'
        elif name in DIRECT and self.phase=='act':self.phase='idle'


def chain_evidence(actions):
    """Require a real observation, acknowledged experiment, check, note, input.

    Sequence completion is NOT a native reward or proof every call contributed.
    Pixel-only checks and failed tests may be honestly recorded; status is kept.
    """
    stage=0;experiment=None;verification=None;memory=None;chains=[];pending=None
    for ordinal,item in enumerate(actions):
        decisions={d['sample_id']:d['value'] for d in item.get('model_decisions',[])}
        for event in item.get('trace',{}).get('events',[]):
            call=event.get('tool_call',{});name=call.get('name');result=event.get('tool_result',{})
            if not name:
                model=decisions.get(event.get('sample_id'),{})
                if model.get('op')=='tool':call={'name':model.get('name'),'args':model.get('args',{})};name=call['name']
            service=event.get('result')
            if isinstance(service,dict) and service.get('tool')=='run_skill':
                name='run_skill';result=service.get('result',{})
            if not isinstance(result,dict):continue
            if result.get('status')=='tool_error':continue
            if name in OBSERVATION and stage==0:
                if name=='find_ui' and result.get('status')!='unique':continue
                stage=1
            if name=='run_skill' and stage>=1 and result.get('status') in {'completed','predicate_observed'}:
                dispatches=result.get('dispatches',[])
                if not dispatches or not all(d.get('acknowledged') is True for d in dispatches):continue
                experiment=result;stage=2
            if name=='verify_transition' and stage==2:
                if result.get('snapshot_id')!=experiment.get('experiment_id'):continue
                if result.get('status') not in {'succeeded','not_observed','uncertain'}:continue
                verification=result;stage=3
            if name in MEMORY and stage==3:
                args=call.get('args',{})
                if name=='notes' and not args.get('value'):continue
                if name=='remember_skill' and (args.get('experiment_id')!=experiment.get('experiment_id') or result.get('status')!='stored'):continue
                memory={'tool':name,'args':args};stage=4
            # The runtime can defer a model click to the next fresh public
            # observation. Keep that explicit decision until its input ack;
            # unrelated automatic controller inputs cannot finish this chain.
            if stage==4 and name in DIRECT and result.get('status')!='tool_error':
                pending={'name':name,'sample_id':event.get('sample_id'),'ordinal':ordinal}
        if stage==4 and pending:
            action=item.get('action',{});ack=item.get('last_action',{})
            expected={'object_action':'click','hold_pointer':'sequence','hold_keys':'sequence','input_program':'sequence'}.get(pending['name'],pending['name'])
            source=item.get('trace',{}).get('action_origin',{}).get('source')
            timely=ordinal==pending['ordinal'] or (ordinal==pending['ordinal']+1 and source=='late_grounded_skill')
            if timely and action.get('tool')==expected and ack.get('tool')==expected and ack.get('ok') is True:
                chains.append({'experiment_id':experiment['experiment_id'],
                    'experiment_status':experiment['status'],'verification_status':verification['status'],
                    'verification_predicate':verification.get('predicate'),
                    'memory':memory,'following_input':action,'following_input_ack':ack,
                    'following_input_model_sample_id':pending['sample_id'],
                    'native_score_success_claimed':False,'individual_call_causality_verified':False})
                stage=0;pending=None
            elif ordinal>pending['ordinal'] or ack.get('ok') is False:stage=0;pending=None
    return chains


def chain_gate(rows,min_chains=0,min_games=0):
    chains={};games=set()
    for row in rows:
        evidence=row.get('evidence',{})
        for chain in evidence.get('tool_chains',[]):
            key=(row['game'],row['seed'],evidence.get('parent_call'),evidence.get('suffix_seed'),chain['experiment_id'])
            chains[key]=chain;games.add(row['game'])
    return {'passed':len(chains)>=min_chains and len(games)>=min_games,
            'trajectories':len(chains),'games':sorted(games),
            'predicate_succeeded':sum(c.get('verification_status')=='succeeded' for c in chains.values())}
