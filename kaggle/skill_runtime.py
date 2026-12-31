"""Opt-in independent-agent harness for public action-effect experiments.

No game identifiers, DOM, rewards or automatic game-solving controllers are
used by this extension. A backend belongs to one agent/environment instance.
"""
from __future__ import annotations

import copy
import hashlib
import json

VERSION = 'game-interaction-harness-v6-model-owned-actions'
READ_TOOLS = {'find_ui', 'track_objects', 'scene_snapshot', 'verify_transition', 'skill_library','inspect_experiment'}
DOMAIN_CONTROLLERS = {'track_paddle', 'navigate_maze'}


def tool_cards(info, *, ocr=False, options=None, snapshots=None, experiments=None, tracks=None, object_kinds=None, results=None, pointer_known=True):
    from agent_runtime import obj, integer
    from gga.protocol import tools, NAMED_KEYS, normalize_key
    from submission.public_tools import documented_key
    import string
    native = {t.name: t.parameters for t in tools(info['width'], info['height'])}
    text = {'type': 'string', 'minLength': 1, 'maxLength': 64}
    option_name = {'type': 'string', 'minLength': 1, 'maxLength': 32}
    documented = sorted({normalize_key(k) for k in list(NAMED_KEYS)+list(string.ascii_letters+string.digits)
        if documented_key(normalize_key(k),info.get('controls',''))})
    primitive = []
    for name in ('click', 'move', 'press_key', 'sequence'):
        params = copy.deepcopy(native[name])
        if name in {'click', 'move'}:
            primitive.append(obj({'tool':{'enum':[name]},'params':params},('tool','params')))
            if tracks is not None and not tracks:continue
            # A bound pointer must name its slot, and cannot smuggle stale x/y.
            bound=copy.deepcopy(params)
            for key in ('x','y'):bound['properties'].pop(key)
            bound['required']=[]
            primitive.append(obj({'tool':{'enum':[name]},'params':bound,'target_slot':text},
                ('tool','params','target_slot')))
            continue
        if name=='press_key':
            if not documented:continue
            params['properties']['key']={'enum':documented}
            params['properties']['hold_ms']['maximum']=1000
        if name=='sequence':
            # A primitive is one bounded held state; plans compose up to4 of
            # them. Explicit milliseconds avoid incomplete native step syntax.
            steps=params['properties']['steps'];steps['maxItems']=1
            step=steps['items'];step['properties'].pop('duration_frames')
            step['properties']['duration_ms']=integer(0,1000)
            step['required']=['duration_ms']
            if documented:step['properties']['keys']['items']={'enum':documented}
            else:step['properties'].pop('keys')
            # Coordinate pairs are required together by the native validator.
            plain=copy.deepcopy(step)
            for key in ('x','y'):plain['properties'].pop(key)
            pointed=copy.deepcopy(step);pointed['required']+=['x','y']
            variants=[pointed]
            if pointer_known:variants.insert(0,plain)
            elif documented:
                plain['properties'].pop('buttons',None)
                plain['properties']['keys']['minItems']=1;plain['required']+=['keys']
                variants.insert(0,plain)
            steps['items']={'oneOf':variants}
        primitive.append(obj({'tool': {'enum': [name]}, 'params': params}, ('tool', 'params')))
    predicates = ['image_change', 'object_displaced', 'object_state_changed', 'object_count_increased']
    if tracks is not None and not tracks:
        predicates.remove('object_displaced');predicates.remove('object_state_changed')
    if ocr:
        predicates += ['text_appeared', 'text_disappeared']
    def predicate_schema(*,slots=False,snapshot=False):
        branches=[]
        for kind in predicates:
            variants=['query','target_slot'] if kind in {'object_displaced','object_state_changed'} and slots else ['query']
            for target in variants:
                fields={'kind':{'enum':[kind]}};required=['kind']
                if kind!='image_change':
                    fields[target]=text
                    if target=='query' and kind in {'object_displaced','object_state_changed'} and tracks:
                        fields[target]={'enum':list(tracks)}
                    if kind=='object_count_increased' and object_kinds:fields[target]={'enum':list(object_kinds)}
                    required.append(target)
                if kind=='object_displaced':
                    fields.update(axis={'enum':['x','y','distance']},
                        minimum={'type':'number','minimum':-2000,'maximum':2000})
                if snapshot:
                    fields={'snapshot_id':{'enum':list(snapshots)} if snapshots else text,**fields}
                    required=['snapshot_id',*required]
                branches.append(obj(fields,required))
        return {'oneOf':branches}
    goal=predicate_schema(slots=True)
    definitions = {
        'track_objects': ('Approximate public-pixel tracks/velocity. IDs can be lost; choose by evidence, never list order.',
            obj({'horizon_s': {'type': 'number', 'minimum': 0, 'maximum': .5}})),
        'scene_snapshot': ('Save the current public scene before an input. Text checks require include_texts=true.',
            obj({'name': text, 'include_texts': {'type': 'boolean'}}, ('name',))),
        'verify_transition': ('Compare a saved scene with a newer observation. A predicate is narrower than game success.',
            predicate_schema(snapshot=True)),
        'run_skill': ('Test an actor-defined primitive (probe), short plan, or stored option (replay). Bounded execution returns observed effects; no prewritten game strategy.',
            obj({'mode': {'enum': ['probe', 'plan', 'replay']}, 'name': option_name,
                'prediction': {'type': 'string', 'maxLength': 180},
                'actions': {'type': 'array', 'items': {'oneOf': primitive}, 'minItems': 1, 'maxItems': 4},
                'goal': goal,
                'bindings': {'type': 'array', 'items': obj({'slot': text, 'track_id': text}, ('slot', 'track_id')), 'maxItems': 4},
                'duration_ms': {'enum':[300,500,1000,1500,2500,5000]}}, ('mode',))),
        'remember_skill': ('Store an observed experiment as an episode-scoped option. Storage does not train weights or establish general success.',
            obj({'name': option_name, 'experiment_id': {'enum':list(experiments)} if experiments else text}, ('name', 'experiment_id'))),
        'skill_library': ('List current-episode observed option candidates and their evidence status.', obj()),
        'cancel_skill': ('Cancel an experiment and release all held inputs.', obj()),
        'inspect_experiment': ('Read a page of the complete original public result referenced by context. Never a new screenshot or score.',
            obj({'experiment_id':{'enum':list(results)} if results else text,
                'section':{'enum':['overview','effect','dispatches','predicate']},
                'offset':integer(0,1024),'limit':integer(1,4)},('experiment_id','section'))),
    }
    if ocr:
        definitions['find_ui'] = ('Locate a requested visible label using offline OCR, optionally refining its box with rectangle geometry. A unique high-confidence exact label can be returned without a border. Duplicate or weak labels remain ambiguous. Text alone is not proof of interactivity: click only a contextually appropriate control and verify the transition.',
            obj({'query': text}, ('query',)))
    cards={name: {'description': desc, 'parameters': params} for name, (desc, params) in definitions.items()}
    # The mode determines REQUIRED fields in the decoder, not only runtime
    # validation. policy712 otherwise repeatedly emitted {mode:probe} alone.
    properties=cards['run_skill']['parameters']['properties']
    if tracks is not None:
        if not tracks:properties.pop('bindings')
        else:properties['bindings']['items']['properties']['track_id']={'enum':list(tracks)}
    branches=[]
    for mode in ('probe','plan','replay'):
        if mode=='replay' and options is not None and not options:continue
        fields=copy.deepcopy(properties);fields['mode']={'enum':[mode]}
        if mode=='replay':
            fields.pop('actions');fields.pop('goal')
            if options is not None:fields['name']={'enum':list(options)}
            required=('mode','name')
        else:
            fields.pop('name')
            fields['actions']['maxItems']=1 if mode=='probe' else 4
            required=('mode','actions')
        branches.append(obj(fields,required))
    cards['run_skill']['parameters']={'oneOf':branches}
    if snapshots is not None and not snapshots:cards.pop('verify_transition')
    if experiments is not None and not experiments:cards.pop('remember_skill')
    if results is not None and not results:cards.pop('inspect_experiment')
    return cards


GUIDANCE = '''
UNKNOWN-GAME INTERACTION: Use the game's visible brief and controls to form a short hypothesis about what an input does. If the useful input is clear, act directly. Otherwise test one short, purposeful input with run_skill(mode=probe), inspect its returned dispatch and visible effects, then revise the hypothesis. More inspection without an input cannot test action effects.
run_skill is an actor-defined option executor, not a game-specific solver. Supply the actual primitive actions; probe permits one, plan permits at most four. A stored replay is only an episode-scoped candidate. Bind pointer target_slot to a CURRENT track_id on every replay; never reuse old absolute coordinates. Do not infer player/enemy semantics from a moving region alone.
For probe/plan, actions is REQUIRED: each element contains tool and params, for example a press_key with its documented key and a short hold_ms. A mode without an action list does not run anything. Replay requires the exact name of an observed stored option.
State a concrete public goal only when measurable: object_displaced, a named text transition, or visible object count. image_change records an experiment but cannot prove success. Even a satisfied visual predicate does not establish causality or score. Two different frames and acknowledged input are required before an experiment reports predicate_observed. Treat predictions and stored notes as hypotheses until supported by observations.
Use existing evidence before querying again. Reserve the last internal call for an input or run_skill. Wait only for an active program/experiment or visible animation. Report a failed or inconclusive experiment honestly and change the next test.
Large experiment effects may be paged out of the prompt, with an explicit inspect_experiment reference. The full original result remains in this episode's public result store; request the named section/page only if needed. A completed experiment is not task success.
Use click(x,y) for a discrete visible object choice. Button-only sequences require an already known pointer; otherwise supply explicit x/y. Holding a button is not repeated clicking.
'''


def extend_request(request, cards, *, public_state, preserve_controllers=False):
    if preserve_controllers:raise ValueError('automatic game controllers were removed from the model contract')
    from agent_runtime import payloads, short_manual
    from structured_actions import operation_schema
    result = copy.deepcopy(request)
    state, _, _ = payloads(result['messages'])
    role = result['metadata']['agent_role']
    executable = cards if role in {'main', 'skill'} else {}
    if state.get('remaining_internal_calls', 4) <= 1:
        executable = {k: v for k, v in executable.items() if k not in READ_TOOLS | {'remember_skill'}}
    branches = operation_schema(executable, [], 'main')['oneOf'] if executable else []
    result['response_schema']['oneOf'].extend(branches)
    contract = state['response_contract']
    contract['version'] = VERSION
    contract['allowed_tools'] = sorted(set(contract['allowed_tools']) | set(executable))
    content = result['messages'][1]['content']
    # The first text block is format_request's canonical state. Preserve all
    # other public images, labels and the final response instruction verbatim.
    first = next(part for part in content if part.get('type') == 'text')
    value = json.loads(first['text'])
    value['response_contract'] = contract
    value['tool_capabilities'] = contract['allowed_tools'] if executable else value.get('tool_capabilities', [])
    value['interaction_state'] = public_state
    tool_state=value.get('public_tool_state',{})
    if not preserve_controllers:
        tool_state.update(paddle_tracking_available=False,maze_navigation_available=False,tracking_lease_active=False)
    value['public_tool_state']=tool_state
    first['text'] = json.dumps(value, ensure_ascii=False, separators=(',', ':'))
    prompt = result['messages'][0]['content']
    if not preserve_controllers:
        prompt = prompt.replace('track_paddle requires an active ball and does not serve. navigate_maze uses visible pixels and may refuse uncertainty.', '')
    result['messages'][0]['content'] = prompt + GUIDANCE + '\nINTERACTION TOOL CARDS:\n' + json.dumps(short_manual(executable), separators=(',', ':'))
    result['metadata'].update(interaction_harness=VERSION, autonomous_game_controllers=preserve_controllers)
    return result


def install_classes(*, ocr=None, compact_feedback=True, preserve_controllers=False, _policy_core=False):
    if preserve_controllers:
        raise ValueError('automatic game controllers were removed; use model-owned actions')
    if not _policy_core:
        from policy_owned_harness import install_classes as policy_classes
        return policy_classes(ocr=ocr,compact_feedback=compact_feedback)
    from agent_runtime import install_classes as base_classes
    from agent_runtime import host_cards, check_args
    from structured_actions import validate_target
    from scene_tools import SceneTools
    from goal_skills import GoalSkills
    Base, Toolbox = base_classes(_policy_core=True)

    class InteractionToolbox(Toolbox):
        def __init__(self):
            super().__init__()
            self.scene = SceneTools(ocr=ocr)
            self.skills = GoalSkills(self.scene)
            self.read_evidence={}
            self.control_epoch=0
            self.ack_seen=None

        def all_cards(self,obs):
            from decision_guard import pointer_ready
            observed=[k for k,v in self.skills.runs.items()
                if v['result']['status'] in {'completed','predicate_observed'}]
            return tool_cards(obs.info,ocr=ocr is not None,options=self.skills.library,
                snapshots=self.scene.snapshots,experiments=observed,
                tracks=[k for k,t in self.scene.tracks.items() if t['visible']],
                  object_kinds=sorted({t['kind'] for t in self.scene.tracks.values() if t['visible']}),results=list(self.skills.runs),
                  pointer_known=pointer_ready(obs,self.objects))

        def cards(self,obs):
            cards=self.all_cards(obs)
            used={json.loads(key)[0] for key in self.read_cache}
            return {k:v for k,v in cards.items() if k not in READ_TOOLS or (
                self.read_calls<2 and k not in used)}

        def redundant_reads(self,obs,supplied):
            stamp=(hashlib.sha256(obs.image).hexdigest(),self.control_epoch)
            return {name for name in supplied if name in READ_TOOLS and self.read_evidence.get(name)==stamp}

        def schemas(self, obs):
            values = super().schemas(obs)
            if self.read_calls>=2:
                for name in ('vision','crop','help','effect'):values.pop(name,None)
            if not preserve_controllers:
                for name in DOMAIN_CONTROLLERS:values.pop(name, None)
            values.update({k: {'returns': v['description']} for k, v in self.cards(obs).items()})
            return values

        def ensure_scene(self, obs):
            from submission.public_tools import PublicToolbox
            # GroundedToolbox.detect can use a cached CURRENT paddle scene.
            # Historical frames must be detected from their own pixels.
            self.scene.observe(obs, self.objects, detector=lambda frame:PublicToolbox.detect(self,frame))

        def observe(self, obs):
            super().observe(obs)
            ack=(obs.frame,obs.elapsed_s)
            if self.ack_seen!=ack:
                self.ack_seen=ack
                if obs.last_action.get('ok') and obs.last_action.get('tool') not in {None,'skip','wait','sequence'}:
                    self.control_epoch+=1
            # Lazy: no OCR or additional history tracking until first requested.
            if self.scene.obs is not None:
                self.ensure_scene(obs)

        def call(self, name, args, obs):
            # Advertising is read-budgeted; keep the underlying validator and
            # cache available for an already-issued request's dispatch.
            cards = self.all_cards(obs)
            if name == 'help' and (args.get('name') in cards or not args.get('name')):
                check_args(args, host_cards(obs.info, set())['help']['parameters'])
                self.read_calls += 1
                wanted = args.get('name')
                return ({'status': 'ok', 'name': wanted, **cards[wanted]} if wanted else
                    {'status': 'ok', 'tools': sorted(self.schemas(obs))}), None
            if name not in cards:
                return super().call(name, args, obs)
            validate_target(args, cards[name]['parameters'])
            if name!='inspect_experiment':self.ensure_scene(obs)
            cache_key = json.dumps([name, args], sort_keys=True)
            if name in READ_TOOLS:
                self.read_calls += 1
                if cache_key in self.read_cache:
                    return {**copy.deepcopy(self.read_cache[cache_key]), 'cache_hit': True}, None
            if name == 'inspect_experiment':
                result=self.skills.inspect(args['experiment_id'],args['section'],args.get('offset',0),args.get('limit',4))
            elif name == 'find_ui':
                result = self.scene.find_ui(args['query'])
            elif name == 'track_objects':
                result = self.scene.track_objects(args.get('horizon_s', .2))
            elif name == 'scene_snapshot':
                result = self.scene.snapshot(args['name'], args.get('include_texts', False))
            elif name == 'verify_transition':
                result = self.scene.verify(args['snapshot_id'], args['kind'], args.get('query'),
                    axis=args.get('axis', 'distance'), minimum=args.get('minimum', 3))
                result['effect'] = self.scene.effect(args['snapshot_id'])
            elif name == 'run_skill':
                converted = copy.deepcopy(args)
                pairs = args.get('bindings', [])
                if len({p['slot'] for p in pairs}) != len(pairs):
                    raise ValueError('duplicate target binding slot')
                converted['bindings'] = {p['slot']: p['track_id'] for p in pairs}
                result,action=self.skills.start(converted, obs)
                # An explicit experiment interrupts any old controller lease.
                self.tracker=None;self.pending_track=None;self.pending_maze=None
                self.pending_object=None;self.wait=None;self.maze_until=-1
                return result,action
            elif name == 'cancel_skill':
                action, result = self.skills.cancel(obs)
                return result['result'], action
            elif name == 'remember_skill':
                result = self.skills.remember(args['name'], args['experiment_id'])
                self.read_cache = {k: v for k, v in self.read_cache.items() if json.loads(k)[0] != 'skill_library'}
            else:
                result = {'scope': 'current episode only', 'options': [
                    {'name': k, 'experiment_id': v['result']['experiment_id'], 'status': v['result']['status'],
                        'goal': v['goal']} for k, v in self.skills.library.items()]}
            if name in READ_TOOLS:
                self.read_cache[cache_key] = copy.deepcopy(result)
                self.read_evidence[name]=(hashlib.sha256(obs.image).hexdigest(),self.control_epoch)
            return result, None

        def service(self, obs):
            if self.skills.active:
                try:
                    return self.skills.tick(obs)
                except (ValueError, TypeError, RuntimeError, OSError, TimeoutError) as error:
                    return self.skills.finish(obs, 'failed', 'experiment service error: '+str(error)[:180])
            return super().service(obs)

    class InteractionHarness(Base):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.toolbox = InteractionToolbox()
            self.idle_image=None;self.idle_view=None;self.idle_streak=0

        def _reset(self):
            super()._reset()
            self.toolbox=InteractionToolbox()
            self.idle_image=None;self.idle_view=None;self.idle_streak=0

        def _tool_return(self,frame,name,result):
            from context_budget import LATEST_RESULTS
            if name in LATEST_RESULTS:
                frame.inbox[:]=[r for r in frame.inbox if not (
                    r.get('agent')=='host_tool' and r.get('tool')==name)]
            return super()._tool_return(frame,name,result)

        def bind_option_origin(self,action):
            if self.toolbox.skills.active and self.toolbox.skills.active.get('origin_sample_id') is None:
                origin=next((e.get('sample_id') for e in reversed(self.last_trace.get('events',[]))
                    if e.get('tool_call',{}).get('name')=='run_skill'),None)
                if origin is not None:
                    self.toolbox.skills.active['origin_sample_id']=origin
                    action.meta['origin_sample_id']=origin
            return action

        def step(self, obs, tools):
            if preserve_controllers:
                action=self.bind_option_origin(super().step(obs,tools))
                image_key=hashlib.sha256(obs.image).hexdigest()
                idle=action.tool=='skip' and action.meta.get('source')=='delegating_agent'
                from decision_guard import scene_view,same_scene
                view=scene_view(obs.image)
                unchanged=image_key==self.idle_image or same_scene(self.idle_view,view)
                self.idle_streak=self.idle_streak+1 if idle and unchanged else 1 if idle else 0
                if not idle or not unchanged:self.idle_view=view
                self.idle_image=image_key
                return action
            # Use the shared call/return engine, without VisualMotor's implicit
            # game-specific play leases. Only explicit tools execute options.
            reset = obs.elapsed_s < self.last_elapsed or (
                obs.elapsed_s == self.last_elapsed and not obs.last_action)
            reset |= any(x.get('code') in {'reload', 'relaunch'} for x in obs.last_action.get('dropped', []))
            if reset:
                self.toolbox = InteractionToolbox()
                self.pending_pointer = None
                self.skip_streak = 0
                self._reset()
            self.toolbox.observe(obs)
            service, result = self.toolbox.service(obs)
            if service is not None:
                action = self._host_action(service, obs, result)
            else:
                if result and self.stack:
                    self._tool_return(self.stack[-1], result['tool'], result['result'])
                action = self._model_step(obs, tools)
                self.toolbox.record_action(action, obs)
            from action_audit import classify_step
            from dataclasses import asdict
            origin = classify_step({'action': asdict(action), 'trace': self.last_trace,
                'calls': [], 'execution': {'ok': True}})
            if action.tool == 'skip' and action.meta.get('source') == 'delegating_agent':
                origin.update(category='model_skip', reason='explicit direct model skip')
            if action.meta.get('source') == 'host_tool_experiment_wait':
                origin.update(category='experiment_wait', reason='bounded observation after an explicit primitive')
            action.meta['action_origin'] = origin
            self.last_trace['action_origin'] = origin
            self.skip_streak = self.skip_streak + 1 if action.tool == 'skip' else 0
            return self.bind_option_origin(action)

        def build_agent_request(self, obs, tools, frame, elapsed):
            if not isinstance(self.toolbox, InteractionToolbox):
                self.toolbox = InteractionToolbox()
            self.toolbox.observe(obs)
            request = super().build_agent_request(obs, tools, frame, elapsed)
            from agent_runtime import payloads
            supplied={r.get('tool') for r in payloads(request['messages'])[0].get('returned_results',[])}
            blocked=self.toolbox.redundant_reads(obs,supplied)
            cards={k:v for k,v in self.toolbox.cards(obs).items() if k not in blocked}
            state = {'option_count': len(self.toolbox.skills.library),
                'recent_experiments': [v['result'] for v in list(self.toolbox.skills.runs.values())[-2:]],
                'experiment_result_store':{'tool':'inspect_experiment','available_ids':list(self.toolbox.skills.runs),
                    'scope':'complete original public results; current episode only; read budget applies'},
                'offline_ocr_available': ocr is not None,
                'autonomous_game_controllers': preserve_controllers}
            if blocked:state['reuse_supplied_tools']=sorted(blocked)
            request = extend_request(request, cards, public_state=state,
                preserve_controllers=preserve_controllers)
            if compact_feedback:
                from context_feedback import adapt
                request = adapt(request, 'compact')
            from decision_guard import guard
            request=guard(request,obs,idle_streak=self.idle_streak,visible_objects=self.toolbox.objects)
            return request

    return InteractionHarness, InteractionToolbox
