"""General observation/tools with action choice owned by the model.

No card solver, game controller lease, automatic target choice, coordinate snap
or duration extension. Explicit model-defined programs may continue exactly
their requested actions; perception and model-written notes remain available.
"""
import copy
import hashlib
import json
from types import SimpleNamespace

VERSION='model-owned-actions-v1'
REMOVED={'track_paddle','navigate_maze'}
FORBIDDEN_SOURCES={'public_pixel_skill','late_grounded_skill','host_tool_paddle_track','host_tool_maze_nav'}
LEGACY_MUTATIONS={'visual_skill','public_reassociation','ui_grounding','target_motion_head',
    'public_hold_fire_extension_ms','tap_release_normalization','late_grounding'}


def audit_actions(rows):
    counts={'physical_actions':0,'unchanged_model_actions':0,'explicit_tool_actions':0,'automatic_game_actions':0}
    for row in rows:
        action=row.get('action',{});meta=action.get('meta',{})
        if action.get('tool')=='skip' or not row.get('execution',{}).get('ok'):continue
        if meta.get('action_policy')!=VERSION or LEGACY_MUTATIONS&set(meta) or meta.get('source') in FORBIDDEN_SOURCES:
            raise ValueError('action ownership audit found an unapproved action or legacy mutation')
        counts['physical_actions']+=1
        if meta.get('source')=='delegating_agent':
            if not meta.get('model_action_audit',{}).get('unchanged'):raise ValueError('raw model action proof missing')
            counts['unchanged_model_actions']+=1
        else:
            sampled=any(c.get('sample_id') is not None for c in row.get('calls',[]))
            if not sampled and meta.get('origin_sample_id') is None:raise ValueError('explicit program origin missing')
            counts['explicit_tool_actions']+=1
    return counts


class InactiveMotor:
    kind=None
    remaining=0
    def __init__(self):self.pairs=SimpleNamespace(seen={},matched=set(),failed_pairs=set())
    def observe(self,*args,**kwargs):raise RuntimeError('autonomous motor is unavailable')
    def cached(self,*args,**kwargs):raise RuntimeError('autonomous motor is unavailable')
    def prepare(self,*args,**kwargs):raise RuntimeError('autonomous motor is unavailable')


def install_classes(*,ocr=None,compact_feedback=True):
    from skill_runtime import install_classes as core_classes
    from agent_runtime import host_cards,check_args
    from submission.public_tools import PublicToolbox,SCHEMAS
    from submission.held_pointer import supported,hold,release
    Base,LegacyToolbox=core_classes(ocr=ocr,compact_feedback=compact_feedback,
        preserve_controllers=False,_policy_core=True)
    AgentToolbox=next(c for c in LegacyToolbox.__mro__ if c.__name__=='AgentToolbox')

    class Toolbox(LegacyToolbox):
        def detect(self,obs):return PublicToolbox.detect(self,obs)

        def observe(self,obs):
            stamp=(obs.frame,obs.elapsed_s,hashlib.sha256(obs.image).hexdigest())
            if self.crop_key!=stamp:
                self.crop_view=None;self.read_cache.clear();self.read_calls=0
            self.crop_key=stamp
            # Deliberately bypass GroundedToolbox.observe, which silently
            # remembers prior card faces and exports their hidden identities.
            PublicToolbox.observe(self,obs)
            self.tracker=None;self.pending_track=None;self.pending_maze=None
            self.current_paddle_scene=None;self.paddle_available=False
            self.auto_snapshot=None
            for obj in self.objects:
                for key in ['face_group','seen_before','matched','matched_cards']:obj.pop(key,None)
            ack=(obs.frame,obs.elapsed_s)
            if self.ack_seen!=ack:
                if obs.last_action.get('ok') and obs.last_action.get('tool') not in {None,'skip','wait','sequence'}:
                    self.control_epoch+=1
                self.ack_seen=ack
            if self.scene.obs is not None:self.ensure_scene(obs)

        def schemas(self,obs):
            values=copy.deepcopy(SCHEMAS)
            values.update({n:{'returns':host_cards(obs.info,{n})[n]['description']} for n in ['crop','help','release_inputs']})
            if supported(obs):values['hold_pointer']={'returns':host_cards(obs.info,{'hold_pointer'})['hold_pointer']['description']}
            if self.read_calls>=2:
                for n in ['vision','crop','help','effect']:values.pop(n,None)
            values.update({n:{'returns':v['description']} for n,v in self.cards(obs).items()})
            return values

        def vision_result(self,obs):
            return {'objects':copy.deepcopy(self.objects),'frame':obs.frame,'time_s':obs.elapsed_s,
                'order':'arbitrary; choose by visible evidence',
                'memory':'No prior hidden card identities. Store remembered observations explicitly with notes.'}

        def call(self,name,args,obs):
            if name in REMOVED:raise ValueError('game-solving controller removed: '+name)
            if name in self.all_cards(obs) or name=='help':return super().call(name,args,obs)
            if name=='crop':return AgentToolbox.call(self,name,args,obs)
            if name not in self.schemas(obs):raise ValueError('tool unavailable: '+str(name))
            check_args(args,host_cards(obs.info,{name})[name]['parameters'])
            if name in {'vision','effect'} or name=='notes' and 'value' not in args:
                self.read_calls+=1
                if self.read_calls>2:raise ValueError('read budget exhausted; use supplied results')
            if name=='vision':
                self.last_vision=(obs.frame,obs.elapsed_s)
                return self.vision_result(obs),None
            if name in {'hold_pointer','release_inputs'}:
                action=hold(obs,args) if name=='hold_pointer' else release(obs)
                action.meta.update(source='host_tool_pointer_hold' if name=='hold_pointer' else 'host_tool_release_inputs',
                    bounded_host_input=True,model_requested=True)
                return {'status':'requested','auto_release':True,'source':'explicit model tool arguments'},action
            result,action=PublicToolbox.call(self,name,args,obs)
            owner=getattr(self,'owner',None)
            sid=next((e.get('sample_id') for e in reversed(owner.last_trace.get('events',[]))
                if e.get('sample_id') is not None),None) if owner else None
            if self.pending_object:self.pending_object['origin_sample_id']=sid
            if action is not None:action.meta.update(origin_sample_id=sid,model_requested=True)
            return result,action

        def service(self,obs):
            if self.skills.active:
                try:return self.skills.tick(obs)
                except (ValueError,TypeError,RuntimeError,OSError,TimeoutError) as error:
                    return self.skills.finish(obs,'failed','experiment service error: '+str(error)[:180])
            pending=copy.deepcopy(self.pending_object)
            action,result=PublicToolbox.service(self,obs)
            if action is not None and pending:
                action.meta.update(origin_sample_id=pending.get('origin_sample_id'),model_requested=True,
                    explicitly_selected_object_id=pending['id'])
            return action,result

    class Agent(Base):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            self.toolbox=Toolbox();self.toolbox.owner=self;self.motor=InactiveMotor();self.pending_pointer=None

        def _reset(self):
            super()._reset()
            self.toolbox=Toolbox();self.toolbox.owner=self;self.motor=InactiveMotor();self.pending_pointer=None

        def finalize(self,action,obs):
            # An absolute click stays absolute. Selected-object tools perform
            # their advertised ID -> current geometry conversion separately.
            return action

        def needs_finalize(self,action):return False
        def pointer_requires_refresh(self,action,obs):return False

        def build_agent_request(self,obs,tools,frame,elapsed):
            request=super().build_agent_request(obs,tools,frame,elapsed)
            request['metadata'].update(action_policy=VERSION,autonomous_game_controllers=False)
            request['messages'][0]['content']+='\nACTION OWNERSHIP: You choose the target, direction, duration and next action. The host does not solve card pairs, steer paddles, solve mazes, aim at another target, extend firing, or snap coordinates. Use perception/notes and explicit bounded programs. Absolute coordinates execute as requested; object_action/run_skill bindings execute only the object IDs you explicitly selected.'
            # Generic guidance is retained; legacy card-memory claims are removed.
            request['messages'][0]['content']=request['messages'][0]['content'].replace(
                'selectable flag, face group and geometry','current visible geometry')
            return request

        def step(self,obs,tools):
            from context_recovery import RecoveryWait,RecoveryBlocked
            self.finalization_observation=None
            manager=self.context_recovery
            if manager:
                manager.begin(obs)
                try:
                    if manager.state=='blocked':raise RecoveryBlocked()
                    manager.prepare_step();action=super().step(obs,tools)
                except RecoveryWait:action=manager.signal_action()
                except RecoveryBlocked:action=manager.signal_action(blocked=True)
            else:action=super().step(obs,tools)
            if action.meta.get('source') in FORBIDDEN_SOURCES or 'visual_skill' in action.meta:
                raise RuntimeError('removed automatic controller reached dispatch')
            if action.meta.get('source')=='delegating_agent':
                from gga.protocol import validate
                calls=getattr(self.backend,'calls',[])
                sid=next((e.get('sample_id') for e in reversed(self.last_trace.get('events',[]))
                    if e.get('operation')=='act'),None)
                call=next((c for c in reversed(calls) if c.get('sample_id',c.get('response',{}).get('_sample_id'))==sid),None)
                if call:
                    raw=json.loads(call['response']['choices'][0]['message']['content'])
                    name=raw.get('name',raw.get('tool'));args=raw.get('args',raw.get('params',{}))
                    if name!=action.tool or validate(name,args,obs.info['width'],obs.info['height'])!=action.params:
                        raise RuntimeError('physical action differs from validated model request')
                    action.meta['model_action_audit']={'sample_id':sid,'raw_tool':name,
                        'raw_args':copy.deepcopy(args),'validated_params':copy.deepcopy(action.params),'unchanged':True}
            action.meta['action_policy']=VERSION
            self.last_trace['action_policy']=VERSION
            return action
    return Agent,Toolbox
