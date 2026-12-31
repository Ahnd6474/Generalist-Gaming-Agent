"""Tap-state safety and public uncertainty handoff; no native game state."""
import copy
import json
import math


def normalize_taps(value,controls):
    """The public Tower manual documents key taps, not keyboard holds."""
    result=copy.deepcopy(value)
    if 'tower' not in controls.lower() or 'Escape cancels placement' not in controls:return result,None
    name=value.get('name') if value.get('op')=='tool' else value.get('tool')
    args=result.get('args') if value.get('op')=='tool' else result.get('params')
    if name!='sequence' or not args or not args.get('steps'):return result,None
    steps=args['steps'];allowed={'Escape','1','2','3','n','N','u','U'}
    if any(s.get('buttons') or 'x' in s or 'y' in s or not set(s.get('keys',[]))<=allowed for s in steps):return result,None
    if not steps[-1].get('keys'):return result,None
    args['steps'].append({'keys':[],'buttons':[],'duration_ms':50})
    return result,{'reason':'documented keyboard tap requires a final empty held state','raw':value,'normalized':copy.deepcopy(result)}


def pointer_state(agent,obs):
    motor=agent.motor;motor.observe(obs)
    if not motor.modes(obs)[1]:return None
    m=motor.target_motion
    return {'frame':obs.frame,'source':'ordinary public screenshots and prior input acknowledgements',
        'objects':[{'box':list(b[:4]),'velocity_px_s':m.velocity.get(i),'associated':i in m.velocity} for i,b in enumerate(m.boxes)],
        'uncertain_count':sum(i not in m.velocity for i in range(len(m.boxes))),
        'estimated_dispatch_delay_s':m.delay,'instruction':'Unassociated or fading objects may disappear before a click. Observe a new ordinary frame or choose a currently tracked object; do not reuse an old absolute point.'}


def install_repair_agent(base,*,allow_injected=False):
    class RepairAgent(base):
        def finalize(self,action,obs):
            public=pointer_state(self,obs)
            if action.tool=='click' and public and not getattr(self.backend,'motion_head_enabled',False):
                stable=[o for o in public['objects'] if o['associated']]
                if stable:
                    point=[action.params['x'],action.params['y']]
                    candidate=min(stable,key=lambda o:math.dist(point,[(o['box'][0]+o['box'][2])/2,(o['box'][1]+o['box'][3])/2]))
                    b=candidate['box'];new=[round((b[0]+b[2])/2),round((b[1]+b[3])/2)]
                    action.params={**action.params,'x':new[0],'y':new[1]}
                    action.meta['public_reassociation']={'requested':point,'associated_box':b,'selected_center':new}
            return super().finalize(action,obs)

        def build_agent_request(self,obs,tools,frame,elapsed):
            request=super().build_agent_request(obs,tools,frame,elapsed)
            public=pointer_state(self,obs)
            if public:request['messages'][1]['content'].append({'type':'text','text':json.dumps({'public_pointer_state':public},separators=(',',':'))})
            request['messages'][0]['content']+='\nTAP CONTRACT: a keyboard sequence ends in its last held state. For a documented tap, finish with empty keys/buttons. Complete selection and placement, then switch to the documented wave control when further purchases are unavailable. Do not repeat a cancellation or unchanged click as a goal.'
            request['metadata']['repair_harness']='tap-and-public-uncertainty-v1'
            return request

        def step(self,obs,tools):
            from gga.protocol import Action
            injected=allow_injected and getattr(self.backend,'injected',False)
            public=pointer_state(self,obs)
            # A lease yields control to MAIN on uncertainty; a confident lease
            # still runs. No game IDs, rewards or native readings enter here.
            if public and self.motor.remaining>0 and self.motor.kind=='targets' and not getattr(self.backend,'motion_head_enabled',False):
                boxes=self.motor.target_motion.boxes
                if not boxes or max(range(len(boxes)),key=lambda i:(boxes[i][2]-boxes[i][0])*(boxes[i][3]-boxes[i][1])) not in self.motor.target_motion.velocity:
                    self.motor.remaining=0
            action=super().step(obs,tools)
            if injected:return action
            if action.meta.get('visual_skill') in {'fresh_visible_target','cached_visible_target'} and hasattr(self.backend,'predict_target_motion'):
                prediction=self.backend.predict_target_motion(action,obs)
                action.meta['target_motion_head']=prediction
                if prediction.get('accepted'):
                    action.params={**action.params,'x':prediction['xy'][0],'y':prediction['xy'][1]}
            value={'op':'act','tool':action.tool,'params':action.params}
            normalized,proof=normalize_taps(value,obs.info.get('controls',''))
            if proof:
                action.params=normalized['params'];action.meta['tap_release_normalization']=proof
            if action.meta.get('visual_skill') in {'fresh_visible_target','cached_visible_target'} and not action.meta.get('public_motion',{}).get('associated') and not action.meta.get('target_motion_head',{}).get('accepted'):
                rejected={'tool':action.tool,'params':copy.deepcopy(action.params),'public_motion':action.meta.get('public_motion')}
                self.motor.remaining=0
                action=Action('skip',{},dict(action.meta,source='public_uncertainty_handoff',rejected_pointer=rejected))
                self.last_trace['pointer_recovery_required']=rejected
            if self.recent:self.recent[-1]['requested']={'tool':action.tool,'params':copy.deepcopy(action.params)}
            self.last_trace['repair_harness']='tap-and-public-uncertainty-v1'
            return action
    return RepairAgent
