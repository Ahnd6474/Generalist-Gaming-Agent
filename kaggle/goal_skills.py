"""Bounded public-observation options, with explicit narrow completion goals."""
from __future__ import annotations
import copy,time


class GoalSkills:
    def __init__(self,scene):self.scene=scene;self.active=None;self.serial=0
    def action(self,tool,params,obs):
        from gga.protocol import Action,validate
        state=self.active;state['actions']+=1
        return Action(tool,validate(tool,params,obs.info['width'],obs.info['height']),
            {'source':'host_tool_goal_skill','bounded_host_input':True,'skill_id':state['id'],
                'skill_name':state['name'],'evidence_frame':obs.frame})
    def release(self,obs):
        from submission.held_pointer import release
        result=release(obs)
        if self.active:result.meta.update(skill_id=self.active['id'],skill_name=self.active['name'])
        return result
    def start(self,name,args,obs):
        if self.active:raise ValueError('a skill is already running; cancel it first')
        if name not in {'activate_ui','select_and_place','aim_and_fire','recover_inputs'}:raise ValueError('unknown skill')
        duration=args.get('duration_ms',2500)
        if type(duration) is not int or not 200<=duration<=5000:raise ValueError('skill duration must be200..5000ms')
        self.serial+=1;self.active={'id':'skill_'+str(self.serial),'name':name,'args':copy.deepcopy(args),
            'start_s':obs.elapsed_s,'wall_start':time.monotonic(),'duration_s':duration/1000,
            'phase':'prepare','actions':0,'confirmations':0,'last_check_frame':None}
        return {'status':'running','skill_id':self.active['id'],'skill':name,'goal':self.goal(),
            'completion':'public predicate or bounded program only; no native score claim'},self.release(obs)
    def goal(self):
        state=self.active;args=state['args'];name=state['name']
        if name=='recover_inputs':return 'documented inputs released'
        if name=='aim_and_fire':return 'bounded tracking/fire program; hits are not measured'
        if args.get('expected_text'):return 'new visible text: '+args['expected_text']
        if name=='activate_ui':return 'queried UI text disappears; not proof of game playing'
        return 'input sequence dispatched; visual task success requires an explicit predicate'
    def finish(self,obs,status,reason,evidence=None):
        state=self.active
        result={'status':status,'skill':state['name'],'skill_id':state['id'],'goal':self.goal(),
            'reason':reason,'actions_dispatched':state['actions'],'evidence':evidence or {},
            'observed_frame':obs.frame,'elapsed_s':obs.elapsed_s,'source':'public observation verification'}
        action=self.release(obs);self.active=None
        return action,{'tool':'run_skill','result':result}
    def cancel(self,obs):
        if self.active:return self.finish(obs,'cancelled','caller cancelled the active skill')
        return self.release(obs),{'tool':'cancel_skill','result':{'status':'idle'}}
    def tick(self,obs):
        from submission.public_tools import documented_key
        if self.active is None:return None,None
        state=self.active;args=state['args'];name=state['name']
        if obs.elapsed_s-state['start_s']>state['duration_s'] or time.monotonic()-state['wall_start']>state['duration_s']+2:
            status='completed' if name=='aim_and_fire' else 'uncertain'
            return self.finish(obs,status,'bounded skill time ended; no unverified game success is claimed')
        if state['actions']>=8:return self.finish(obs,'uncertain','action budget reached')
        if getattr(obs,'last_action',{}).get('ok') is False:
            return self.finish(obs,'failed','actual input dispatch was rejected',obs.last_action)
        if name=='recover_inputs':
            held=getattr(obs,'held',{}) or {}
            if not held.get('keys') and not held.get('buttons') and not getattr(obs,'program_left_s',0):
                return self.finish(obs,'succeeded','public input state confirms release')
            return self.release(obs),None
        if state['phase']=='prepare':
            if name in {'activate_ui','select_and_place'}:
                state['snapshot']=state['id'];self.scene.snapshot(state['snapshot'])
            if name=='activate_ui':
                ui=self.scene.find_ui(args.get('query',''))
                if ui.get('status')!='unique':return self.finish(obs,'uncertain','no unique current labeled rectangle',ui)
                state['phase']='verify';state['last_action_s']=obs.elapsed_s
                x,y=ui['target']['center']
                return self.action('click',{'x':x,'y':y,'button':'left'},obs),None
            if name=='select_and_place':
                key=args.get('key')
                if not documented_key(key,obs.info['controls']):return self.finish(obs,'failed','selection key is not documented')
                if not all(type(args.get(k)) in {int,float} for k in ('x','y')):raise ValueError('placement requires explicit public x/y')
                state['phase']='place'
                return self.action('press_key',{'key':key,'hold_ms':50},obs),None
            if name=='aim_and_fire':state['phase']='track'
        if state['phase']=='place':
            state['phase']='verify';state['last_action_s']=obs.elapsed_s
            return self.action('click',{'x':args['x'],'y':args['y'],'button':'left'},obs),None
        if state['phase']=='verify':
            if state['last_check_frame']==obs.frame:return self.action('skip',{},obs),None
            state['last_check_frame']=obs.frame
            kind='text_appeared' if args.get('expected_text') else 'text_disappeared' if name=='activate_ui' else 'image_change'
            query=args.get('expected_text') or args.get('query')
            result=self.scene.verify(state['snapshot'],kind,query)
            state['confirmations']=state['confirmations']+1 if result['status']=='succeeded' else 0
            if state['confirmations']>=2:return self.finish(obs,'succeeded','predicate observed in two distinct public frames',result)
            if obs.elapsed_s-state['last_action_s']>1.5:
                return self.finish(obs,'uncertain','postcondition not independently established; no blind repeated click',result)
            # Waiting is bounded and follows an actual input, not a model loop.
            from gga.protocol import Action
            return Action('skip',{}, {'source':'host_tool_goal_skill_wait','skill_id':state['id']}),None
        if state['phase']=='track':
            tracks=[t for t in self.scene.track_objects(.15)['tracks'] if t['actionable']]
            if args.get('track_id'):tracks=[t for t in tracks if t['track_id']==args['track_id']]
            elif args.get('target_kind'):tracks=[t for t in tracks if t['kind']==args['target_kind']]
            else:return self.finish(obs,'failed','explicit track_id or unique target_kind required')
            if len(tracks)!=1:return self.finish(obs,'uncertain','target lost or ambiguous; arbitrary first-object selection refused')
            target=tracks[0];point=target['predicted_center'] or target['center']
            x=min(max(point[0],0),obs.info['width']-1);y=min(max(point[1],0),obs.info['height']-1)
            from submission.held_pointer import hold,supported
            if not supported(obs):return self.finish(obs,'failed','continuous fire is not documented in public controls')
            action=hold(obs,{'x':x,'y':y,'duration_ms':200})
            state['actions']+=1;action.meta.update(skill_id=state['id'],skill_name=name)
            return action,None
        raise RuntimeError('invalid skill phase')
