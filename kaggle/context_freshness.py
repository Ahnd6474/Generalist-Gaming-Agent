"""Opt-in, public-observation provenance for memory and returned recommendations.

This candidate changes model context only. It never chooses an action, removes
skip from its schema, or reads native game state. Enable after the ablation.
"""
from __future__ import annotations

import copy
import hashlib
import json

COMMON_GUIDANCE='''
CONTEXT FRESHNESS:
The CURRENT screenshot and documented controls outrank an earlier model note or recommendation.
Choose one next operation that can advance the current task. Waiting is useful only for an event that can happen without another input (an active control program, an already-triggered animation, or a documented timed spawn).
Do not wait for a state that requires your own input: revealing a face-down card, pressing a visible start control, selecting/building before a wave, or serving a ball.
'''
CHANNEL_GUIDANCE={
    'memory':'historical_model_note is your own earlier text, not a new observation and not proof that the scene is unchanged. Write memory only for a NEW observed fact needed later. Omit repeated scene captions, unchanged-menu descriptions and countdowns. Keep persistent observed facts in notes; check them against current evidence.',
    'results':'historical_results are expired suggestions, not commands for this decision. After a read or child return, use the evidence for an executable next operation. Ask a child for a specific uncertainty and a concrete recommended input, not generic advice to maintain the session.',
    'feedback':'An accepted input acknowledgement proves dispatch only, not game progress. Evaluate its visible effect before repeating it.',
}


class ContextScope:
    def __init__(self):
        self.notes={}
        self.results={}

    def observe_note(self,frame_id,text,frame,elapsed_s):
        old=self.notes.get(frame_id)
        if text and (old is None or old['text']!=text):
            self.notes[frame_id]={'text':text,'observed_frame':frame,'observed_elapsed_s':elapsed_s}

    def apply(self,request,*,frame_id,memory=True,results=True,feedback=True):
        value=copy.deepcopy(request)
        enabled={'memory':memory,'results':results,'feedback':feedback}
        if not any(enabled.values()):return value
        state_part=None
        for message in value['messages']:
            if message.get('role')!='user' or not isinstance(message['content'],list):continue
            for part in message['content']:
                if part.get('type')!='text':continue
                try:state=json.loads(part['text'])
                except ValueError:continue
                if isinstance(state,dict) and isinstance(state.get('game'),dict):
                    state_part=part;break
            if state_part:break
        if state_part is None:raise ValueError('freshness needs the formatted public observation')
        state=json.loads(state_part['text'])
        frame=state.get('frame',0);elapsed=state.get('elapsed_s',0)
        self.observe_note(frame_id,state.get('memory',''),frame,elapsed)
        audit={'memory_demoted':False,'results_expired':0,'feedback_clarified':False}
        if memory and state.get('memory'):
            note=self.notes[frame_id]
            state['historical_model_note']={**note,'age_s':max(0,elapsed-note['observed_elapsed_s']),
                'source':'earlier unverified model output; current screenshot has priority'}
            state['memory']=''
            audit['memory_demoted']=True
        if results:
            active=[];historical=[]
            for returned in state.get('returned_results',[]):
                key=hashlib.sha256(json.dumps(returned,sort_keys=True).encode()).hexdigest()
                source=self.results.setdefault(key,{'frame':frame,'elapsed_s':elapsed})
                persistent=returned.get('host_generated') and returned.get('tool') in {'help','notes'}
                if source['frame']==frame or persistent:
                    active.append({**returned,'evidence_observed_frame':source['frame']})
                else:
                    result=returned.get('result',{})
                    historical.append({'agent':returned.get('agent'),'tool':returned.get('tool'),
                        'observed_frame':source['frame'],'age_s':max(0,elapsed-source['elapsed_s']),
                        'summary':result.get('summary') if isinstance(result,dict) else str(result)[:180],
                        'status':'expired recommendation; action removed; reconsider current screenshot'})
                    audit['results_expired']+=1
            state['returned_results']=active
            if historical:state['historical_results']=historical
            if audit['results_expired']:
                state.setdefault('execution_flow',{})['next_operation']='Choose from CURRENT screenshot and controls; earlier action recommendations have expired.'
        if feedback:
            ack=state.get('last_action') or {}
            state['input_ack_semantics']={'accepted':bool(ack.get('ok')),
                'means':'input dispatch only; task progress not established by this acknowledgement'}
            review=state.get('public_action_feedback',{})
            if 'stagnation_review' in review:
                review['stagnation_review']='The same request repeated. Compare CURRENT visible effect and choose a useful next operation. Do not record another unchanged scene caption.'
            audit['feedback_clarified']=True
        state_part['text']=json.dumps(state,ensure_ascii=False,separators=(',',':'))
        value['messages'][0]['content']+='\n'+COMMON_GUIDANCE+'\n'+'\n'.join(
            CHANNEL_GUIDANCE[key] for key in CHANNEL_GUIDANCE if enabled[key])
        if value.get('response_schema')!=request.get('response_schema'):raise ValueError('freshness changed action support')
        value.setdefault('metadata',{})['context_freshness']=audit
        return value


def scoped_agent_class(features=None):
    from agent_runtime import install_classes
    Base=install_classes()[0]
    features={'memory':True,'results':True,'feedback':True} if features is None else dict(features)
    if set(features)!={'memory','results','feedback'} or any(type(v) is not bool for v in features.values()):
        raise ValueError('explicit memory/results/feedback booleans required')

    class ScopedAgent(Base):
        def _reset(self):
            super()._reset()
            self.context_scope=ContextScope()

        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            self.context_scope=ContextScope()

        def build_agent_request(self,obs,tools,frame,elapsed):
            request=super().build_agent_request(obs,tools,frame,elapsed)
            return self.context_scope.apply(request,frame_id=frame.id,**features)

        def step(self,obs,tools):
            action=super().step(obs,tools)
            for frame in self.stack:
                self.context_scope.observe_note(frame.id,frame.memory,obs.frame,obs.elapsed_s)
            return action
    return ScopedAgent
