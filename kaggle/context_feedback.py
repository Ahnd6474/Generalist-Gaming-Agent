"""Opt-in feedback experiment after the policy712 channel ablation.

No action is selected or replaced here. Preserve current errors, physical-input
state, original pixels, memory and returned results in the compact candidate.
"""
from __future__ import annotations

import copy,json
from context_interventions import transform,FLOW_FEEDBACK

GUIDANCE='''
EXECUTION FEEDBACK: An accepted input only confirms dispatch, never game progress.
Pixel-change measurements are observations, not success or failure labels. No previous physical input is normal at the beginning; choose the first useful input from the screenshot and controls.
Past requests (including skip) are history, not examples to repeat. Correct a current execution error using its actual message. After an inspection or child return, choose the next useful operation from current evidence.
Wait only for a pending input program, a triggered animation, or another event that can happen without a new input. Otherwise choose an operation that can advance the task. Keep valid waiting available.
'''

VARIANTS=('full','drop_history','drop_ack','drop_error','drop_action_feedback',
    'drop_effect','drop_flow','drop_feedback','prompt_only','compact')
DROP={'drop_history':{'recent_requests_not_confirmed_execution'},'drop_ack':{'last_action'},
    'drop_error':{'interface_error'},'drop_action_feedback':{'public_action_feedback'},
    'drop_effect':{'public_effect'}}


def adapt(request,variant):
    if variant not in VARIANTS:raise ValueError('unknown feedback variant')
    if variant=='full':return copy.deepcopy(request)
    if variant=='drop_feedback':return transform(request,('feedback',))[0]
    value=copy.deepcopy(request)
    if variant=='compact':
        # Keep only factual current dispatch/errors and measured effects, without
        # feeding prior action sequences and repeated-failure instructions back.
        from agent_runtime import payloads
        state,_,_=payloads(request['messages'])
        feedback={}
        ack=state.get('last_action') or {}
        if ack.get('tool') not in {None,'skip'} or ack.get('ok') is False:
            feedback['dispatch']={k:ack[k] for k in ('tool','ok','error','frame') if k in ack}
        if state.get('interface_error'):feedback['current_interface_error']=state['interface_error']
        effect=state.get('public_effect') or {}
        if effect.get('status')=='measured':
            feedback['pixel_measurement']={k:effect[k] for k in ('observed_frame','screen_change','local_change') if k in effect}
        value=transform(request,('feedback',))[0]
        if feedback:
            message=next(m for m in value['messages'] if m.get('role')=='user')
            part={'type':'text','text':json.dumps({'execution_feedback':feedback},separators=(',',':'))}
            if isinstance(message['content'],list):message['content'].append(part)
            else:message['content']+='\n'+part['text']
    elif variant in DROP or variant=='drop_flow':
        for message in value['messages']:
            if message.get('role')!='user':continue
            string=isinstance(message['content'],str)
            parts=[{'type':'text','text':message['content']}] if string else message['content']
            for part in parts:
                if part.get('type')!='text':continue
                lines=[]
                for line in part['text'].splitlines():
                    try:state=json.loads(line)
                    except ValueError:lines.append(line);continue
                    if not isinstance(state,dict):lines.append(line);continue
                    for key in DROP.get(variant,()):state.pop(key,None)
                    if variant=='drop_flow':
                        for key in FLOW_FEEDBACK:state.get('execution_flow',{}).pop(key,None)
                    lines.append(json.dumps(state,ensure_ascii=False,separators=(',',':')))
                part['text']='\n'.join(lines)
            if string:message['content']=parts[0]['text']
    if variant in {'compact','prompt_only'}:
        next(m for m in value['messages'] if m.get('role')=='system')['content']+='\n'+GUIDANCE
    if value.get('response_schema')!=request.get('response_schema'):raise ValueError('feedback adaptation changed action support')
    value.setdefault('metadata',{})['feedback_variant']=variant
    return value


def compact_agent_class():
    from agent_runtime import install_classes
    Base=install_classes()[0]
    class CompactFeedbackAgent(Base):
        def build_agent_request(self,obs,tools,frame,elapsed):
            return adapt(super().build_agent_request(obs,tools,frame,elapsed),'compact')
    return CompactFeedbackAgent
