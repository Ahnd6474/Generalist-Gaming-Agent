"""Compile observed held-state changes without inventing an automatic release."""
from __future__ import annotations

STATE_EVENTS={'keydown','keyup','pointerdown','pointerup','blur'}
POINTER_EVENTS={'pointermove','pointerdown','pointerup'}


def project_pointer(pointer,css,size):
    if pointer is None:return None
    return {'x':max(0,min(size[0]-1,round(pointer[0]*size[0]/css['width']))),
            'y':max(0,min(size[1]-1,round(pointer[1]*size[1]/css['height'])))}


def event_time(event):
    return event.get('active_elapsed_s',event.get('performance_ms',0)/1000)


def observed_program(event,future,*,point,normalize_key=lambda x:x,cap_ms=1000,previous_held=None):
    """Future observed inputs are labels only, never observation/prompt content.

    A duration on the last native sequence step does NOT release its keys.
    Include actual state transitions; a censored held state stays explicitly held.
    Pointer coordinates are emitted only for real pointer events.
    """
    start=event_time(event);end=start+cap_ms/1000
    def state(e):return {'keys':sorted({normalize_key(k) for k in e.get('keys',[])}),
                         'buttons':sorted(set(e.get('buttons',[])))}
    initial=state(event)
    proof={'observed_window_ms':cap_ms,'motor_quantum_ms':50,
           'held_state_change_observed':False,'max_window_ms':cap_ms,
           'observed_transition_event_ids':[],'invented_release':False}
    # Motion is a physical move, not a click/keyboard program. This also lets the
    # unchanged public-pixel paddle controller recognize the selected capability.
    previous_held=previous_held or {}
    if event['kind']=='pointermove' and not initial['keys'] and not initial['buttons'] and not previous_held.get('keys') and not previous_held.get('buttons'):
        coords=point(event)
        if coords is None:raise ValueError('observed pointer motion needs coordinates')
        proof.update(representation='move',terminal_state_persists=False)
        return {'op':'tool','name':'move','args':coords},proof
    states=[(start,event,initial)];current=initial
    # A completed release is itself the decision, not the next unrelated
    # click/press. End a gesture at its first observed all-inputs-up state.
    if not initial['keys'] and not initial['buttons']:future=[];end=start
    for other in future:
        if other.get('active_segment',0)!=event.get('active_segment',0):break
        t=event_time(other)
        if t<start:raise ValueError('human input times are not ordered')
        if t>end:break
        if other['kind']=='pause_state' and other.get('paused'):
            end=t;break
        if other.get('recorder_control') or other.get('recorder_paused'):continue
        new=state(other)
        if other['kind'] in STATE_EVENTS and new!=current:
            states.append((t,other,new));current=new
            proof['observed_transition_event_ids'].append(other.get('event_id'))
            if not current['keys'] and not current['buttons']:
                end=t;break
        elif other['kind']=='pointermove' and current['buttons']:
            states.append((t,other,new));current=new
    steps=[]
    for i,(t,e,s) in enumerate(states):
        step=dict(s)
        if e['kind'] in POINTER_EVENTS:
            coords=point(e)
            if coords is not None:step.update(coords)
        next_t=states[i+1][0] if i+1<len(states) else end
        # A final observed empty state needs no arbitrary extra hold.
        duration=0 if i==len(states)-1 and not s['keys'] and not s['buttons'] else max(50,round((next_t-t)*1000))
        step['duration_ms']=duration;steps.append(step)
    proof.update(observed_window_ms=round((end-start)*1000),
        held_state_change_observed=bool(proof['observed_transition_event_ids']),
        representation='observed_state_sequence',
        terminal_state_persists=bool(current['keys'] or current['buttons']),
        release_observed=bool(not current['keys'] and not current['buttons'] and
            (len(states)>1 or event['kind'] in {'keyup','pointerup','blur'})))
    return {'op':'tool','name':'sequence','args':{'steps':steps}},proof
