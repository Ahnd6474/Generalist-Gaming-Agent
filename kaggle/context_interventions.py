"""Model-boundary context ablations; never change pixels, tools, or actions."""
from __future__ import annotations

import copy
import hashlib
import json

PROFILES={'full':(), 'no_memory':('memory',), 'no_results':('results',), 'no_feedback':('feedback',)}
MEMORY_KEYS={'memory','reusable_lessons'}
FEEDBACK_KEYS={'last_action','recent_requests_not_confirmed_execution','interface_error',
    'public_action_feedback','public_effect'}
FLOW_FEEDBACK={'last_input_acknowledged','consecutive_skip_decisions','last_skip_reason',
    'stagnation_warning','read_budget_warning'}


def transform(request,removed=()):
    """Remove only named evidence channels from an already formatted request.

    Results include both host tools and sub-agent returns. Feedback includes
    acknowledgements/history/effects, not current held inputs or call budgets.
    The operation schema and original public screenshots are kept identical.
    """
    removed=set(removed)
    if removed-{'memory','results','feedback'}:raise ValueError('unknown intervention')
    value=copy.deepcopy(request)
    changes=[]
    for message in value['messages']:
        if message.get('role')!='user':continue
        string=isinstance(message['content'],str)
        parts=[{'type':'text','text':message['content']}] if string else message['content']
        keep=[];drop_crop_image=False;images_seen=0
        for part in parts:
            if part.get('type') in {'image','image_url'}:
                images_seen+=1
                if drop_crop_image and images_seen>1:
                    changes.append('public_crop.image');drop_crop_image=False
                else:keep.append(part)
                continue
            if part.get('type')!='text':keep.append(part);continue
            lines=[]
            for line in part['text'].splitlines(keepends=True):
                try:state=json.loads(line)
                except ValueError:lines.append(line);continue
                if not isinstance(state,dict):lines.append(line);continue
                keys=(MEMORY_KEYS if 'memory' in removed else set()) | (FEEDBACK_KEYS if 'feedback' in removed else set())
                if 'results' in removed:keys |= {'returned_results','public_crop'}
                for key in keys:
                    if key in state:
                        changes.append(key)
                        if key=='public_crop' and len(state)==1:drop_crop_image=True
                        state.pop(key)
                flow=state.get('execution_flow',{})
                if 'feedback' in removed:
                    for key in FLOW_FEEDBACK:
                        if key in flow:flow.pop(key);changes.append('execution_flow.'+key)
                if 'results' in removed and 'next_operation' in flow:
                    flow.pop('next_operation');changes.append('execution_flow.next_operation')
                if state:lines.append(json.dumps(state,ensure_ascii=False,separators=(',',':'))+('\n' if line.endswith('\n') else ''))
            if lines:
                part['text']=''.join(lines);keep.append(part)
        message['content']=keep[0]['text'] if string and keep else keep
    # full must be byte/structure identical, not merely semantically equivalent.
    if not removed:return copy.deepcopy(request),{'removed':[],'fields':[]}
    if value.get('response_schema')!=request.get('response_schema'):
        raise ValueError('ablation changed response support')
    return value,{'removed':sorted(removed),'fields':sorted(changes)}


def profiles_factorial():
    channels=['memory','results','feedback']
    return {('full' if bits==0 else 'drop_'+'_'.join(c for i,c in enumerate(channels) if bits&(1<<i))):
        tuple(c for i,c in enumerate(channels) if bits&(1<<i)) for bits in range(8)}


def request_sha(request):
    return hashlib.sha256(json.dumps(request,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
