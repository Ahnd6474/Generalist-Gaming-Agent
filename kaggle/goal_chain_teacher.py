"""Collection-only grounded tool-to-input teacher. No evaluation overrides."""
import copy
import io
import json
import re

import numpy as np
from PIL import Image


class TeacherAbstain(BaseException):
    pass


def tool(tool_name,**args):return {'op':'tool','name':tool_name,'args':args}


def tap(key):
    return tool('sequence',steps=[{'keys':[key],'buttons':[],'duration_ms':50},
        {'keys':[],'buttons':[],'duration_ms':50}])


def grounded_center(result,query):
    """Read only the actual returned geometry; never guess a default center."""
    candidate=result.get('target')
    if candidate is None:
        normalize=lambda x:re.sub(r'[^a-z0-9]','',str(x).lower())
        candidates=[c for c in result.get('candidates',[]) if normalize(c.get('text','')).startswith(normalize(query)) and c.get('ocr_score',0)>=.85]
        if len(candidates)!=1:raise TeacherAbstain('UI result is not uniquely grounded: '+query)
        candidate=candidates[0]
    point=candidate.get('center')
    if not point or len(point)!=2:raise TeacherAbstain('missing actual returned coordinates')
    return [round(point[0]),round(point[1])]


def target_center(raw):
    """Current visible red/purple target geometry; no native target list."""
    from submission.visual_motor import components
    with Image.open(io.BytesIO(raw)) as im:a=np.asarray(im.convert('RGB').resize((im.width//2,im.height//2)),dtype=np.int16)
    r,g,b=a[:,:,0],a[:,:,1],a[:,:,2]
    mask=((r>180)&(r-g>85)&(r-b>35))|((r>130)&(b>135)&(g<150)&(b-g>55))
    mask[:min(65,mask.shape[0]//5)]=False
    boxes=components(mask,1,minimum=8)
    boxes=[v for v in boxes if 4<=v[2]-v[0]<=100 and 4<=v[3]-v[1]<=100 and .45<(v[2]-v[0])/(v[3]-v[1])<2.2]
    if not boxes:return None
    box=min(boxes,key=lambda v:(v[2]-v[0])*(v[3]-v[1]))
    return [round(box[0]+box[2]),round(box[1]+box[3])]


class GroundedTeacher:
    def __init__(self,folder,game,seed,split):
        self.folder=folder;self.game=game;self.seed=seed;self.split=split;self.records=[]

    def prepare(self,step,kind,target=None,*,query=None,snapshot=None,verify=None,injected=False):
        self.step=step;self.kind=kind;self.target=target;self.query=query;self.snapshot=snapshot;self.verify=verify
        self.injected=injected

    def complete(self,request):
        from agent_runtime import payloads
        from model_harness import public_request
        from correction_data import context_key
        from structured_actions import validate_target
        state,_,_=payloads(request['messages']);results=state.get('returned_results',[]);frame=state['frame']
        def found(name,predicate=lambda value:True):
            return next((r['result'] for r in reversed(results) if r.get('tool')==name and isinstance(r.get('result'),dict)
                and r['result'].get('observed_frame')==frame and predicate(r['result'])),None)
        evidence={}
        if state.get('held',{}).get('buttons') and not self.injected:
            value=tool('release_inputs');evidence['observed_held_buttons']=state['held']['buttons']
        elif self.verify and found('verify_transition',lambda r:r.get('snapshot_id')==self.verify['snapshot_id']) is None:
            value=tool('verify_transition',**self.verify)
        elif self.snapshot and found('scene_snapshot',lambda r:r.get('snapshot_id')==self.snapshot) is None:
            value=tool('scene_snapshot',name=self.snapshot,include_texts=True)
        elif self.query:
            result=found('find_ui')
            if result is None:value=tool('find_ui',query=self.query)
            else:
                x,y=grounded_center(result,self.query);value=tool('click',x=x,y=y)
                evidence={'actual_find_ui_result':copy.deepcopy(result),'requested_query':self.query,
                    'used_returned_center':[x,y],'same_observed_frame':True}
                if self.injected and self.target is not None:
                    value=copy.deepcopy(self.target)
                    evidence.update(used_returned_center=None,ignored_returned_center=[x,y],injected_wrong_click=True)
        elif self.target is not None:value=copy.deepcopy(self.target)
        else:raise TeacherAbstain('no collector plan')
        validate_target(value,request['response_schema'])
        saved=public_request(request,self.folder)
        self.records.append({'id':context_key(request),'game':self.game,'seed':self.seed,'split':self.split,
            'role':request['metadata']['agent_role'],'source_step':self.step,'kind':self.kind,
            'messages':saved['messages'],'response_schema':saved['response_schema'],'request_metadata':saved['metadata'],
            'target':value,'interaction_harness':'interaction-v1','public_evidence':evidence,
            'collector_injected_failure':self.injected,'native_event_verified':False,'ppo_eligible':False,
            'source_episode':f'{self.game}-{self.seed}','split_group':f'{self.game}-{self.seed}'})
        return {'choices':[{'message':{'content':json.dumps(value,separators=(',',':'))},'finish_reason':'stop'}],
            'usage':{'completion_tokens':len(json.dumps(value))//4,'prompt_tokens':0}}
