"""Model-selected recall of public observations; no semantic matching or input."""
import base64
from collections import OrderedDict
import copy
import hashlib
import json

NAME = 'recall_observation'
CAPACITY = 128
MAX_RECALL = 4


def card():
    return {'description': 'Retrieve up to four earlier screenshots YOU observed in this episode. '
            'Choose frame IDs from observation_archive (columns/rows table). Returns those images only; no object identities, matches, plan or input. '
            'Compare them with the current screen before choosing your own action.',
            'parameters': {'type':'object','properties':{'frame_ids':{'type':'array','items':{'type':'integer','minimum':0},
                'minItems':1,'maxItems':MAX_RECALL,'uniqueItems':True}},'required':['frame_ids'],'additionalProperties':False}}


class Archive:
    def __init__(self, capacity=CAPACITY):
        self.capacity=capacity;self.frames=OrderedDict();self.selected=[]

    def observe(self, frame, elapsed, image):
        if type(frame) is not int or frame < 0 or elapsed < 0:raise ValueError('invalid public observation')
        if self.frames and frame < next(reversed(self.frames)):raise ValueError('observation clock moved backwards')
        self.frames[frame]={'frame':frame,'elapsed_s':elapsed,'image':image,'sha256':hashlib.sha256(image).hexdigest()}
        while len(self.frames)>self.capacity:self.frames.popitem(last=False)
        self.selected=[f for f in self.selected if f in self.frames]

    def available(self, current):
        return [{'frame':f,'elapsed_s':round(v['elapsed_s'],3)} for f,v in self.frames.items() if f<current]

    def recall(self, ids, current):
        if not isinstance(ids,list) or not 1<=len(ids)<=MAX_RECALL or len(set(ids))!=len(ids):
            raise ValueError('choose one to four distinct earlier observed frame IDs')
        if any(type(f) is not int or f not in self.frames or f>=current for f in ids):
            raise ValueError('only retained earlier public frames may be recalled')
        self.selected=list(ids)
        return {'status':'recalled','frames':[{'frame':f,'elapsed_s':self.frames[f]['elapsed_s'],
                'image_sha256':self.frames[f]['sha256']} for f in ids],
                'source':'previously observed public screenshots','input_executed':False,
                'semantic_matching_performed':False}


def decorate(request, available, recalled):
    """Identical archive metadata and image order in SFT and live requests."""
    result=copy.deepcopy(request);parts=result['messages'][1]['content']
    first=next(p for p in parts if p.get('type')=='text');state=json.loads(first['text'])
    state['observation_archive']={'columns':['frame','elapsed_s'],'rows':[[r['frame'],round(r['elapsed_s'],3)] for r in available]}
    state['recalled_public_frames']=[{'frame':r['frame'],'elapsed_s':r['elapsed_s']} for r in recalled]
    first['text']=json.dumps(state,ensure_ascii=False,separators=(',',':'))
    for r in recalled:
        parts.extend([{'type':'text','text':f'Earlier public observation frame {r["frame"]}, elapsed {r["elapsed_s"]:.3f}s; not the current screen.'},
            {'type':'image_url','image_url':{'url':'data:image/jpeg;base64,'+base64.b64encode(r['image']).decode()}}])
    result['messages'][0]['content']+='\nPUBLIC RECALL: observation_archive lists your own past screenshots. Use recall_observation when prior visual evidence is needed. It never selects a game action or identifies a hidden object.'
    return result


def install():
    import policy_owned_harness,skill_runtime
    skill_runtime.READ_TOOLS.add(NAME)
    original=policy_owned_harness.install_classes
    def classes(*,ocr=None,compact_feedback=True):
        Base,Parent=original(ocr=ocr,compact_feedback=compact_feedback)
        class Toolbox(Parent):
            def __init__(self):super().__init__();self.archive=Archive()
            def observe(self,obs):
                self.archive.observe(obs.frame,obs.elapsed_s,obs.image)
                return super().observe(obs)
            def all_cards(self,obs):return {**super().all_cards(obs),NAME:card()}
            def cards(self,obs):
                values=super().cards(obs)
                if self.read_calls>=2 or not self.archive.available(obs.frame):values.pop(NAME,None)
                return values
            def call(self,name,args,obs):
                if name!=NAME:return super().call(name,args,obs)
                from structured_actions import validate_target
                validate_target(args,card()['parameters'])
                if self.read_calls>=2:raise ValueError('read budget exhausted')
                result=self.archive.recall(args['frame_ids'],obs.frame);self.read_calls+=1
                return result,None
        class Agent(Base):
            def __init__(self,*a,**kw):
                super().__init__(*a,**kw);self.toolbox=Toolbox();self.toolbox.owner=self
            def _reset(self):
                super()._reset();self.toolbox=Toolbox();self.toolbox.owner=self
            def build_agent_request(self,obs,tools,frame,elapsed):
                request=super().build_agent_request(obs,tools,frame,elapsed)
                ar=self.toolbox.archive
                return decorate(request,ar.available(obs.frame),[ar.frames[f] for f in ar.selected if f<obs.frame])
        return Agent,Toolbox
    policy_owned_harness.install_classes=classes
    return original
