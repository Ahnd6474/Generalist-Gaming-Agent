"""Explicit, read-only learned point prediction on a model-selected public box."""
import copy
import math
import hashlib
import json

NAME='predict_point'

def card():
    return {'description':'Estimate a point for ONE visible region you select, using a learned two-frame predictor. '
            'Supply box=[left,top,right,bottom] in current screenshot pixels and a short delay. Returns coordinates and uncertainty; '
            'does not choose a target or execute input. Verify relevance and explicitly click/move if useful.',
            'parameters':{'type':'object','properties':{
                'box':{'type':'array','items':{'type':'number'},'minItems':4,'maxItems':4},
                'horizon_s':{'type':'number','minimum':.05,'maximum':1.2}},
                'required':['box','horizon_s'],'additionalProperties':False}}

def predict(policy,obs,args,previous=None):
    from structured_actions import validate_target
    validate_target(args,card()['parameters'])
    box=args['box'];w,h=obs.info['width'],obs.info['height']
    if not all(math.isfinite(x) for x in box) or not (0<=box[0]<box[2]<=w and 0<=box[1]<box[3]<=h):
        raise ValueError('choose a valid currently visible screenshot region')
    if not hasattr(policy,'motion_head') or not getattr(policy,'motion_head_enabled',False):
        return {'status':'unavailable','input_executed':False}
    from target_motion_mse import encode_public
    import torch
    dt=obs.elapsed_s-previous[0] if previous else 0.
    raw=previous[1] if previous and .04<=dt<=1.5 else None
    public={'box':box,'width':w,'height':h,'dt_s':dt if raw else 0.,
            'horizon_s':args['horizon_s'],'velocity_px_s':[0.,0.],'associated':False}
    image,scalar,base=encode_public(obs.image,raw,public)
    head=policy.motion_head;head.eval();device=next(head.parameters()).device
    with torch.no_grad():xy,safe=head(image[None].to(device),scalar[None].to(device),base[None].to(device))
    point=[round(float(xy[0,i])*v) for i,v in enumerate([w-1,h-1])]
    probability=round(float(safe.sigmoid()),4)
    return {'status':'prediction','xy':point,'safe_probability':probability,
            'uncertain':probability<.75,'selected_box':copy.deepcopy(box),'frame':obs.frame,
            'horizon_s':args['horizon_s'],'private_state_at_inference':False,'input_executed':False,
            'limitations':'Training domain is moving circular targets; other regions may be out of domain.'}

def install(policy):
    """Install before any baseline; identical contract in collection and evaluation."""
    import policy_owned_harness
    import skill_runtime
    skill_runtime.READ_TOOLS.add(NAME)
    original=policy_owned_harness.install_classes
    def classes(*,ocr=None,compact_feedback=True):
        Base,Toolbox=original(ocr=ocr,compact_feedback=compact_feedback)
        class PointToolbox(Toolbox):
            def observe(self,obs):
                old=getattr(self,'point_observation',None)
                if old is not None and old[0]!=obs.elapsed_s:self.point_previous=old
                self.point_observation=(obs.elapsed_s,obs.image)
                return super().observe(obs)
            def all_cards(self,obs):return {**super().all_cards(obs),NAME:card()}
            def cards(self,obs):
                values=super().cards(obs)
                if self.read_calls>=2:values.pop(NAME,None)
                return values
            def call(self,name,args,obs):
                if name!=NAME:return super().call(name,args,obs)
                if self.read_calls>=2:raise ValueError('read budget exhausted; use previous prediction')
                self.read_calls+=1
                key=json.dumps([name,args],sort_keys=True)
                if key in self.read_cache:return {**copy.deepcopy(self.read_cache[key]),'cache_hit':True},None
                result=predict(policy,obs,args,getattr(self,'point_previous',None))
                self.read_cache[key]=copy.deepcopy(result)
                self.read_evidence[name]=(hashlib.sha256(obs.image).hexdigest(),self.control_epoch)
                return result,None
        class Agent(Base):
            def __init__(self,*a,**kw):
                super().__init__(*a,**kw);self.toolbox=PointToolbox();self.toolbox.owner=self
            def _reset(self):
                super()._reset();self.toolbox=PointToolbox();self.toolbox.owner=self
        return Agent,PointToolbox
    policy_owned_harness.install_classes=classes
    return original
