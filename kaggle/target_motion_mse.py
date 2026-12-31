"""Fast public-frame correction head. Native truth is accepted only as labels."""
import io
import json
from pathlib import Path
import random

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F


INPUT_KEYS={'current_image','previous_image','box','width','height','dt_s','horizon_s','velocity_px_s','associated'}


def image_path(root,name):
    """Read portable relative image references, including old Windows exports."""
    from pathlib import PurePosixPath
    relative=PurePosixPath(name.replace('\\','/'))
    if relative.is_absolute() or '..' in relative.parts or ':' in str(relative):raise ValueError('unsafe motion image reference')
    root=Path(root).resolve();path=root.joinpath(*relative.parts).resolve()
    if not path.is_relative_to(root):raise ValueError('motion image escapes dataset')
    return path


def encode_public(current,previous,public):
    if set(public)-INPUT_KEYS:raise ValueError('private/unrecognized motion feature')
    b=public['box'];w,h=public['width'],public['height'];cx,cy=(b[0]+b[2])/2,(b[1]+b[3])/2
    size=max(96,3*(b[2]-b[0]),3*(b[3]-b[1]));region=(cx-size/2,cy-size/2,cx+size/2,cy+size/2)
    def patch(raw):
        with Image.open(io.BytesIO(raw)) as im:return np.asarray(im.convert('RGB').crop(region).resize((64,64)),dtype=np.float32).transpose(2,0,1)/255
    images=np.concatenate([patch(current),patch(previous or current)],axis=0)
    vx,vy=public.get('velocity_px_s') or [0,0];delay=float(public['horizon_s'])
    base=torch.tensor([cx/(w-1),cy/(h-1)],dtype=torch.float32)
    lead=torch.tensor([vx*delay/(w-1),vy*delay/(h-1)],dtype=torch.float32) if public.get('associated') else torch.zeros(2)
    scalar=torch.tensor([cx/w,cy/h,(b[2]-b[0])/w,(b[3]-b[1])/h,
        float(public.get('dt_s',0)),delay,vx/500,vy/500,float(bool(public.get('associated'))),
        float(previous is not None),size/w,size/h],dtype=torch.float32)
    return torch.from_numpy(images),scalar,base+lead


class TargetMotionHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.vision=nn.Sequential(nn.Conv2d(6,16,5,2,2),nn.ReLU(),nn.Conv2d(16,32,3,2,1),nn.ReLU(),
            nn.Conv2d(32,48,3,2,1),nn.ReLU(),nn.AdaptiveAvgPool2d((2,2)),nn.Flatten())
        self.shared=nn.Sequential(nn.Linear(192+12,128),nn.ReLU())
        self.offset=nn.Linear(128,2);self.safe=nn.Linear(128,1)
        nn.init.zeros_(self.offset.weight);nn.init.zeros_(self.offset.bias)

    def forward(self,images,scalar,base):
        feature=self.shared(torch.cat([self.vision(images.float()),scalar.float()],-1))
        return (base.float()+self.offset(feature).tanh()*.5).clamp(0,1),self.safe(feature).squeeze(-1)


def supervised_loss(xy,safe_logits,target_xy,observable_alive,safe_labels):
    mask=observable_alive.bool()
    mse=F.mse_loss(xy[mask],target_xy[mask]) if mask.any() else xy.sum()*0
    confidence=F.binary_cross_entropy_with_logits(safe_logits,safe_labels.float())
    return 100*mse+.1*confidence,{'coordinate_mse':float(mse.detach()),'safe_bce':float(confidence.detach()),'coordinate_labels':int(mask.sum())}


def train(policy,cfg,out):
    from pipeline_common import dump
    root=Path(cfg['outcome_input'])/'motion-data';device=policy.model.device
    def read(split,limit):
        rows=[json.loads(l) for l in (root/(split+'.jsonl')).read_text().splitlines()]
        random.Random(cfg['sampling_seed']).shuffle(rows);items=[]
        for row in rows[:limit]:
            p=row['input'];current=image_path(root,p['current_image']).read_bytes();previous=image_path(root,p['previous_image']).read_bytes() if p.get('previous_image') else None
            image,scalar,base=encode_public(current,previous,p);label=row['label']
            xy=torch.tensor([label['xy'][0]/(p['width']-1),label['xy'][1]/(p['height']-1)]) if label.get('xy') else torch.zeros(2)
            items.append((image,scalar,base,xy,float(label['observable_alive']),float(label['safe_to_aim']),
                p['width']-1,p['height']-1,float(p['associated']),float(p['horizon_s'])))
        if not items:raise ValueError('native target GT dataset is empty')
        return tuple(torch.stack([r[i] if torch.is_tensor(r[i]) else torch.tensor(r[i]) for r in items]).to(device) for i in range(10))
    train_data=read('train',cfg.get('motion_train_limit',4096));valid=read('validation',1024)
    if len(train_data[0])<128 or len(valid[0])<32:raise ValueError('native MSE supervision coverage insufficient')
    head=TargetMotionHead().to(device)
    warm=bool(cfg.get('motion_warm_start')) and hasattr(policy,'motion_head')
    if warm:head.load_state_dict(policy.motion_head.state_dict())
    optimizer=torch.optim.AdamW(head.parameters(),lr=.001,weight_decay=.0001)
    def assess(data):
        head.eval()
        with torch.no_grad():
            xy,logits=head(*data[:3]);mask=data[4].bool();uncertain=mask & ~data[8].bool() & (data[9]>=.3) & (data[9]<=.6)
            def score(pred,m):return float((pred[m]-data[3][m]).square().mean()) if m.any() else None
            return {'rows':len(xy),'labelled':int(mask.sum()),'mse':score(xy,mask),'classical_mse':score(data[2],mask),
                'uncertain_short_horizon_rows':int(uncertain.sum()),'uncertain_mse':score(xy,uncertain),
                'uncertain_classical_mse':score(data[2],uncertain),'safe_bce':float(F.binary_cross_entropy_with_logits(logits,data[5].float()))}
    before=assess(valid)
    best=before['mse']+.0005*before['safe_bce'] if warm else float('inf')
    weights={n:p.detach().clone() for n,p in head.state_dict().items()} if warm else None
    history=[]
    for epoch in range(cfg.get('motion_epochs',60)):
        head.train();order=torch.randperm(len(train_data[0]),device=device);last=None
        for offset in range(0,len(order),64):
            ids=order[offset:offset+64];batch=[r[ids] for r in train_data]
            xy,safe=head(*batch[:3]);loss,last=supervised_loss(xy,safe,batch[3],batch[4],batch[5])
            if not torch.isfinite(loss):raise ValueError('nonfinite native coordinate MSE')
            optimizer.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(head.parameters(),1);optimizer.step()
        report=assess(valid);report.update(epoch=epoch+1,training=last);history.append(report)
        selection=report['mse']+.0005*report['safe_bce']
        if selection<best:best=selection;weights={n:p.detach().clone() for n,p in head.state_dict().items()}
        if epoch%10==0:print('TARGET_NATIVE_MSE_PROGRESS',json.dumps(report),flush=True)
    head.load_state_dict(weights);after=assess(valid)
    enabled=after['uncertain_short_horizon_rows']>=12 and after['uncertain_mse'] is not None and after['uncertain_mse']<after['uncertain_classical_mse']
    policy.motion_head=head;policy.motion_head_enabled=enabled
    policy.stats['target_motion_mse']={'trained':True,'enabled':enabled,'train_rows':len(train_data[0]),'before':before,'after':after,
        'warm_start_from_selected_policy':warm,'initial_weights_in_validation_selection':warm,
        'ground_truth':'native object identity/position at labelled delivery frame, training only','safe_threshold':.75,
        'human_click_coordinates_used_as_truth':False,'apply_scope':'uncertain public target tracking only'}
    dump(Path(out)/'target-motion-mse-training.json',{'history':history,**policy.stats['target_motion_mse'],'ppo_enabled':False})


def predict(policy,action,obs):
    if not getattr(policy,'motion_head_enabled',False):return {'accepted':False,'reason':'head not enabled'}
    motion=action.meta.get('public_motion',{})
    if motion.get('associated'):return {'accepted':False,'reason':'confident classical association retained'}
    box=action.meta.get('box')
    if not box:return {'accepted':False,'reason':'public target box unavailable'}
    previous=[(t,raw) for t,raw in [*(getattr(obs,'history',[]) or []),*(getattr(obs,'frames',[]) or [])] if .04<=obs.elapsed_s-t<=.3]
    t,raw=min(previous,key=lambda x:abs(obs.elapsed_s-x[0]-.1)) if previous else (obs.elapsed_s,None)
    p={'box':box,'width':obs.info['width'],'height':obs.info['height'],'dt_s':obs.elapsed_s-t,
        'horizon_s':min(1.5,max(.05,motion.get('estimated_effect_delay_s',motion.get('estimated_dispatch_delay_s',.2)+obs.info.get('grid_frames',4)/obs.info.get('fps',20)))),
        'velocity_px_s':motion.get('velocity_px_s'),'associated':False}
    images,scalar,base=encode_public(obs.image,raw,p);device=policy.model.device
    policy.motion_head.eval()
    with torch.no_grad():xy,safe=policy.motion_head(images[None].to(device),scalar[None].to(device),base[None].to(device))
    probability=float(safe.sigmoid());point=[round(float(xy[0,i])*v) for i,v in enumerate([p['width']-1,p['height']-1])]
    return {'accepted':probability>=.75,'xy':point,'safe_probability':probability,'source':'native-GT MSE trained public two-frame head',
        'private_state_at_inference':False,'horizon_s':p['horizon_s']}
