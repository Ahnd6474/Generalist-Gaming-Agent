"""Small public-state value heads, capturing only the pre-action language prefix."""
from contextlib import contextmanager
import copy
import hashlib
import math
import time

ROLES=('main','skill','coach','critic','perceive')
AUX_SIZE=12


def public_features(request):
    from agent_runtime import payloads
    state,_,_=payloads(request['messages']);meta=request.get('metadata',{});clock=meta.get('critic_state',{})
    flow=state.get('execution_flow',{})
    def unit(x,scale):
        return min(1.,max(0.,float(x or 0)/scale))
    total=max(1.,float(clock.get('episode_seconds',60)))
    elapsed=float(clock.get('public_elapsed_s',state.get('elapsed_s',0)))
    aux=[unit(clock.get('remaining_s',max(0,total-elapsed)),total),unit(elapsed,total),
        unit(clock.get('program_left_s',0),5),unit(clock.get('depth',1),3),
        unit(state.get('remaining_internal_calls',4),4),unit(clock.get('frame_actions',0),8),
        unit(flow.get('consecutive_skip_decisions',0),10),unit(clock.get('held_count',0),8),
        unit(len(str(state.get('memory',''))),2000),float(bool(meta.get('context_recovery'))),
        unit(clock.get('internal_elapsed_s',0),30),float(bool(state.get('returned_results')))]
    if not all(math.isfinite(v) for v in aux):raise ValueError('nonfinite public value features')
    role=meta.get('agent_role','main')
    if role not in ROLES:raise ValueError('unknown value role')
    return aux,ROLES.index(role)


def make_head(hidden,kind):
    import torch
    from torch import nn
    class ValueHead(nn.Module):
        def __init__(self):
            super().__init__();size=hidden+AUX_SIZE+len(ROLES)
            self.norm=nn.LayerNorm(hidden)
            self.net=nn.Linear(size,1) if kind=='linear' else nn.Sequential(nn.Linear(size,512),nn.SiLU(),nn.Linear(512,128),nn.SiLU(),nn.Linear(128,1))
            last=self.net if kind=='linear' else self.net[-1]
            nn.init.zeros_(last.weight);nn.init.zeros_(last.bias)
        def forward(self,h,aux,role):
            r=torch.nn.functional.one_hot(role,num_classes=len(ROLES)).to(h.dtype)
            return self.net(torch.cat([self.norm(h),aux,r],-1)).squeeze(-1)
    if kind not in {'linear','mlp'}:raise ValueError('unknown value head')
    return ValueHead()


class ValueRuntime:
    def __init__(self,policy,*,lr=1e-4,mc_only=False):
        import torch
        self.policy=policy;self.active=None;self.vector=None;self.probe=None;self.mc_only=mc_only
        self.hidden=policy.model.config.text_config.hidden_size
        self.heads={k:make_head(self.hidden,k).to(policy.model.device) for k in ['linear','mlp']}
        self.optimizers={k:torch.optim.AdamW(h.parameters(),lr=lr) for k,h in self.heads.items()}
        base=policy.model.get_base_model()
        self.handle=base.model.language_model.norm.register_forward_hook(self._hook)
        self.original_complete=policy.complete;policy.complete=self.complete

    def _hook(self,module,args,output):
        if self.active is None or self.vector is not None:return
        position=self.active
        if output.ndim!=3:raise ValueError('unexpected decoder normalization shape')
        index=output.shape[1]-1 if position=='prefill' else position
        if not 0<=index<output.shape[1]:raise ValueError('value position outside causal prefix')
        self.vector=output[0,index].detach().float().cpu().clone()

    @contextmanager
    def capture(self,position):
        if self.active is not None:raise ValueError('nested value capture')
        self.active=position;self.vector=None
        try:yield
        finally:self.active=None

    def predict(self,h,aux,role):
        import torch
        device=self.policy.model.device
        # clone outside inference_mode: saved inference tensors must never be
        # passed into a trainable head's autograd graph without a normal copy.
        x=h.to(device).clone().unsqueeze(0)
        a=torch.tensor([aux],device=device);r=torch.tensor([role],device=device)
        with torch.no_grad():return {k:float(v(x,a,r)[0]) for k,v in self.heads.items()}

    def complete(self,request):
        if self.mc_only:
            # MC needs the native call boundaries, not value predictions/features.
            before=self.probe() if self.probe else None
            response=self.original_complete(request)
            sample=self.policy.samples[-1]
            sample.old_values={'linear':0.,'mlp':0.}
            sample.value_start=copy.deepcopy(before)
            sample.value_end=copy.deepcopy(self.probe() if self.probe else None)
            return response
        aux,role=public_features(request);before=self.probe() if self.probe else None;start=time.monotonic()
        with self.capture('prefill'):response=self.original_complete(request)
        if self.vector is None:raise ValueError('value prefill hook did not run')
        sample=self.policy.samples[-1];after=self.probe() if self.probe else None
        sample.value_feature=self.vector.clone();sample.value_aux=aux;sample.value_role=role
        sample.old_values=self.predict(sample.value_feature,aux,role)
        sample.value_start=copy.deepcopy(before);sample.value_end=copy.deepcopy(after)
        sample.value_metadata=copy.deepcopy(request.get('metadata',{}).get('critic_state',{}))
        self.policy.calls[-1]['value_capture']={'role':role,'public_aux':aux,'old_values':sample.old_values,
            'start':before,'end':after,'generation_wall_s':time.monotonic()-start,
            'prefix_only':True,'future_response_in_features':False,'hidden_sha256':hashlib.sha256(sample.value_feature.numpy().tobytes()).hexdigest()}
        return response

    def fit(self,records,*,epochs=5,seed=0):
        import torch
        import random
        episodes=sorted({r['episode'] for r in records});random.Random(seed).shuffle(episodes)
        held=set(episodes[:max(1,len(episodes)//4)]) if len(episodes)>=4 else set()
        train=[r for r in records if r['episode'] not in held];validation=[r for r in records if r['episode'] in held]
        reports={};device=self.policy.model.device
        def batch(rows,target='mc_return'):
            return (torch.stack([r['sample'].value_feature for r in rows]).to(device).clone(),
                torch.tensor([r['sample'].value_aux for r in rows],device=device),
                torch.tensor([r['sample'].value_role for r in rows],device=device),
                torch.tensor([r[target] for r in rows],device=device))
        def evaluate(head,rows,target='mc_return'):
            if not rows:return {'rows':0,'mse':None,'explained_variance':None}
            with torch.no_grad():
                h,a,r,y=batch(rows,target);pred=head(h,a,r);error=(y-pred)
                variance=float(y.var(unbiased=False));ev=1-float(error.var(unbiased=False))/variance if variance>1e-8 else None
                return {'rows':len(rows),'mse':float(error.square().mean()),'explained_variance':ev}
        for kind,head in self.heads.items():
            target=getattr(self,'target_keys',{}).get(kind,'cost_return' if kind=='cost' else 'mc_return')
            old=evaluate(head,validation,target);losses=[]
            for epoch in range(epochs):
                order=list(train);random.Random(seed+epoch).shuffle(order)
                for offset in range(0,len(order),64):
                    rows=order[offset:offset+64]
                    if not rows:continue
                    h,a,r,y=batch(rows,target);loss=(head(h,a,r)-y).square().mean()
                    if not torch.isfinite(loss):raise FloatingPointError('value loss is not finite')
                    opt=self.optimizers[kind];opt.zero_grad(set_to_none=True);loss.backward()
                    torch.nn.utils.clip_grad_norm_(head.parameters(),1,error_if_nonfinite=True);opt.step();losses.append(float(loss.detach()))
            reports[kind]={'before':old,'after':evaluate(head,validation,target),'train_mse':sum(losses)/max(1,len(losses)),
                'heldout_episodes':sorted(held),'backbone_value_gradient':False,'target':target}
        return reports

    def state(self):
        return {'heads':{k:h.state_dict() for k,h in self.heads.items()},
            'optimizers':{k:o.state_dict() for k,o in self.optimizers.items()},'hidden':self.hidden,'aux_size':AUX_SIZE}
