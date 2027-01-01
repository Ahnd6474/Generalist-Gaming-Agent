"""Game-stratified critic validation, immutable per-round gates and MC fallback."""
import copy,hashlib,math,random
from collections import Counter,defaultdict
from call_value import ValueRuntime,make_head


def check_quality(target,pred,spec,*,train_episodes,validation_episodes):
    if len(target)!=len(pred) or not target: return {'allowed':False,'reason':'no validation rows'}
    mse=sum((p-y)**2 for p,y in zip(pred,target))/len(target);zero=sum(y*y for y in target)/len(target)
    finite=all(math.isfinite(v) for v in target+pred)
    enough=train_episodes>=spec['min_train_episodes'] and validation_episodes>=spec['min_validation_episodes'] and len(target)>=spec['min_validation_calls']
    allowed=finite and enough and zero>1e-10 and mse<=zero*spec['max_zero_mse_ratio']
    return {'allowed':bool(allowed),'mse':mse,'zero_mse':zero,'ratio':mse/zero if zero>1e-10 else None,
        'train_episodes':train_episodes,'validation_episodes':validation_episodes,'calls':len(target),
        'reason':'passed' if allowed else 'insufficient validation' if not enough else 'not better than zero predictor'}


class QualityValueRuntime(ValueRuntime):
    def __init__(self,policy,cfg):
        import torch
        super().__init__(policy,lr=cfg['critic_learning_rate'],mc_only=False)
        self.cfg=cfg;self.version=0;self.collection_game=None;self.quality={}
        self.heads['cost']=make_head(self.hidden,'linear').to(policy.model.device)
        self.optimizers['cost']=torch.optim.AdamW(self.heads['cost'].parameters(),lr=cfg['critic_learning_rate'])
        self.target_keys={'linear':'mc_return','mlp':'mc_return','cost':'cost_return'}

    def predict(self,h,aux,role):
        raw=super().predict(h,aux,role)
        if not all(math.isfinite(v) for v in raw.values()):raise ValueError('nonfinite critic prediction')
        gate=self.quality.get(self.collection_game,{})
        allowed=lambda k:bool(gate.get(k,{}).get('allowed'))
        cap=self.cfg['outcome_cost_reward']['cost_cap']
        return {'linear':max(-.2,min(1.,raw['linear'])) if allowed('linear') else 0.,
            'mlp':max(0.,min(1.,raw['mlp'])) if allowed('mlp') else 0.,
            'cost':max(0.,min(cap,raw['cost'])) if allowed('cost') else 0.,
            'raw_linear':raw['linear'],'raw_mlp':raw['mlp'],'raw_cost':raw['cost'],
            'task_allowed':allowed('linear'),'potential_allowed':allowed('mlp'),'cost_allowed':allowed('cost'),
            'version':self.version}

    def fit(self,records,*,epochs=5,seed=0):
        import torch
        groups=defaultdict(lambda:defaultdict(list))
        # Repeated trajectories of one seed must not leak across this split.
        for r in records:groups[r['game']][r.get('seed',r['episode'])].append(r)
        train=[];validation=[];splits={}
        for game,eps in sorted(groups.items()):
            names=sorted(eps)
            # Stable across rounds: a validation seed never becomes training
            # merely because the actor version or episode sampling order changed.
            held={name for name in names if int(hashlib.sha256(f'{game}:{name}:{self.cfg["critic_quality"].get("split_seed",9969000)}'.encode()).hexdigest(),16)%3==0}
            splits[game]={'train':sorted(set(names)-held),'validation':sorted(held),'unit':'distinct seed groups'}
            for name,rows in eps.items():(validation if name in held else train).extend(rows)
        device=self.policy.model.device;spec=self.cfg['critic_quality'];counts=Counter(r['game'] for r in train)
        def batch(rows,target):
            h=torch.stack([r['sample'].value_feature for r in rows]).to(device).clone()
            a=torch.tensor([r['sample'].value_aux for r in rows],device=device)
            role=torch.tensor([r['sample'].value_role for r in rows],device=device)
            y=torch.tensor([r[target] for r in rows],device=device)
            return h,a,role,y
        def evaluate(head,rows,target,kind):
            values=defaultdict(lambda:[[],[]])
            for start in range(0,len(rows),128):
                rs=rows[start:start+128];h,a,role,y=batch(rs,target)
                with torch.no_grad():p=head(h,a,role)
                p=p.clamp(0,self.cfg['outcome_cost_reward']['cost_cap']) if kind=='cost' else p.clamp(-.2,1)
                for r,yy,pp in zip(rs,y.cpu().tolist(),p.cpu().tolist()):
                    values[r['game']][0].append(yy);values[r['game']][1].append(pp)
            scores={g:check_quality(y,p,spec,train_episodes=len(splits[g]['train']),validation_episodes=len(splits[g]['validation'])) for g,(y,p) in values.items()}
            macro=sum(v['mse'] for v in scores.values())/max(1,len(scores))
            return macro,scores
        reports={};self.quality={g:{} for g in groups}
        for kind,head in self.heads.items():
            target=self.target_keys[kind];before,old_scores=evaluate(head,validation,target,kind)
            best=before;best_state=copy.deepcopy(head.state_dict());best_opt=copy.deepcopy(self.optimizers[kind].state_dict());chosen=0;losses=[]
            for epoch in range(epochs):
                order=list(train);random.Random(seed+epoch).shuffle(order)
                for start in range(0,len(order),64):
                    rs=order[start:start+64];h,a,role,y=batch(rs,target);p=head(h,a,role)
                    # Each game's total regression mass is equal; never let long games dominate.
                    weights=torch.tensor([1/counts[r['game']] for r in rs],device=device)
                    loss=((p-y).square()*weights).sum()/weights.sum()
                    if not torch.isfinite(loss):raise FloatingPointError('critic MSE is nonfinite')
                    opt=self.optimizers[kind];opt.zero_grad(set_to_none=True);loss.backward()
                    torch.nn.utils.clip_grad_norm_(head.parameters(),.5,error_if_nonfinite=True);opt.step();losses.append(float(loss.detach()))
                macro,_=evaluate(head,validation,target,kind)
                if macro<best:
                    best=macro;chosen=epoch+1;best_state=copy.deepcopy(head.state_dict());best_opt=copy.deepcopy(self.optimizers[kind].state_dict())
            head.load_state_dict(best_state);self.optimizers[kind].load_state_dict(best_opt)
            _,scores=evaluate(head,validation,target,kind)
            for g in groups:self.quality[g][kind]=scores.get(g,{'allowed':False,'reason':'no validation rows'})
            reports[kind]={'target':target,'macro_mse_before':before,'macro_mse_after':best,'best_epoch':chosen,
                'mean_train_mse':sum(losses)/max(1,len(losses)),'games':scores,'before_games':old_scores,
                'split_by_game':splits,'backbone_value_gradient':False}
        self.version+=1
        reports['gate_summary']={'version':self.version,'allowed':{k:[g for g,v in self.quality.items() if v[k]['allowed']] for k in self.heads},
            'fallback':'zero raw task/cost baseline and zero Phi for rejected heads','minimums':spec}
        return reports

    def state(self):
        return {**super().state(),'quality':self.quality,'version':self.version,'target_keys':self.target_keys}

    def load_state(self,state):
        for k,head in self.heads.items():head.load_state_dict(state['heads'][k]);self.optimizers[k].load_state_dict(state['optimizers'][k])
        self.quality=copy.deepcopy(state['quality']);self.version=state['version']
