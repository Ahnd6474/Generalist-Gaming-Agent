"""Single-GPU PPO-Clip. KL is diagnostic only; no fixed-reference forward/gate."""
import math
import random


class BehaviorParityError(ValueError):
    def __init__(self, report):
        self.report = report
        super().__init__('on-policy masked probability parity failed: ' + __import__('json').dumps(report))


def corrected_surrogate(logps, proximal_logps, advantage, weight, epsilon, correction):
    """Decoupled token PPO: rollout IS weight times proximal PPO clipping."""
    import torch
    ratio = (logps-proximal_logps).exp()
    return (-weight * correction * torch.minimum(
        ratio*advantage, ratio.clamp(1-epsilon, 1+epsilon)*advantage)).sum()


def prepare_rollout_correction(policy, records, cfg, *, stop=None):
    """Freeze trainer old logps separately; never overwrite sampler logps.

    Token-level truncated IS follows verl's decoupled PPO formulation. Only
    nonzero-advantage calls need forwards; all raw factual records remain intact.
    """
    import torch
    cap = cfg.get('rollout_correction_max_weight', 2.)
    if isinstance(cap, bool) or not isinstance(cap, (int,float)) or not math.isfinite(cap) or cap < 1:
        raise ValueError('finite rollout correction cap >=1 required')
    prepared = {}; count=clipped=free_count=0; gap_sum=gap_max=0.; weight_sum=0.
    for row in records:
        if abs(row['advantage']) <= 1e-12: continue
        if stop and stop(): raise InterruptedError('session boundary during proximal old scoring')
        sample = row['sample']
        with torch.no_grad():
            distribution = policy.anchor.distribution(sample, training=False)
            proximal = distribution.gather(-1,sample.tokens.to(distribution.device)[:,None]).squeeze(-1).cpu().clone()
            behavior = sample.old_logps
            if proximal.shape != behavior.shape or not torch.isfinite(proximal).all() or not torch.isfinite(behavior).all():
                raise FloatingPointError('invalid rollout/proximal probabilities')
            delta = proximal-behavior
            correction = delta.clamp(max=math.log(cap)).exp()
            free = torch.isfinite(distribution).sum(-1).cpu()>1
            count += int(free.sum()); clipped += int(((delta>math.log(cap))&free).sum())
            if free.any():
                gap_sum += float(delta[free].abs().sum());gap_max=max(gap_max,float(delta[free].abs().max()))
                weight_sum += float(correction[free].sum());free_count += int(free.sum())
            prepared[id(sample)] = (proximal,correction)
        if len(prepared)%25 == 0:
            print('CALL_PPO_PROXIMAL_SCORE',__import__('json').dumps({'scored_calls':len(prepared),'policy':policy.version}),flush=True)
    report={'mode':'decoupled_token_is','scored_calls':len(prepared),'all_calls_retained':len(records),
        'raw_rollout_logps_preserved':True,'max_importance_weight':cap,
        'importance_weight_clip_fraction':clipped/max(1,count),
        'mean_abs_rollout_trainer_logp_gap':gap_sum/max(1,free_count),'max_abs_rollout_trainer_logp_gap':gap_max,
        'mean_importance_weight':weight_sum/max(1,free_count),
        'clipping_anchor':'frozen training-backend policy; sampler gap corrected separately'}
    print('CALL_PPO_ROLLOUT_CORRECTION',__import__('json').dumps(report),flush=True)
    return prepared,report


def snapshot(policy):
    from training.joint_kl import cpu_copy
    import torch
    return {'parameters':{n:p.detach().cpu().clone() for n,p in policy.model.named_parameters() if n in policy.names},
        'optimizer':cpu_copy(policy.optimizer.state_dict()),'version':policy.version,
        'rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all()}


def restore(policy,state):
    import torch
    with torch.no_grad():
        for n,p in policy.model.named_parameters():
            if n in state['parameters']:p.copy_(state['parameters'][n].to(p.device))
    policy.optimizer.load_state_dict(state['optimizer']);policy.version=state['version']
    torch.set_rng_state(state['rng']);torch.cuda.set_rng_state_all(state['cuda_rng']);policy.reference.activate_default()


def probability_check(policy,samples,*,limit=3,stop=None):
    import torch
    reports=[]
    for sample in samples[:limit]:
        if stop and stop():raise InterruptedError('session boundary during behavior parity check')
        with torch.no_grad():
            old=policy.anchor.distribution(sample,training=False)
            selected=old.gather(-1,sample.tokens.to(old.device)[:,None]).squeeze(-1)
            error=(selected.cpu()-sample.old_logps).abs();ratio=(selected.cpu()-sample.old_logps).exp()
            free=torch.isfinite(old).sum(-1).cpu()>1
            mean,maxerr=float(error[free].mean()) if free.any() else 0.,float(error.max())
            if mean>.05 or maxerr>.5 or not torch.isfinite(ratio).all():
                position = int(error.argmax())
                report = {'sample_id': sample.id, 'role': sample.role, 'policy': sample.version,
                    'mean_logp_error': mean, 'max_logp_error': maxerr,
                    'mean_ratio': float(ratio.mean()), 'ratio_finite': bool(torch.isfinite(ratio).all()),
                    'tokens': sample.tokens.numel(), 'prefix_tokens': sample.inputs.get('input_ids', torch.empty(1,0)).shape[-1],
                    'worst_position': position, 'worst_token_id': int(sample.tokens[position]),
                    'worst_old_logp': float(sample.old_logps[position]),
                    'worst_recomputed_logp': float(selected.cpu()[position]),
                    'mean_error_limit': .05, 'max_error_limit': .5}
                # Diagnostics only: never replace the recorded rollout logps,
                # relax the parity gate or update on mismatching probabilities.
                try:
                    current = policy.log_distribution(sample, training=False)
                    measured = current.gather(-1, sample.tokens.to(current.device)[:,None]).squeeze(-1).cpu()
                    report['default_anchor_selected_max_error'] = float((measured-selected.cpu()).abs().max())
                    report['default_behavior_mean_error'] = float((measured-sample.old_logps).abs()[free].mean()) if free.any() else 0.
                    if getattr(policy.anchor, 'name', None):
                        from peft import get_peft_model_state_dict
                        default = get_peft_model_state_dict(policy.model, adapter_name='default')
                        anchor = get_peft_model_state_dict(policy.model, adapter_name=policy.anchor.name)
                        report['anchor_weights_exactly_equal'] = set(default)==set(anchor) and all(
                            torch.equal(default[k],anchor[k]) for k in default)
                except Exception as error:
                    report['diagnostic_error'] = type(error).__name__ + ': ' + str(error)
                print('CALL_PPO_PARITY_FAILURE', __import__('json').dumps(report), flush=True)
                raise BehaviorParityError(report)
            reports.append({'sample_id':sample.id,'role':sample.role,'mean_logp_error':mean,'max_logp_error':maxerr,
                'mean_ratio':float(ratio.mean()),'tokens':sample.tokens.numel()})
    return reports


def update(policy,records,cfg,*,stop=None,max_steps=None):
    import torch
    from pipeline_policy import surrogate
    from training.joint_policy import parameter_digest
    if cfg.get('kl_beta')!=0 or cfg.get('target_kl_stop') is not False:raise ValueError('user requested clipping-primary, no KL gate')
    if not records:return {'updated':False,'optimizer_steps':0,'reason':'no informative factual data'}
    all_games=cfg.get('execution_mode')=='all_game_rounds'
    if all_games and max_steps:raise ValueError('all-game PPO cannot truncate its batch by step count')
    version=policy.version;parent=parameter_digest(policy.model);saved=snapshot(policy)
    for r in records:
        s=r['sample']
        if s.version!=version or r.get('experience_origin')!='factual' or not r.get('eligible'):
            raise ValueError('stale/forced/unexecuted actor experience')
        if not s.inputs or not getattr(s,'response_schema',None) or s.old_logps is None:raise ValueError('missing exact behavior contract')
        if not math.isfinite(r['advantage']):raise ValueError('invalid call advantage')
    correction_mode=cfg.get('rollout_correction','strict_parity')
    if correction_mode not in {'strict_parity','decoupled_token_is'}:
        raise ValueError('unknown rollout probability contract')
    prepared={}
    if correction_mode=='decoupled_token_is':
        prepared,correction_report=prepare_rollout_correction(policy,records,cfg,stop=stop)
        parity=[correction_report]
    else:
        check_records=records
        if all_games:
            first={}
            for r in records:first.setdefault(r['game'],r)
            check_records=list(first.values())
        parity=probability_check(policy,[r['sample'] for r in check_records],
            limit=len(check_records) if all_games else 3,stop=stop)
    if all_games and not any(abs(r['advantage'])>1e-12 for r in records):
        return {'updated':False,'optimizer_steps':0,'reason':'all calls have zero advantage; no fabricated reward',
            'calls_retained':len(records),'probability_check':parity}
    params=[p for n,p in policy.model.named_parameters() if n in policy.names];reports=[];steps=0
    total_mass=sum(r['weight'] for r in records)
    for group in policy.optimizer.param_groups:group['lr']=cfg['learning_rate']
    try:
        for epoch in range(cfg.get('ppo_epochs',1)):
            if all_games:
                from synchronous_ppo import balanced_order
                order=balanced_order(records,cfg['sampling_seed']+version+epoch)
            else:
                order=list(records);random.Random(cfg['sampling_seed']+version+epoch).shuffle(order)
            if cfg.get('require_all_game_gradients'):
                from synchronous_ppo import full_game_batches
                batches=full_game_batches(order,cfg['train_games'],cfg['sampling_seed']+version+epoch,
                    cfg.get('effective_batches_per_epoch',4))
            else:
                size=cfg.get('minibatch_calls_per_rank',8)
                batches=[order[offset:offset+size] for offset in range(0,len(order),size)]
            for chosen in batches:
                if stop and stop():raise InterruptedError('PPO buffer rollback before deadline')
                # Preserve equal total game/episode weights over the whole epoch;
                # per-minibatch renormalization would erase those weights.
                mass=(sum(r['weight'] for r in chosen) if cfg.get('require_all_game_gradients') else total_mass*len(chosen)/len(records)
                    if all_games else sum(r['weight'] for r in chosen))
                if all_games and not any(abs(r['advantage'])>1e-12 for r in chosen):continue
                policy.optimizer.zero_grad(set_to_none=True);loss_total=kl_total=clip_total=0.;tokens=0
                probe=None
                if cfg.get('batch_diagnostics') and epoch==0 and steps==0:
                    from batch_stability import GradientProbe,key
                    chosen=sorted(chosen,key=lambda r:(*key(r),r['episode'],r['sample'].id))
                    probe=GradientProbe(params,chosen,cfg['sampling_seed']+version)
                for ri,r in enumerate(chosen):
                    if probe is not None:probe.begin(r)
                    if all_games and abs(r['advantage'])<=1e-12:continue
                    if stop and stop():raise InterruptedError('PPO buffer rollback before session boundary')
                    s=r['sample']
                    current=policy.log_distribution(s,training=True);logps=current.gather(-1,s.tokens.to(current.device)[:,None]).squeeze(-1)
                    proximal,correction=(prepared[id(s)] if correction_mode=='decoupled_token_is'
                                         else (s.old_logps,None))
                    ratio=(logps.detach().cpu()-proximal).exp()
                    if not torch.isfinite(ratio).all():raise FloatingPointError('PPO ratio is nonfinite')
                    if correction is None:
                        loss=surrogate(logps,proximal.to(logps.device),r['advantage'],r['weight']/s.tokens.numel(),cfg['clip_ratio'])/mass
                    else:
                        loss=corrected_surrogate(logps,proximal.to(logps.device),r['advantage'],
                            r['weight']/s.tokens.numel(),cfg['clip_ratio'],correction.to(logps.device))/mass
                    if not torch.isfinite(loss):raise FloatingPointError('PPO objective is nonfinite')
                    loss.backward();loss_total+=float(loss.detach())
                    # Sampled k3 diagnostic; avoid a second full old-policy
                    # forward on every gradient sample. Exact old-policy
                    # probability contract was prepared before updating: strict
                    # sampler parity or separately frozen proximal logps + IS.
                    free=proximal < -1e-7
                    logratio=logps.detach().cpu()-proximal
                    kl_total+=float((ratio-1-logratio)[free].sum())
                    clip_total+=int((((ratio<1-cfg['clip_ratio'])|(ratio>1+cfg['clip_ratio']))&free).sum());tokens+=int(free.sum())
                    del current,logps,loss
                    if cfg.get('require_all_game_gradients') and (ri+1)%25==0:
                        print('CALL_PPO_ACCUMULATE',__import__('json').dumps({'epoch':epoch,'next_step':steps+1,
                            'completed_calls':ri+1,'effective_batch_calls':len(chosen),'games':len({r['game'] for r in chosen})}),flush=True)
                diagnostic=probe.finish() if probe is not None else None
                if diagnostic is not None:
                    print('CALL_PPO_BATCH_DIAGNOSTIC',__import__('json').dumps(diagnostic),flush=True)
                del probe
                grad=float(torch.nn.utils.clip_grad_norm_(params,cfg.get('max_grad_norm',.5),error_if_nonfinite=True))
                policy.optimizer.step();steps+=1
                movement=None
                if cfg.get('signal_quality'):
                    delta=base=0.
                    for n,p in policy.model.named_parameters():
                        if n not in policy.names:continue
                        old=saved['parameters'][n].float();now=p.detach().cpu().float()
                        delta+=float((now-old).double().square().sum());base+=float(old.double().square().sum())
                    movement={'relative_lora_l2_change':math.sqrt(delta/max(base,1e-30)),
                        'lora_delta_l2':math.sqrt(delta),'post_update_probes':[],'diagnostic_only':True}
                    # Four frozen-prefix probability checks, no game/model generation.
                    for game in cfg.get('sequential_eval_games',[])[:4]:
                        r=next((r for r in chosen if r['game']==game and abs(r['advantage'])>1e-12),None)
                        if r is None:continue
                        sample=r['sample'];proximal=(prepared[id(sample)][0] if correction_mode=='decoupled_token_is' else sample.old_logps)
                        with torch.no_grad():
                            distribution=policy.log_distribution(sample,training=False)
                            post=distribution.gather(-1,sample.tokens.to(distribution.device)[:,None]).squeeze(-1).cpu()
                        free=proximal < -1e-7;difference=post-proximal
                        if not torch.isfinite(difference).all():raise FloatingPointError('invalid post-update probe')
                        movement['post_update_probes'].append({'game':game,'sample_id':sample.id,
                            'free_tokens':int(free.sum()),'mean_abs_logp_change':float(difference[free].abs().mean()) if free.any() else 0.,
                            'outside_clip_fraction':float(((difference.exp()-1).abs()[free]>cfg['clip_ratio']).float().mean()) if free.any() else 0.})
                    print('CALL_PPO_UPDATE_MOVEMENT',__import__('json').dumps(movement),flush=True)
                row={'step':steps,'epoch':epoch,'loss':loss_total,'gradient_norm':grad,'old_kl_diagnostic':kl_total/max(1,tokens),
                    'clip_fraction':clip_total/max(1,tokens),'kl_estimator':'sampled k3, free tokens',
                    'kl_used_for_stop':False,'fixed_reference_penalty':0.,'rollout_correction':correction_mode,
                    'games':sorted({r.get('game','unknown') for r in chosen}),'game_count':len({r.get('game','unknown') for r in chosen}),
                    'effective_batch_calls':len(chosen),'nonzero_advantage_game_count':len({r.get('game','unknown') for r in chosen if abs(r['advantage'])>1e-12})}
                if diagnostic is not None:row['batch_diagnostic']=diagnostic
                if movement is not None:row['update_movement']=movement
                reports.append(row);print('CALL_PPO_STEP',__import__('json').dumps(row),flush=True)
                if max_steps and steps>=max_steps:break
                # A clipping-based saturation guard, not a target-KL rejection.
                if not all_games and epoch and row['clip_fraction']>.8:break
            if max_steps and steps>=max_steps:break
            if not all_games and reports and epoch and reports[-1]['clip_fraction']>.8:break
        policy.version+=int(steps>0);policy.reference.verify()
        return {'updated':bool(steps),'optimizer_steps':steps,'policy_version':policy.version,'parent_sha256':parent,
            'new_sha256':parameter_digest(policy.model),'probability_check':parity,'steps':reports,
            'calls_retained':len(records),'epochs_completed':cfg.get('ppo_epochs',1),
            'control':'PPO-Clip; diagnostic-only KL','rollout_correction':correction_mode}
    except BaseException:
        restore(policy,saved);raise


def rehearsal(policy,records,cfg,*,stop=None):
    import torch
    if not records:return {'updates':0}
    params=[p for n,p in policy.model.named_parameters() if n in policy.names];policy.optimizer.zero_grad(set_to_none=True);loss_total=0.
    for r in records:
        if stop and stop():policy.optimizer.zero_grad(set_to_none=True);return {'updates':0,'paused':True}
        if r.get('ppo_eligible') is not False:raise ValueError('rehearsal must be explicitly outside PPO')
        s=r['sample'];d=policy.log_distribution(s,training=True)
        d=(d*policy.temperature).log_softmax(-1)
        loss=-cfg.get('rehearsal_coefficient',.05)*d.gather(-1,s.tokens.to(d.device)[:,None]).mean()/len(records)
        if not torch.isfinite(loss):raise FloatingPointError('rehearsal CE nonfinite')
        loss.backward();loss_total+=float(loss.detach());del d,loss
    torch.nn.utils.clip_grad_norm_(params,cfg.get('max_grad_norm',.5),error_if_nonfinite=True);policy.optimizer.step();policy.version+=1
    return {'updates':1,'rows':len(records),'weighted_ce':loss_total,'source':'verified success/branch correction CE; never actor importance sampling'}
