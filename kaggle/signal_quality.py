"""Frozen historical scales and CPU public-state baselines for factual PPO.

No current-batch centering, success filtering, extra backbone inference, or GAE.
Learned state is only advanced after a successful round and used next round.
"""
import copy,hashlib,math
from collections import Counter,defaultdict

VERSION='historical-public-signal-v1'
DEFAULT={'version':VERSION,'max_amplification':4.,'scale_ema':.9,'ridge':.1,
    'min_train_seeds':2,'min_validation_seeds':2,'min_validation_calls':12,
    'max_zero_mse_ratio':.9,'baseline_min':-.2,'baseline_max':1.,'fold_seed':77101,
    'history_seeds_per_game':8,'history_calls_per_seed':64}


def spec(cfg):
    s={**DEFAULT,**cfg.get('signal_quality',{})}
    if s['version']!=VERSION or not 1<=s['max_amplification']<=4 or not 0<=s['scale_ema']<1 or s['ridge']<=0:raise ValueError('invalid signal quality settings')
    if s['min_train_seeds']<2 or s['min_validation_seeds']<2 or s['min_validation_calls']<12 or not 0<s['max_zero_mse_ratio']<1:raise ValueError('independent baseline validation required')
    if type(s['history_seeds_per_game']) is not int or not 4<=s['history_seeds_per_game']<=16 or type(s['history_calls_per_seed']) is not int or not 12<=s['history_calls_per_seed']<=128:raise ValueError('bounded public regression history required')
    return s


def seed_key(row):return row['game'],str(row.get('seed',row['episode']))


def public(row):
    sample=row.get('sample')
    aux=row.get('public_aux') if sample is None else sample.value_aux
    role=row.get('public_role') if sample is None else sample.value_role
    if aux is None or len(aux)!=12 or type(role) is not int or not 0<=role<5:raise ValueError('pre-action public state missing')
    aux=[float(x) for x in aux]
    if not all(math.isfinite(x) and 0<=x<=1 for x in aux):raise ValueError('invalid pre-action public state')
    return aux,role


def features(rows,games):
    import numpy as np
    indices={g:i for i,g in enumerate(games)};x=np.zeros((len(rows),18+2*len(games)),dtype=np.float64)
    for i,r in enumerate(rows):
        aux,role=public(r);x[i,0]=1.;x[i,1:13]=aux;x[i,13+role]=1.
        if r['game'] in indices:
            g=indices[r['game']];x[i,18+g]=1.;x[i,18+len(games)+g]=aux[1]
    return x


def episode_weights(rows):
    games=defaultdict(lambda:defaultdict(list))
    for i,r in enumerate(rows):games[r['game']][r['episode']].append(i)
    import numpy as np
    weights=np.zeros(len(rows))
    for eps in games.values():
        for indices in eps.values():weights[indices]=1/(len(games)*len(eps)*len(indices))
    return weights


def ridge_fit(rows,games,s):
    import numpy as np
    x=features(rows,games);y=np.array([r['mc_return'] for r in rows]);w=episode_weights(rows)
    gram=x.T@(x*w[:,None]);gram+=np.eye(x.shape[1])*s['ridge']
    coefficients=np.linalg.solve(gram,x.T@(w*y))
    if not np.isfinite(coefficients).all():raise FloatingPointError('nonfinite CPU ridge baseline')
    return coefficients


def fold_map(rows,s):
    groups=defaultdict(set)
    for r in rows:groups[r['game']].add(seed_key(r)[1])
    result={}
    for game,seeds in groups.items():
        ordered=sorted(seeds,key=lambda k:hashlib.sha256(f'{game}:{k}:{s["fold_seed"]}'.encode()).hexdigest())
        result.update({(game,k):i%2 for i,k in enumerate(ordered)})
    return result


def fit_public_baseline(rows,s,*,policies=()):
    """Past data only. Validation predictions never see the same game/seed."""
    import numpy as np
    rows=[r for r in rows if r['eligible']];games=sorted({r['game'] for r in rows});folds=fold_map(rows,s)
    if not rows:return {'games':[],'coefficients':[],'quality':{},'fit_policies':list(policies),'fit_episodes':[]}
    predictions=np.zeros(len(rows));split_counts=defaultdict(list)
    for held in [0,1]:
        train=[r for r in rows if folds[seed_key(r)]!=held];indices=[i for i,r in enumerate(rows) if folds[seed_key(r)]==held]
        if not train or not indices:continue
        coefficient=ridge_fit(train,games,s)
        predictions[indices]=np.clip(features([rows[i] for i in indices],games)@coefficient,s['baseline_min'],s['baseline_max'])
        for g in games:
            split_counts[g].append(len({seed_key(r) for r in train if r['game']==g}))
    quality={}
    for game in games:
        indices=[i for i,r in enumerate(rows) if r['game']==game];target=np.array([rows[i]['mc_return'] for i in indices])
        part=[rows[i] for i in indices];w=episode_weights(part);w/=w.sum()
        mse=float(w@((predictions[indices]-target)**2));zero=float(w@(target**2))
        n=len({seed_key(r) for r in part});train=min(split_counts[game],default=0)
        enough=train>=s['min_train_seeds'] and n>=s['min_validation_seeds'] and len(indices)>=s['min_validation_calls']
        quality[game]={'allowed':bool(enough and zero>1e-10 and mse<=zero*s['max_zero_mse_ratio']),
            'oof_mse':mse,'zero_mse':zero,'mse_ratio':mse/zero if zero>1e-10 else None,
            'min_fold_train_seeds':train,'validation_seeds':n,'validation_calls':len(indices),
            'folds_disjoint_by_game_and_seed':True,'reason':'insufficient seed validation' if not enough else 'out-of-seed comparison to zero'}
    return {'games':games,'coefficients':ridge_fit(rows,games,s).tolist(),'quality':quality,
        'fit_policies':sorted(set(policies)),'fit_episodes':sorted({r['episode'] for r in rows}),
        'features':'pre-action12 public variables,role,game offset and game*time; no actions, hidden/native state or future outcome',
        'oof_predictions':predictions.tolist()}


def public_predictions(rows,state,s):
    import numpy as np
    model=state.get('baseline',{});result=np.zeros(len(rows))
    if not model.get('coefficients'):return result.tolist(),['zero']*len(rows)
    prediction=np.clip(features(rows,model['games'])@np.asarray(model['coefficients']),s['baseline_min'],s['baseline_max'])
    sources=[];past=set(model['fit_episodes']);versions=set(model['fit_policies'])
    for i,r in enumerate(rows):
        sample=r.get('sample');version=r.get('policy') if sample is None else sample.version
        if version in versions and r['episode'] in past:raise ValueError('historical baseline was fitted on this actor episode')
        allowed=model['quality'].get(r['game'],{}).get('allowed',False)
        if allowed:result[i]=prediction[i]
        sources.append('historical-public-ridge' if allowed else 'zero')
    return result.tolist(),sources


def weighted_spread(rows):
    import numpy as np
    w=episode_weights(rows);w/=w.sum();a=np.asarray([r['signal_raw_advantage'] for r in rows]);mean=float(w@a)
    return math.sqrt(float(w@((a-mean)**2)))


def prepare(records,cfg):
    s=spec(cfg);state=cfg.get('signal_quality_state',{});rows=[dict(r) for r in records if r['eligible']]
    predictions,sources=public_predictions(rows,state,s);groups=defaultdict(list)
    for r,p,source in zip(rows,predictions,sources):
        # A validated frozen neural head takes precedence over the cheap fallback.
        baseline=r['raw_task_value_old'] if r.get('critic_task_allowed') else p
        if r.get('critic_task_allowed'):source='frozen-neural-value'
        alpha=cfg['outcome_cost_reward']['potential_alpha']
        shaped_baseline=baseline-alpha*r['potential']
        task=r['shaped_return']-shaped_baseline
        if abs(task-(r['mc_return']-baseline))>1e-7:raise ValueError('signal baseline/Phi mismatch')
        cost=r['cost_return']-r['cost_value_old'];lam=cfg['cost_multipliers'][r['game']]
        if cfg.get('credit_assignment'):
            if 'actor_task_return' not in r or 'actor_own_cost' not in r:raise ValueError('verified actor credit missing')
            if r['actor_credit_scope'] in {'verified-read-local','memory-pair-local'}:
                task=r['actor_task_return'];baseline=0.;source=r['actor_credit_scope']+'-zero-baseline'
            else:task=r['actor_task_return']-baseline
            cost=r['actor_own_cost']  # no future-cost baseline on a local objective
        raw=task-lam*cost
        if not math.isfinite(raw):raise ValueError('nonfinite historical advantage')
        scale=max(1/s['max_amplification'],state.get('scales',{}).get(r['game'],1.))
        r.update(signal_raw_advantage=raw,signal_baseline=baseline,signal_baseline_source=source,
            signal_scale=scale,signal_version=state.get('version',0),task_advantage=task,cost_advantage=cost,
            cost_multiplier=lam,advantage=max(-5.,min(5.,raw/scale)))
        groups[r['game']].append(r)
    for rs in groups.values():
        counts=Counter(r['episode'] for r in rs)
        for r in rs:r['weight']=1/(len(groups)*len(counts)*counts[r['episode']])
    report={'state_version':state.get('version',0),'calls':len(rows),'all_calls_retained':True,
        'max_amplification':s['max_amplification'],'no_current_batch_centering':True,
        'baseline_sources':dict(Counter(r['signal_baseline_source'] for r in rows)),
        'by_game':{g:{'scale':rs[0]['signal_scale'],'calls':len(rs),
            'raw_advantage_spread':weighted_spread(rs),'positive':sum(r['advantage']>0 for r in rs),
            'negative':sum(r['advantage']<0 for r in rs)} for g,rs in groups.items()},
        'backbone_forwards_added':0,'success_count_blocks_updates':False}
    return rows,report


def advance(records,cfg):
    """Run only after successful actor update; never alter the just-used scale."""
    s=spec(cfg);previous=cfg.get('signal_quality_state',{});rows=[r for r in records if r['eligible']]
    scales=dict(previous.get('scales',{}));groups=defaultdict(list)
    for r in rows:groups[r['game']].append(r)
    for game,rs in groups.items():
        spread=weighted_spread(rs);old=scales.get(game,spread)
        scales[game]=max(1/s['max_amplification'],s['scale_ema']*old+(1-s['scale_ema'])*spread)
    # Small public-state history only; never replay these records in actor PPO.
    history=copy.deepcopy(previous.get('history',[]))
    for r in sorted(rows,key=lambda r:r.get('sample_id',0) if r.get('sample') is None else r['sample'].id):
        aux,role=public(r);sample=r.get('sample')
        history.append({'game':r['game'],'seed':r.get('seed',r['episode']),'episode':r['episode'],
            'policy':r.get('policy') if sample is None else sample.version,'eligible':True,
            'sample_id':r.get('sample_id',0) if sample is None else sample.id,
            'public_aux':aux,'public_role':role,'mc_return':r['mc_return']})
    latest={}
    for i,r in enumerate(history):latest[seed_key(r)]=i
    allowed=set()
    for game in groups:
        keys=sorted((k for k in latest if k[0]==game),key=lambda k:latest[k])
        allowed.update(keys[-s['history_seeds_per_game']:])
    clusters=defaultdict(dict)
    for r in history:
        if seed_key(r) in allowed:clusters[seed_key(r)][(r['policy'],r['episode'],r['sample_id'])]=r
    history=[]
    for group in clusters.values():
        members=list(group.values());count=min(len(members),s['history_calls_per_seed'])
        history.extend(members[(i*len(members))//count] for i in range(count))
    versions={r['policy'] for r in history}
    baseline=fit_public_baseline(history,s,policies=versions);baseline.pop('oof_predictions',None)
    return {'version':previous.get('version',0)+1,'scales':scales,'baseline':baseline,
        'history':history,'history_is_value_regression_only':True,
        'past_records_only':True,'state_frozen_during_next_round':True}
