"""Seed replay only: re-collect fresh on-policy calls, never replay old actions."""
import copy,math,random
from collections import defaultdict

VERSION='per-game-value-error-staleness-v1'


def initial(cfg):
    spec=cfg['level_replay']
    if spec['version']=='ranked-seen-success-replay-v2':
        from balanced_level_replay import initial as guarded
        return guarded(cfg)
    if spec['version']!=VERSION or not 0<spec['fresh_probability']<=1 or not 0<=spec['staleness_mix']<=1:
        raise ValueError('invalid level replay contract')
    excluded=set(cfg.get('repair_eval_seeds',[])+cfg.get('eval_seeds',[])+[cfg['sequential_eval_seed']])
    bank={g:{} for g in cfg['train_games']}
    for g,seeds in spec['initial_levels'].items():
        if g not in bank:raise ValueError('unknown game in replay bank')
        for seed in seeds:
            if type(seed) is not int or seed in excluded:raise ValueError('evaluation/invalid seed in replay bank')
            bank[g][str(seed)]={'priority':1.,'last_round':-1,'visits':0}
    return {'version':VERSION,'games':bank}


def plan(cases,cfg,state,round_index):
    """First pass always fresh. Later passes mix priority and staleness replay."""
    if state['version']=='ranked-seen-success-replay-v2':
        from balanced_level_replay import plan as guarded
        return guarded(cases,cfg,state,round_index)
    seen=set();result=[];spec=cfg['level_replay'];excluded=set(cfg.get('repair_eval_seeds',[])+cfg.get('eval_seeds',[])+[cfg['sequential_eval_seed']])
    for index,case in enumerate(cases):
        c=dict(case);g=c['game'];rng=random.Random(cfg['sampling_seed']+round_index*100003+index)
        levels=state['games'][g]
        c['level_source']='fresh'
        if g in seen and levels and rng.random()>=spec['fresh_probability']:
            keys=sorted(k for k in levels if int(k) not in excluded and int(k)!=c['seed'])
            if keys:
                ps=[max(1e-6,levels[k]['priority']) for k in keys]
                ages=[max(1,round_index-levels[k]['last_round']) for k in keys]
                mix=spec['staleness_mix'];p=sum(ps);a=sum(ages)
                weights=[(1-mix)*v/p+mix*t/a for v,t in zip(ps,ages)]
                c['seed']=int(rng.choices(keys,weights=weights,k=1)[0]);c['level_source']='replay'
        if c['seed'] in excluded:raise ValueError('training plan overlaps evaluation seed')
        result.append(c);seen.add(g)
    return result


def observe(state,records,metrics,round_index):
    """Update only for the next collection round, after a committed update."""
    if state['version']=='ranked-seen-success-replay-v2':
        from balanced_level_replay import observe as guarded
        return guarded(state,records,metrics,round_index)
    result=copy.deepcopy(state);groups=defaultdict(list)
    for r in records:
        if r['eligible']:
            raw=r.get('raw_task_value_old',r['sample'].old_values['mlp'])
            groups[(r['game'],r['episode'])].append(abs(r['mc_return']-raw))
    report=[]
    for m in metrics:
        g=m['game'];ep=m.get('label');errors=groups.get((g,ep),[])
        # The collector attaches the exact case label. No score-only priority.
        if not errors:continue
        score=sum(errors)/len(errors)
        if not math.isfinite(score):raise ValueError('nonfinite replay priority')
        old=result['games'][g].get(str(m['seed']),{'visits':0})
        result['games'][g][str(m['seed'])]={'priority':max(1e-6,score),'last_round':round_index,'visits':old['visits']+1}
        report.append({'game':g,'seed':m['seed'],'mean_abs_task_value_error':score,'calls':len(errors)})
    return result,{'version':VERSION,'levels_updated':len(report),'levels':report,'old_actions_reused':False}
