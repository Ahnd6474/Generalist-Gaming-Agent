"""Separate unseen exploration from rank-prioritized and success seed replay."""
import copy,random,math
from collections import defaultdict
VERSION='ranked-seen-success-replay-v2'


def initial(cfg):
    spec=cfg['level_replay'];excluded=set(cfg['eval_seeds'])
    if spec['version']!=VERSION or abs(sum(spec['mixture'].values())-1)>1e-9:raise ValueError('explicit replay mixture required')
    if min(spec['mixture'].values())<0 or not 0<=spec['staleness_mix']<=1:raise ValueError('invalid replay probabilities')
    bank={g:{} for g in cfg['train_games']}
    for g,seeds in spec['initial_levels'].items():
        for seed in seeds:
            if type(seed) is not int or seed in excluded:raise ValueError('invalid/evaluation seed in training bank')
            bank[g][str(seed)]={'priority':0.,'visits':0,'last_round':-1,'success':False}
    for e in spec.get('seed_evidence',[]):
        if e['seed'] in excluded or e['game'] not in bank or not math.isfinite(e['priority']):raise ValueError('invalid prior seed evidence')
        bank[e['game']][str(e['seed'])]={'priority':max(0.,e['priority']),'visits':1,'last_round':-1,
            'success':e['success'],'evidence_policy':e['policy']}
    return {'version':VERSION,'games':bank}


def select(levels,spec,rng,round_index):
    """Return seed and explicit conditional selection distribution for audit."""
    pools={'success':[k for k,v in levels.items() if v['visits'] and v['success']],
        'seen':[k for k,v in levels.items() if v['visits']],
        'unseen':[k for k,v in levels.items() if not v['visits']]}
    available=[p for p,ks in pools.items() if ks and spec['mixture'][p]>0]
    if not available:return None,'fresh',{}
    mass=sum(spec['mixture'][p] for p in available);distribution=defaultdict(float)
    for pool in available:
        keys=sorted(pools[pool]);weight=spec['mixture'][pool]/mass
        if pool=='unseen':values=[1/len(keys)]*len(keys)
        else:
            # Rank rather than raw error magnitude. Equal scores have equal rank.
            priorities=[levels[k]['priority'] for k in keys]
            ranks=[1+sum(v<x for v in priorities) for x in priorities]
            ages=[max(1,round_index-levels[k]['last_round']) for k in keys];mix=spec['staleness_mix']
            values=[(1-mix)*r/sum(ranks)+mix*a/sum(ages) for r,a in zip(ranks,ages)]
        for k,p in zip(keys,values):distribution[k]+=weight*p
    keys=sorted(distribution);chosen=rng.choices(keys,weights=[distribution[k] for k in keys],k=1)[0]
    kind='success' if levels[chosen]['success'] else 'seen' if levels[chosen]['visits'] else 'unseen'
    return int(chosen),kind,dict(distribution)


def plan(cases,cfg,state,round_index):
    seen=set();result=[];excluded=set(cfg['eval_seeds']);used=defaultdict(set)
    for i,case in enumerate(cases):
        c=dict(case);g=c['game'];c['level_source']='fresh'
        if g in seen:
            levels={k:v for k,v in state['games'][g].items() if int(k) not in excluded and
                (not cfg.get('unique_training_seeds_per_round') or int(k) not in used[g])}
            seed,kind,dist=select(levels,cfg['level_replay'],random.Random(cfg['sampling_seed']+round_index*100003+i),round_index)
            if seed is not None:
                c.update(seed=seed,level_source='replay',replay_pool=kind,
                    replay_seen_probability=sum(p for k,p in dist.items() if levels[k]['visits']),
                    replay_success_probability=sum(p for k,p in dist.items() if levels[k]['success']))
        if c['seed'] in excluded:raise ValueError('evaluation seed leaked into collection')
        if cfg.get('unique_training_seeds_per_round') and c['seed'] in used[g]:
            raise ValueError('repeated seed cannot replace independent training data')
        result.append(c);seen.add(g);used[g].add(c['seed'])
    # Fixed additional model trials. Their failures are also kept in the PPO buffer.
    for g,count in cfg['success_collection']['extra_episodes_per_game'].items():
        hints=cfg['success_collection'].get('cases',{}).get(g,[])
        for j in range(count):
            hint=hints[j] if j<len(hints) else {}
            seed=hint.get('seed',cfg['success_collection']['seed']+round_index*1000+cfg['train_games'].index(g)*20+j)
            if cfg.get('unique_training_seeds_per_round'):
                while seed in used[g] or seed in excluded:seed+=10000019
            if seed in excluded:raise ValueError('evaluation seed in additional trials')
            used[g].add(seed)
            result.append({'game':g,'seed':seed,'sampling_seed':hint.get('sampling_seed',cfg['success_collection']['sampling_seed']+round_index*1000+cfg['train_games'].index(g)*20+j),
                'seconds':cfg.get('train_seconds_by_game',{}).get(g,cfg['train_seconds']),
                'level_source':'success-search','trial_index':j,'all_trials_retained':True})
    return result


def observe(state,records,metrics,round_index):
    result=copy.deepcopy(state);groups=defaultdict(list)
    for r in records:
        if r['eligible']:groups[(r['game'],r['episode'])].append(abs(r['mc_return']-r['raw_task_value_old']))
    report=[]
    for m in metrics:
        rs=groups.get((m['game'],m['label']),[])
        if not rs:continue
        g=m['game'];key=str(m['seed']);old=result['games'][g].get(key,{'visits':0,'success':False})
        success=bool(m.get('training_progress',{}).get('verified'))
        result['games'][g][key]={'priority':sum(rs)/len(rs),'visits':old['visits']+1,'last_round':round_index,
            'success':success or old['success'],'latest_success':success}
        report.append({'game':g,'seed':m['seed'],'success':success,'error':sum(rs)/len(rs)})
    return result,{'version':VERSION,'levels_updated':len(report),'levels':report,'old_actions_reused':False}
