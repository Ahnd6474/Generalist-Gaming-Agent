"""Versioned reward ordering, raw/shaped baseline identity and per-game costs."""
import copy,math
from collections import Counter,defaultdict
from outcome_cost_reward import records_for_episode as legacy_records,validate as legacy_validate
from call_advantage import gae

VERSION='task-cost-state-value-v2'


def validate(spec):
    if spec.get('version')!=VERSION:raise ValueError('guarded reward version required')
    old={k:v for k,v in spec.items() if k!='tower_damage_scale'}
    old.update(version='task-cost-state-value-v1',start_failure=.02);legacy_validate(old)
    if not 0<spec['tower_damage_scale']<=1:raise ValueError('invalid Tower auxiliary damage scale')
    # Tower task penalties are bounded by .05; costs by cap * max multiplier.
    worst_started=.10+spec['cost_cap']*spec['dual_max']-spec['start_bonus']
    if not worst_started<spec['start_failure']<=.2:raise ValueError('non-start must rank below zero-kill failed play including maximum waste cost')


def records_for_episode(samples,points,rows,game,scoring,cfg,episode):
    spec=cfg['outcome_cost_reward'];validate(spec)
    old=copy.deepcopy(cfg);old['outcome_cost_reward']={k:v for k,v in spec.items() if k!='tower_damage_scale'}
    old['outcome_cost_reward'].update(version='task-cost-state-value-v1',start_failure=.02)
    records,ledger=legacy_records(samples,points,rows,game,scoring,old,episode)
    if game=='general_tower_v2':
        for event in ledger['events']:
            previous=event['components']['damage'];event['components']['damage']=previous*spec['tower_damage_scale']
            event['reward']+=event['components']['damage']-previous
        ledger['total']=sum(e['reward'] for e in ledger['events'])
    life=ledger.get('bounded_lifecycle',{})
    if life.get('start_point') is None and life:
        life['reward']=-spec['start_failure']
    events={e['point']:e['reward'] for e in ledger['events']}
    if life:
        point=life['start_point'] if life['start_point'] is not None else len(points)-1
        events[point]=events.get(point,0)+life['reward']
    starts=[s.value_start['point'] for s in samples];rewards=[0.]*len(samples);repairs=[]
    by_id={c['sample_id']:row for row in rows for c in row.get('calls',[])}
    for point,reward in events.items():
        if not reward:continue
        target=next((i for i in range(len(samples)) if starts[i]<point<=(starts[i+1] if i+1<len(starts) else len(points)-1)),None)
        if target is None:raise ValueError('event outside call boundaries')
        if not by_id[samples[target].id].get('execution',{}).get('ok'):
            previous=next((i for i in reversed(range(target)) if by_id[samples[i].id].get('execution',{}).get('ok')),None)
            if previous is not None:
                repairs.append({'point':point,'from':samples[target].id,'to':samples[previous].id,'reward':reward})
                target=previous
        rewards[target]+=reward
    ledger['terminal_credit_repairs']=repairs
    if abs(sum(rewards)-sum(events.values()))>1e-7:raise ValueError('reward outside call timeline')
    durations=[r['duration_s'] for r in records];gamma=cfg['gamma_per_second'];alpha=spec['potential_alpha']
    raw=gae(rewards,[0.]*len(records),durations,gamma=gamma,lam=1.)
    phi=[r['potential'] for r in records]
    f=[alpha*(gamma**d*(phi[i+1] if i+1<len(phi) else 0)-phi[i]) for i,d in enumerate(durations)]
    shaped=gae([r+x for r,x in zip(rewards,f)],[0.]*len(records),durations,gamma=gamma,lam=1.)
    for i,r in enumerate(records):
        v=samples[i].old_values;baseline=v['linear']-alpha*phi[i]
        if v.get('version',0)!=cfg.get('potential_version',0):raise ValueError('critic/Phi reward version mismatch')
        if abs(shaped[i]-(raw[i]-alpha*phi[i]))>1e-7:raise ValueError('potential did not telescope')
        r.update(mc_return=raw[i],shaped_return=shaped[i],task_immediate=rewards[i],immediate_reward=rewards[i],
            raw_task_value_old=v['linear'],task_value_old=baseline,potential_immediate=f[i],
            raw_potential_value_old=v.get('raw_mlp',v['mlp']),
            critic_version=v.get('version',0),critic_task_allowed=v.get('task_allowed',False),
            critic_potential_allowed=v.get('potential_allowed',False),critic_cost_allowed=v.get('cost_allowed',False),
            return_scope='future team task/cost MC; synchronized shaped baseline; not causal marginal credit')
    ledger['potential'].update(source='quality-gated raw-task MLP; exact raw-V minus alpha-Phi baseline transform',
        baseline_synchronized=True,baseline_version=cfg.get('potential_version',0),
        complete_mc_actor_equivalent_to_raw=True)
    ledger['reward_order']={'non_start':-spec['start_failure'],'worst_zero_kill_started_with_max_cost':
        spec['start_bonus']-.05*spec['tower_damage_scale']-spec['cost_cap']*spec['dual_max'],
        'tower_damage_cap':.05*spec['tower_damage_scale'],'version':VERSION}
    return records,ledger


def advantages(records,cfg):
    groups=defaultdict(list)
    for row in records:
        if not row['eligible']:continue
        r=dict(row);lam=cfg['cost_multipliers'][r['game']]
        r['task_advantage']=r['shaped_return']-r['task_value_old']
        expected=r['mc_return']-r['raw_task_value_old']
        if abs(r['task_advantage']-expected)>1e-7:raise ValueError('Phi/baseline version mismatch')
        r['cost_advantage']=r['cost_return']-r['cost_value_old']
        r['advantage']=r['task_advantage']-lam*r['cost_advantage'];r['cost_multiplier']=lam
        if not math.isfinite(r['advantage']):raise ValueError('nonfinite guarded advantage')
        groups[r['game']].append(r)
    result=[]
    for game,rs in groups.items():
        mean=sum(r['advantage'] for r in rs)/len(rs)
        scale=max(.05,math.sqrt(sum((r['advantage']-mean)**2 for r in rs)/len(rs)))
        episodes=Counter(r['episode'] for r in rs)
        for r in rs:
            r['advantage']=max(-5.,min(5.,r['advantage']/scale))
            r['weight']=1/(len(groups)*len(episodes)*episodes[r['episode']]);result.append(r)
    return result


def update_dual(records,cfg):
    episodes={}
    for r in records:episodes.setdefault((r['game'],r['episode']),r['cost_return'])
    games=defaultdict(list)
    for (g,ep),cost in episodes.items():games[g].append(cost)
    spec=cfg['outcome_cost_reward'];reports={}
    for g,values in games.items():
        old=cfg['cost_multipliers'][g];mean=sum(values)/len(values)
        new=max(0.,min(spec['dual_max'],old+spec['dual_lr']*(mean-spec['cost_budget'])))
        cfg['cost_multipliers'][g]=new;reports[g]={'previous':old,'next':new,'mean_cost':mean,'budget':spec['cost_budget']}
    return {'per_game':reports,'next_by_game':dict(cfg['cost_multipliers']),'rule':'per-game projected dual; other games cannot hide Tower waste'}


def progress(rows,game,ledger):
    readings=[r['reading_after'] for r in rows];details=[r.get('details',{}) for r in readings]
    if game=='general_tower_v2':
        from tower_wave_data import mechanical_event
        placements=sum(bool((mechanical_event(r['reading_before'],r['reading_after']) or {}).get('kind')=='placement') for r in rows)
        kills=max((d.get('kill_points',0) for d in details),default=0)
        alive=bool(details and details[-1].get('lives',0)>0)
        resets={d.get('tower_audit',{}).get('reset_serial') for d in details if 'tower_audit' in d}
        return {'verified':placements>0 and kills>0 and alive and len(resets)==1,
            'placements':placements,'kill_points':kills,'alive':alive,'reset_count':len(resets),
            'scope':'partial progress: actual placement -> wave -> kills; not a full-game win'}
    if game=='general_target_v1':
        hits=max((d.get('hits',0) for d in details),default=0)
        return {'verified':hits>0,'hits':hits,'scope':'native hit verified; no oracle input/coordinate rewrite'}
    return {'verified':ledger['score_total']>0,'native_score_gain':ledger['score_total'],'scope':'native progress, not necessarily a win'}


def success_gate(metrics,cfg):
    report={}
    for game,minimum in cfg['success_collection']['minimum_per_round'].items():
        seeds={m['seed'] for m in metrics if m['game']==game and m.get('training_progress',{}).get('verified')}
        report[game]={'successful_seeds':sorted(seeds),'required':minimum,'passed':len(seeds)>=minimum}
    return {'passed':all(v['passed'] for v in report.values()),'games':report,
        'all_failed_trials_retained':True,'selection':'fixed trials, no success-only PPO filtering'}
