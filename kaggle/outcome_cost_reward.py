"""Actual task returns, owner-indexed waste costs and state/time baselines.

No model action is a success label merely because a tower fired meanwhile.
Potential shaping telescopes. A frozen raw-task predictor provides Phi;
a distinct baseline learns the shaped return. No improvement guarantee is made:
with exact values the optimal policy and expected policy gradient are unchanged.
"""
import json,math
from collections import Counter,defaultdict

VERSION='task-cost-state-value-v1'
READS={'find_ui','scene_snapshot','track_objects','predict_point','recall_observation','vision','crop','verify_transition'}


def validate(spec):
    keys={'version','repeat_cost','query_cost','restart_cost','cost_cap','cost_budget',
        'start_bonus','start_failure','repeat_threshold','potential_alpha','dual_lr','dual_max'}
    if set(spec)!=keys or spec['version']!=VERSION:raise ValueError('explicit outcome/cost reward contract required')
    for key in keys-{'version','repeat_threshold'}:
        v=spec[key]
        if isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) or v<0:raise ValueError('invalid coefficient: '+key)
    if type(spec['repeat_threshold']) is not int or spec['repeat_threshold']<3:raise ValueError('repeat threshold >=3')
    if spec['start_bonus']>.01 or spec['start_failure']>.03 or spec['cost_cap']>.05 or spec['cost_budget']>spec['cost_cap']:
        raise ValueError('unbounded shaping/cost coefficients')


def choice(call):
    try:return json.loads(call['response']['choices'][0]['message']['content'])
    except (KeyError,TypeError,ValueError):return {}


def owner(row):
    meta=(row.get('action') or {}).get('meta',{})
    sid=meta.get('model_action_audit',{}).get('sample_id',meta.get('origin_sample_id'))
    if sid is not None:return sid
    return next((e['sample_id'] for e in reversed(row.get('trace',{}).get('events',[])) if e.get('sample_id') is not None),None)


def costs(rows,game,spec):
    validate(spec);charges=defaultdict(float);events=[];paid=0.;last=None;streak=0;queries=set()
    def emit(sid,kind,amount,step):
        nonlocal paid
        if sid is None:return
        value=min(amount,max(0.,spec['cost_cap']-paid))
        if value:
            charges[sid]+=value;paid+=value;events.append({'sample_id':sid,'kind':kind,'cost':value,'step':step})
    for row in rows:
        for call in row.get('calls',[]):
            v=choice(call);name=v.get('name');sid=call.get('sample_id')
            if name in READS:
                obs=row.get('observation') or {};key=(obs.get('frame'),obs.get('image_sha256'),name,json.dumps(v.get('args',{}),sort_keys=True))
                if key in queries:emit(sid,'same-observation-repeat-query',spec['query_cost'],row['step'])
                queries.add(key)
        action=row.get('action') or {};name=action.get('tool');args=action.get('params',{})
        if not row.get('execution',{}).get('ok') or name not in {'click','press_key'}:
            last=None;streak=0;continue
        if (row.get('observation') or {}).get('program_left_s',0)>0:continue
        if name=='press_key' and args.get('hold_ms',0)>100:continue
        sid=owner(row);before=row.get('reading_before') or {};after=row.get('reading_after') or {}
        a=before.get('details',{});b=after.get('details',{})
        key=(name,json.dumps({k:v for k,v in args.items() if k!='hold_ms'},sort_keys=True))
        streak=streak+1 if key==last else 1;last=key
        if game=='general_memory_v1' and before.get('state')=='playing' and after.get('state')=='playing':
            if b.get('moves',0)<a.get('moves',0) or b.get('pairs',0)<a.get('pairs',0):
                emit(sid,'progress-discarding-restart',spec['restart_cost'],row['step']);continue
        if game=='general_tower_v2':
            from tower_environment import check_reading
            aa=check_reading(before);bb=check_reading(after)
            if aa['reset_serial']!=bb['reset_serial'] and a.get('wave',0)>0:
                emit(sid,'progress-discarding-restart',spec['restart_cost'],row['step']);continue
            if name=='press_key' and str(args.get('key')) in {'1','2','3'} and streak>=2:
                unchanged=(aa['tower_units']==bb['tower_units'] and a.get('wave')==b.get('wave'))
                if unchanged and aa.get('build_type') and bb.get('build_type') is None:
                    emit(sid,'selection-cancel-cycle-without-deployment',spec['repeat_cost'],row['step']);continue
                if bb.get('build_type') is not None:continue  # a real selection may lead to a placement next
        if streak<spec['repeat_threshold']:continue
        # Held movement, shooting and waits are not treated as cost by default.
        # Tower n/type-key loops are explicit discrete UI operations; other
        # movement key sequences remain exempt even without immediate score.
        if name=='press_key' and before.get('state')=='playing' and game!='general_tower_v2':continue
        if game=='asteroid_capitalist' and before.get('state')=='playing':continue
        useful=(before.get('state')!=after.get('state') or
            any(isinstance(b.get(k),(int,float)) and isinstance(a.get(k),(int,float)) and b[k]>a[k]
                for k in ['hits','pairs','moves','towers','wave']) or
            (isinstance(after.get('value'),(int,float)) and isinstance(before.get('value'),(int,float)) and after['value']>before['value'] and game!='general_tower_v2'))
        if not useful:emit(sid,'unproductive-repeat-discrete-input',spec['repeat_cost'],row['step'])
    return dict(charges),{'version':VERSION,'events':events,'total':paid,'cap':spec['cost_cap'],
        'cost_sign':'positive cost, subtracted through its own advantage','all_actions_charged':False}


def records_for_episode(samples,points,rows,game,scoring,cfg,episode):
    from call_advantage import native_ledger,gae
    spec=cfg['outcome_cost_reward'];validate(spec)
    ledger=native_ledger(points,game,scoring,{k:v for k,v in cfg.items() if k!='reward_repair'})
    charges,proof=costs(rows,game,spec)
    by_id={c['sample_id']:(r,c) for r in rows for c in r.get('calls',[])}
    starts=[]
    for s in samples:
        if not getattr(s,'value_start',None) or s.id not in by_id:raise ValueError('missing actual call/native probe')
        starts.append(s.value_start['point'])
    if starts!=sorted(starts):raise ValueError('nonmonotonic call clock')
    reward_by_point={e['point']:e['reward'] for e in ledger['events']}
    if points and points[0]['reading'].get('state') in {'menu','setup'}:
        start=next((i for i,p in enumerate(points) if p['reading'].get('state') in {'playing','terminal'} and p['reading'].get('metric_valid')),None)
        i=start if start is not None else len(points)-1
        reward_by_point[i]=reward_by_point.get(i,0)+(spec['start_bonus'] if start is not None else -spec['start_failure'])
        ledger['bounded_lifecycle']={'start_point':start,'reward':spec['start_bonus'] if start is not None else -spec['start_failure'],'paid_once':True}
    rewards=[];durations=[];cost_now=[]
    for i,s in enumerate(samples):
        end=starts[i+1] if i+1<len(starts) else len(points)-1
        rewards.append(sum(v for p,v in reward_by_point.items() if starts[i]<p<=end))
        durations.append(max(0.,points[end]['elapsed_s']-points[starts[i]]['elapsed_s']))
        cost_now.append(charges.get(s.id,0.))
    gamma=cfg.get('gamma_per_second',1.)
    task_mc=gae(rewards,[0.]*len(samples),durations,gamma=gamma,lam=1.)
    cost_mc=gae(cost_now,[0.]*len(samples),durations,gamma=gamma,lam=1.)
    phi=[max(0.,min(1.,s.old_values['mlp'])) for s in samples]
    shaping=[spec['potential_alpha']*(gamma**d*(phi[i+1] if i+1<len(phi) else 0)-phi[i]) for i,d in enumerate(durations)]
    shaped=gae([r+f for r,f in zip(rewards,shaping)],[0.]*len(samples),durations,gamma=gamma,lam=1.)
    result=[]
    for i,s in enumerate(samples):
        row,call=by_id[s.id];error=str(row.get('execution',{}).get('error',''))
        eligible=bool(row.get('execution',{}).get('ok')) and call['response']['choices'][0].get('finish_reason')=='stop'
        if error.startswith('episode-ended') or row.get('trace',{}).get('status') in {'context_blocked','fallback'}:eligible=False
        expected=task_mc[i]-spec['potential_alpha']*phi[i]
        if abs(shaped[i]-expected)>1e-6:raise ValueError('potential return failed to telescope')
        result.append({'sample':s,'game':game,'episode':episode,'eligible':eligible,
            'mc_return':task_mc[i],'shaped_return':shaped[i],'potential':phi[i],
            'task_value_old':s.old_values['linear'],'raw_task_value_old':s.old_values['mlp'],'cost_value_old':s.old_values['cost'],
            'cost_return':cost_mc[i],'cost_immediate':cost_now[i],'task_immediate':rewards[i],
            'immediate_reward':rewards[i],'duration_s':durations[i],'native_progress':ledger['score_total'],
            'experience_origin':'factual','return_scope':'same remaining-time team task return and owner-indexed cost; no start-of-other-episode baseline'})
    ledger.update(cost=proof,potential={'alpha':spec['potential_alpha'],'terminal_phi':0,'telescoping_verified':True,
        'source':'frozen raw-task MLP; separate shaped-return linear baseline',
        'nonzero_phi_calls':sum(abs(p)>1e-12 for p in phi),
        'reward_version':cfg.get('potential_version',0),
        'fixed_episode_budget_is_terminal':True},wave_boundary_resets=False)
    return result,ledger


def advantages(records,cfg):
    lam=cfg['cost_multiplier'];groups=defaultdict(list)
    for row in records:
        if row['eligible']:
            r=dict(row)
            r['task_advantage']=r['shaped_return']-r['task_value_old']
            r['cost_advantage']=r['cost_return']-r['cost_value_old']
            r['advantage']=r['task_advantage']-lam*r['cost_advantage'];r['cost_multiplier']=lam
            if not math.isfinite(r['advantage']):raise ValueError('nonfinite outcome/cost advantage')
            groups[r['game']].append(r)
    result=[]
    for game,rs in groups.items():
        mean=sum(r['advantage'] for r in rs)/len(rs)
        std=max(.05,math.sqrt(sum((r['advantage']-mean)**2 for r in rs)/len(rs)))
        episodes=Counter(r['episode'] for r in rs)
        for r in rs:
            r['advantage']=max(-5.,min(5.,r['advantage']/std)) # scale only; zero stays zero
            r['weight']=1/(len(groups)*len(episodes)*episodes[r['episode']]);result.append(r)
    return result


def update_dual(records,cfg):
    by_episode={}
    for r in records:by_episode.setdefault((r['game'],r['episode']),r['cost_return'])
    groups=defaultdict(list)
    for (g,ep),cost in by_episode.items():groups[g].append(cost)
    mean=sum(sum(v)/len(v) for v in groups.values())/max(1,len(groups));spec=cfg['outcome_cost_reward']
    previous=cfg['cost_multiplier'];new=max(0.,min(spec['dual_max'],previous+spec['dual_lr']*(mean-spec['cost_budget'])))
    cfg['cost_multiplier']=new
    return {'previous':previous,'next':new,'mean_episode_cost_equal_game_weighted':mean,'budget':spec['cost_budget'],
        'rule':'projected dual gradient; bounded, updated only after a complete all-game round','PID_implemented':False}
