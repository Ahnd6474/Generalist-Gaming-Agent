"""Conserved native reward timeline and call-level team returns/GAE.

No synthetic maintenance actions. A child return is a state transition, never
an episode terminal. Event ownership is diagnostic; team return-to-go is not
mislabelled as the causal reward earned by an inspection call.
"""
import math


def finite(x):return isinstance(x,(int,float)) and not isinstance(x,bool) and math.isfinite(x)


def native_ledger(points,game,scoring,cfg):
    reference=cfg.get('reward_references',{}).get(game,scoring['reference']);floor=cfg.get('reward_floors',{}).get(game,scoring.get('floor',0) or 0)
    if not finite(reference) or reference<=floor:raise ValueError('invalid fixed game reward scale')
    events=[];best=0.;previous=None;used_penalty=0.;previous_metric=None
    for i,point in enumerate(points):
        if i and point['elapsed_s']<points[i-1]['elapsed_s']:raise ValueError('native reward clock moved backwards')
        reading=point['reading'];details=reading.get('details',{});metric=details.get('kill_points') if game=='general_tower_v2' else reading.get('best_value',reading.get('value'))
        if reading.get('state')=='menu' and reading.get('metric_valid') is False:metric=floor
        if metric is None:metric=floor if game=='general_tower_v2' and reading.get('state')=='menu' else reading.get('value')
        if metric is None and reading.get('state')=='menu':metric=floor
        if not finite(metric):raise ValueError('missing native reward metric: '+game)
        if game=='general_tower_v2' and 'kill_points' not in details and reading.get('state')!='menu':raise ValueError('Tower reward requires real kills')
        normalized=min(1.,max(0.,(metric-floor)/(reference-floor)))
        score=max(0.,normalized-best);best=max(best,normalized);parts={'score':score,'damage':0.,'miss':0.,'maze':0.,'wall':0.}
        if previous is not None and previous.get('state')=='playing':
            da,db=previous.get('details',{}),details
            if finite(da.get('lives')) and finite(db.get('lives')):
                parts['damage']=-min(max(0.,.05-used_penalty),max(0.,da['lives']-db['lives'])*.005)
                used_penalty+=-parts['damage']
            if game=='general_target_v1' and finite(da.get('misses')) and finite(db.get('misses')):
                parts['miss']=-min(max(0.,.05-used_penalty),max(0.,db['misses']-da['misses'])*.001)
                used_penalty+=-parts['miss']
            if game=='general_maze_v1' and da.get('private_delta') and db.get('private_delta'):
                from training.action_delta import distance
                a,scale=distance(da['private_delta']);b,scale_b=distance(db['private_delta'])
                if scale!=scale_b:raise ValueError('Maze potential changed dimensions')
                # Signed potential deltas telescope; loops cannot mint reward.
                parts['maze']=.05*(a-b)/scale
                ca,cb=da['private_delta'].get('wall_collisions',0),db['private_delta'].get('wall_collisions',0)
                if not finite(ca) or not finite(cb) or cb<ca:raise ValueError('Maze collision counter reset')
                parts['wall']=-min(max(0.,.05-used_penalty),(cb-ca)*.001);used_penalty+=-parts['wall']
        if previous_metric is not None and metric<previous_metric and reading.get('state')=='playing':
            # Some games expose per-round current scores; best_value remains
            # authoritative. Never pay a second time after a reset.
            point['score_decrease_observed']=True
        if cfg.get('reward_repair'):
            from repair_rewards import validate
            validate(cfg['reward_repair'])
            extra=point.get('repair_reward',[])
            if any(not finite(e.get('reward')) for e in extra):raise ValueError('nonfinite repair reward')
            parts['repair']=sum(e['reward'] for e in extra)
        previous_metric=metric;previous=reading
        events.append({'point':i,'elapsed_s':point['elapsed_s'],'reward':sum(parts.values()),'components':parts})
    return {'events':events,'total':sum(e['reward'] for e in events),'score_total':sum(e['components']['score'] for e in events),
        'reference':reference,'floor':floor,'clock':'native browser score-only probes','terminal_score_added_again':False}


def gae(rewards,values,durations,*,gamma=1.,lam=.95,bootstrap=0.):
    if not(len(rewards)==len(values)==len(durations)):raise ValueError('GAE dimensions differ')
    if not 0<gamma<=1 or not 0<=lam<=1:raise ValueError('invalid discount')
    result=[0.]*len(rewards);carry=0.
    for i in reversed(range(len(rewards))):
        if durations[i]<0 or not all(finite(x) for x in [rewards[i],values[i],durations[i]]):raise ValueError('nonfinite call return')
        discount=gamma**durations[i];next_value=values[i+1] if i+1<len(values) else bootstrap
        carry=rewards[i]+discount*next_value-values[i]+discount*lam*carry;result[i]=carry
    return result


def records_for_episode(samples,points,rows,game,scoring,cfg,episode):
    ledger=native_ledger(points,game,scoring,cfg)
    by_id={c['sample_id']:(r,c) for r in rows for c in r.get('calls',[])}
    ordered=[]
    for sample in samples:
        if not hasattr(sample,'value_start') or sample.value_start is None:raise ValueError('missing call start probe')
        if sample.id not in by_id:raise ValueError('call missing from actual trace')
        ordered.append(sample)
    starts=[s.value_start['point'] for s in ordered]
    if starts!=sorted(starts):raise ValueError('sample clock order differs from native timeline')
    rewards=[];durations=[]
    for i,s in enumerate(ordered):
        end=starts[i+1] if i+1<len(starts) else len(points)-1
        rewards.append(sum(e['reward'] for e in ledger['events'] if starts[i]<e['point']<=end))
        durations.append(max(0.,points[end]['elapsed_s']-points[starts[i]]['elapsed_s']))
    mc=gae(rewards,[0.]*len(rewards),durations,gamma=cfg.get('gamma_per_second',1.),lam=1.)
    variants={k:gae(rewards,[s.old_values[k] for s in ordered],durations,gamma=cfg.get('gamma_per_second',1.),lam=.95) for k in ['linear','mlp']}
    result=[]
    for i,s in enumerate(ordered):
        row,call=by_id[s.id];error=str(row.get('execution',{}).get('error',''))
        executed=bool(row.get('execution',{}).get('ok'))
        eligible=executed and call['response']['choices'][0].get('finish_reason')=='stop'
        if error.startswith('episode-ended') or row.get('trace',{}).get('status') in {'context_blocked','fallback'}:eligible=False
        result.append({'sample':s,'game':game,'episode':episode,'eligible':eligible,'mc_return':mc[i],
            'immediate_reward':rewards[i],'duration_s':durations[i],
            'advantages':{k:variants[k][i] for k in variants},'native_progress':ledger['score_total'],
            'return_scope':'future team return, not causal credit for past control','experience_origin':'factual'})
    return result,ledger


def prepare_advantages(records,kind):
    from collections import defaultdict
    groups=defaultdict(list)
    for row in records:groups[row['game']].append(row)
    output=[]
    for game,values in groups.items():
        native_progress=any(r['native_progress']>0 for r in values)
        if not native_progress:continue  # never optimize cost-only all-zero tasks
        episode_returns={}
        for r in values:episode_returns.setdefault(r['episode'],r['mc_return'])
        for row in values:
            if not row['eligible']:continue
            r=dict(row);others=[v for ep,v in episode_returns.items() if ep!=r['episode']]
            baseline=sum(others)/len(others) if others else 0.
            adv=r['mc_return']-baseline if kind=='mc' else r['advantages'][kind]
            r['advantage']=adv;output.append(r)
    if not output:return []
    mean=sum(r['advantage'] for r in output)/len(output);std=math.sqrt(sum((r['advantage']-mean)**2 for r in output)/len(output))
    counts={ep:sum(r['episode']==ep for r in output) for ep in {r['episode'] for r in output}}
    game_counts={g:len({r['episode'] for r in output if r['game']==g}) for g in {r['game'] for r in output}}
    for r in output:
        r['advantage']=max(-5.,min(5.,(r['advantage']-mean)/max(.05,std)))
        r['weight']=1/(game_counts[r['game']]*counts[r['episode']])
    return output
