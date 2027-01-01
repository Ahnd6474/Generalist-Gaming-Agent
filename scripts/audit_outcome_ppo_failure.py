"""Read-only reconstruction of actual PPO advantages, rewards and gameplay."""
import copy,csv,hashlib,json,math,statistics,sys,zipfile
from collections import Counter,defaultdict
from types import SimpleNamespace
from human_play.paths import ROOT,configure_runtime
configure_runtime()
RUN=ROOT/'.tools/outcome-cost-ppo-v2'
sys.path.insert(0,str(RUN/'isolated-controller'))
from outcome_cost_reward import advantages,records_for_episode
from synchronous_ppo import all_game_cases,balanced_order,full_game_batches
from level_replay import initial,plan,observe
from tower_wave_data import mechanical_event

OUT=ROOT/'.tools/outcome-ppo-failure-audit'
FOCUS={'general_tower_v2','general_target_v1'}


def stats(values):
    v=list(values)
    if not v:return {'n':0}
    return dict(n=len(v),mean=statistics.mean(v),min=min(v),max=max(v),
        positive=sum(x>1e-12 for x in v),negative=sum(x< -1e-12 for x in v),zero=sum(abs(x)<=1e-12 for x in v))


def decision(call):
    try:return json.loads(call['response']['choices'][0]['message']['content'])
    except (ValueError,KeyError):return {}


def describe(rows):
    tools=Counter();keys=Counter();clicks=Counter();operations=Counter();roles=Counter();memory=0;placements=[];hits=[];resets=[];wave=[]
    for row in rows:
        a=row['action'];tool=a['tool'];args=a['params'];tools[tool]+=1
        if tool=='press_key':keys[str(args.get('key'))]+=1
        if tool=='click':clicks[str((args.get('x'),args.get('y')))]+=1
        for c in row['calls']:
            d=decision(c);operations[d.get('name',d.get('op'))]+=1;roles[c.get('role')]+=1
            if d.get('memory'):memory+=1
        x=row['reading_before'].get('details',{});y=row['reading_after'].get('details',{})
        m=mechanical_event(row['reading_before'],row['reading_after'])
        if m:placements.append(dict(step=row['step'],elapsed_s=row['elapsed_s'],event=m))
        if y.get('hits',0)>x.get('hits',0):hits.append(dict(step=row['step'],elapsed_s=row['elapsed_s'],tool=tool,args=args,score_delta=row.get('score_delta')))
        if y.get('wave',0)>x.get('wave',0):wave.append(dict(step=row['step'],elapsed_s=row['elapsed_s'],from_wave=x.get('wave'),to_wave=y.get('wave')))
        if x.get('tower_audit',{}).get('reset_serial')!=y.get('tower_audit',{}).get('reset_serial') and 'tower_audit' in x:
            resets.append(dict(step=row['step'],elapsed_s=row['elapsed_s'],before_wave=x.get('wave'),after_wave=y.get('wave'),tool=tool,args=args))
    return dict(tools=dict(tools),keys=dict(keys),top_clicks=clicks.most_common(8),model_tools=dict(operations),roles=dict(roles),
        nonempty_memory_calls=memory,mechanical_events=placements,hits=hits,resets=resets,wave_advances=wave,
        all_one_x=all((row['reading_before'].get('details',{}).get('tower_audit') or {}).get('speed')==1 for row in rows),
        elapsed_s=rows[-1]['elapsed_s'],mean_inference_s=statistics.mean(r.get('inference_s',0) for r in rows),
        last_details=rows[-1]['reading_after'].get('details',{}))


def main():
    OUT.mkdir(exist_ok=True)
    deploy=json.loads((RUN/'deployment.json').read_text());cfg=deploy['config'];state=json.loads((RUN/'output/sequential-state.json').read_text())
    frozen={}
    for name in ['outcome_cost_reward.py','call_advantage.py','call_value.py','level_replay.py','clipped_call_ppo.py','sequential_ppo_cycle.py','synchronous_ppo.py']:
        actual=hashlib.sha256((RUN/'isolated-controller'/name).read_bytes()).hexdigest()
        if actual!=deploy['source_files_sha256'][name]:raise ValueError('frozen source differs: '+name)
        frozen[name]=actual
    archive=zipfile.ZipFile(RUN/'output/training-audit.zip')
    read=lambda n:json.loads(archive.read(n))
    transitions=lambda n:[json.loads(s) for s in archive.read(n).splitlines()]
    all_records={};traces={};credits={};by_round={};audit=[];reconstruction=[];temporal=[]
    bank=initial(cfg);replay=[];source_versions=defaultdict(set)
    for rnd in range(2):
        manifest=read(f'round-buffers/round-{rnd:04d}/manifest.json');cases=manifest['header']['cases']
        if manifest['header']['identity']['weights_sha256']!=state['round_reports'][rnd]['ppo']['parent_sha256']:
            raise ValueError('buffer weights differ from actual PPO parent')
        expected=plan(all_game_cases(cfg,rnd),cfg,bank,rnd)
        if cases!=expected:raise ValueError('replay plan mismatch')
        visits=[]
        for c in cases:
            if c['level_source']=='replay':
                b=bank['games'][c['game']][str(c['seed'])]
                levels=bank['games'][c['game']];p=sum(max(1e-6,l['priority']) for l in levels.values())
                keys=list(levels);ages={k:max(1,rnd-levels[k]['last_round']) for k in keys};age_total=sum(ages.values())
                mix=cfg['level_replay']['staleness_mix']
                seen_probability=sum((1-mix)*max(1e-6,levels[k]['priority'])/p+mix*ages[k]/age_total for k in keys if levels[k]['visits'])
                visits.append(dict(game=c['game'],seed=c['seed'],visits=b['visits'],priority=b['priority'],
                    seen_bank_levels=sum(l['visits']>0 for l in levels.values()),bank_levels=len(levels),
                    seen_priority_mass=sum(max(1e-6,l['priority']) for l in levels.values() if l['visits'])/p,
                    conditional_replay_probability_of_any_seen_level=seen_probability,
                    bank={k:levels[k] for k in keys if levels[k]['visits']}))
        rec=[];metrics=[]
        for index,c in enumerate(cases):
            label=f'round-{rnd}-{index}-{c["game"]}-{c["seed"]}';credit=read(label+'/call-value-credit.json')
            rows=transitions(label+'/transitions.jsonl');points=read(label+'/native-points.json');episode=read(label+'/episode.json')
            credits[label]=credit;traces[label]=rows;calls={x['sample_id']:x for row in rows for x in row['calls']}
            samples=[]
            for r in credit['calls']:
                v=calls[r['sample_id']]['value_capture'];sample=SimpleNamespace(id=r['sample_id'],value_start=v['start'],old_values=v['old_values'],role=calls[r['sample_id']].get('role'))
                samples.append(sample);rec.append({**r,'sample':sample})
            source_versions[rnd].update(ca.get('policy_version') for row in rows for ca in row['calls'])
            # Rebuild from original probes and exact call boundaries; compare every saved target.
            rebuilt,ledger=records_for_episode(samples,copy.deepcopy(points),rows,c['game'],{'reference':credit['native_ledger']['reference'],'direction':'maximize','floor':credit['native_ledger']['floor']},cfg,label)
            errors={k:max((abs(a[k]-b[k]) for a,b in zip(credit['calls'],rebuilt)),default=0.) for k in ['mc_return','shaped_return','cost_return','cost_immediate','task_immediate','potential']}
            if max(errors.values())>1e-9:raise ValueError('reward reconstruction differs: '+label)
            event_total=sum(e['reward'] for e in credit['native_ledger']['events'])+credit['native_ledger'].get('bounded_lifecycle',{}).get('reward',0)
            call_total=sum(r['task_immediate'] for r in rebuilt)
            samples_total=sum(credit['native_ledger']['cost']['events'][i]['cost'] for i in range(len(credit['native_ledger']['cost']['events'])))
            reconstruction.append(dict(episode=label,max_errors=errors,event_to_call_difference=call_total-event_total,
                cost_owner_difference=sum(r['cost_immediate'] for r in rebuilt)-samples_total,
                duplicate_native_point_events=len(credit['native_ledger']['events'])-len({e['point'] for e in credit['native_ledger']['events']})))
            metrics.append(dict(game=c['game'],seed=c['seed'],label=label))
            if c['game'] in FOCUS:
                audit.append(dict(round=rnd+1,episode=label,case=c,raw_score=episode.get('raw_score',episode.get('raw_best')),
                    ledger_summary={k:credit['native_ledger'][k] for k in ['reference','total','score_total','bounded_lifecycle','cost','potential']},
                    trace=describe(rows)))
                starts=[s.value_start['point'] for s in samples]
                for e in credit['native_ledger']['events']:
                    if not any(abs(v)>1e-12 for v in e['components'].values()):continue
                    si=next((i for i in range(len(samples)) if starts[i]<e['point']<=(starts[i+1] if i+1<len(starts) else len(points)-1)),None)
                    if si is None:continue
                    event_frame=points[e['point']]['frame']
                    active=[r for r in rows if r.get('execution',{}).get('ok') and r['execution'].get('run_frame',math.inf)<=event_frame]
                    physical=active[-1]['action'].get('meta',{}).get('model_action_audit',{}).get('sample_id') if active else None
                    temporal.append(dict(episode=label,game=c['game'],point=e['point'],components=e['components'],
                        call_interval_owner=samples[si].id,last_executed_input_owner=physical,
                        same_owner=physical==samples[si].id,
                        note='chronological diagnostic only; damage may depend on older preparation, not just last input'))
        all_records[rnd]=rec
        if source_versions[rnd]!={200420+rnd}:raise ValueError('stale/foreign source policy in actual calls')
        bank,replay_report=observe(bank,rec,metrics,rnd)
        replay.append(dict(round=rnd+1,planned_replay=len(visits),replayed_seen=sum(v['visits']>0 for v in visits),
            replayed_unseen=sum(not v['visits'] for v in visits),choices=visits,priority_updates=replay_report['levels_updated']))
        lam=state['round_reports'][rnd]['ppo']['cost_dual']['previous'];rcfg={**cfg,'cost_multiplier':lam}
        actor=advantages(rec,rcfg);by_round[rnd]=actor
        for r in actor:
            r['raw_combined_advantage']=r['task_advantage']-lam*r['cost_advantage']
            r['potential_term']=-cfg['outcome_cost_reward']['potential_alpha']*r['potential']
            r['value_term']=-r['task_value_old'];r['cost_term']=-lam*r['cost_advantage']
        # Reconstruct per-step sample weights; do not claim these are measured gradient norms.
        for epoch in range(cfg['ppo_epochs']):
            batches=full_game_batches(balanced_order(actor,cfg['sampling_seed']+200420+rnd+epoch),cfg['train_games'],cfg['sampling_seed']+200420+rnd+epoch,cfg['effective_batches_per_epoch'])
            for bi,batch in enumerate(batches):
                for r in batch:
                    target=next(x for x in actor if x['episode']==r['episode'] and x['sample_id']==r['sample_id'])
                    target['optimizer_epoch_weight']=target.get('optimizer_epoch_weight',0)+r['weight']
        grouped={}
        for game in cfg['train_games']:
            rs=[r for r in actor if r['game']==game]
            grouped[game]=dict(calls=len(rs),**{k:stats(r[k] for r in rs) for k in ['mc_return','shaped_return','potential','task_value_old','cost_value_old','cost_return','task_advantage','cost_advantage','raw_combined_advantage','advantage']},
                counterfactual_signs={mode:stats((r['mc_return']-(r['task_value_old'] if mode not in {'zero_value','mc_only'} else 0)
                    -(cfg['outcome_cost_reward']['potential_alpha']*r['potential'] if mode not in {'no_potential','mc_only'} else 0)
                    -(lam*r['cost_advantage'] if mode not in {'no_cost','mc_only'} else 0)) for r in rs)
                    for mode in ['no_potential','zero_value','no_cost','mc_only']},
                value_error={f'{target}:{pred}':dict(mse=statistics.mean((r[target]-r[pred])**2 for r in rs),
                    zero_predictor_mse=statistics.mean(r[target]**2 for r in rs)) for target,pred in [('shaped_return','task_value_old'),('mc_return','raw_task_value_old'),('cost_return','cost_value_old')]},
                no_potential_sign_flips=sum((r['raw_combined_advantage']>0)!=(r['mc_return']-r['task_value_old']-lam*r['cost_advantage']>0) for r in rs))
        round_summary=dict(round=rnd+1,cost_multiplier=lam,all_games=grouped,all_calls=len(actor),
            negative_calls=sum(r['raw_combined_advantage']< -1e-12 for r in actor),positive_calls=sum(r['raw_combined_advantage']>1e-12 for r in actor),
            source_policy_versions=sorted(source_versions[rnd]),weight_scope='reconstructed sample coefficient; not a measured parameter gradient')
        (OUT/f'round-{rnd+1}-advantages.json').write_text(json.dumps(round_summary,indent=2),encoding='utf8')
    # Add advantage/action joins and actual score-change events for the two focus games.
    joined=[];event_adv=[]
    for rnd,actor in by_round.items():
        for r in actor:
            if r['game'] not in FOCUS:continue
            row=next(row for row in traces[r['episode']] if any(c['sample_id']==r['sample_id'] for c in row['calls']))
            call=next(c for c in row['calls'] if c['sample_id']==r['sample_id']);d=decision(call)
            a=row['reading_before'].get('details',{});b=row['reading_after'].get('details',{})
            owner=row['action'].get('meta',{}).get('model_action_audit',{}).get('sample_id')==r['sample_id']
            kind='other'
            if mechanical_event(row['reading_before'],row['reading_after']):kind='mechanical-'+mechanical_event(row['reading_before'],row['reading_after'])['kind']
            elif b.get('hits',0)>a.get('hits',0):kind='hit'
            elif b.get('misses',0)>a.get('misses',0):kind='miss'
            elif row['reading_before'].get('state')=='menu' and row['reading_after'].get('state')=='playing':kind='start'
            elif row['action']['tool']=='press_key' and r['game']=='general_tower_v2' and row['action']['params'].get('key') in ['1','2','3']:kind='tower-selection'
            item={k:r[k] for k in ['episode','game','sample_id','mc_return','shaped_return','potential','task_value_old','cost_value_old','cost_return','cost_immediate','task_immediate','task_advantage','cost_advantage','raw_combined_advantage','advantage','potential_term','value_term','cost_term','optimizer_epoch_weight']}
            item.update(round=rnd+1,step=row['step'],elapsed_s=row['elapsed_s'],call_tool=d.get('name',d.get('op')),args=json.dumps(d.get('args',{})),role=call.get('role'),physical_owner=owner,event_kind=kind,
                executed_tool=row['action']['tool'],executed_params=json.dumps(row['action']['params']))
            joined.append(item)
            if kind in {'hit','mechanical-placement','start'}:event_adv.append(item)
    with (OUT/'tower-target-call-advantages.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(joined[0]));w.writeheader();w.writerows(joined)
    # Actual fixed-seed evaluation traces, including the three reused Target episodes.
    evals=[]
    for arm,prefix in [('before','baseline'),('after','evaluation')]:
        for index,game in enumerate(['general_target_v1','general_tower_v2']):
            for si,seed in enumerate(cfg['repair_eval_seeds']):
                label=f'{prefix}-{index*3+si}-{game}-{seed}';name=label+'/transitions.jsonl'
                rows=transitions(name) if name in archive.namelist() else [json.loads(l) for l in (ROOT/'.tools/outcome-cost-ppo-v1/output'/name).read_text().splitlines()]
                evals.append(dict(arm=arm,episode=label,game=game,seed=seed,trace=describe(rows)))
    result=dict(frozen_source_sha256=frozen,replay=replay,focus_training=audit,evaluation_traces=evals,
        event_advantages=event_adv,temporal_credit_events=temporal,reconstruction=dict(episodes=len(reconstruction),
            max_reward_rebuild_error=max(max(r['max_errors'].values()) for r in reconstruction),
            max_event_to_call_difference=max(abs(r['event_to_call_difference']) for r in reconstruction),
            max_cost_owner_difference=max(abs(r['cost_owner_difference']) for r in reconstruction),
            duplicate_native_point_event_episodes=sum(bool(r['duplicate_native_point_events']) for r in reconstruction)),
        charged_call_advantages={f'{rnd+1}:{g}':dict(charged_calls=sum(r['cost_immediate']>0 for r in by_round[rnd] if r['game']==g),
            charged_but_positive=sum(r['cost_immediate']>0 and r['advantage']>0 for r in by_round[rnd] if r['game']==g),
            no_own_cost_but_future_cost=sum(r['cost_immediate']==0 and r['cost_return']>0 for r in by_round[rnd] if r['game']==g)) for rnd in range(2) for g in FOCUS},
        call_group_advantages={f'{rnd+1}:{g}:{kind}':stats(r['advantage'] for r in joined if r['round']==rnd+1 and r['game']==g and r['event_kind']==kind and r['physical_owner'])
            for rnd in range(2) for g in FOCUS for kind in ['start','hit','miss','tower-selection','mechanical-placement','other']})
    result['potential_audit']={str(rnd+1):dict(versions=sorted({credits[r['episode']]['native_ledger']['potential']['reward_version'] for r in all_records[rnd]}),
        nonzero_eligible_calls=sum(r['potential']>0 for r in all_records[rnd] if r['eligible']),
        no_potential_sign_flips=sum((r['raw_combined_advantage']>0)!=(r['mc_return']-r['task_value_old']-r['cost_multiplier']*r['cost_advantage']>0) for r in by_round[rnd])) for rnd in range(2)}
    result['reward_ranking_example']=dict(tower_no_start=-cfg['outcome_cost_reward']['start_failure'],
        tower_started_zero_kills_death=cfg['outcome_cost_reward']['start_bonus']-.05,
        note='reward formula with the same zero kills and no waste costs; not a new paired-seed gameplay experiment')
    (OUT/'audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    print('RECONSTRUCTION',json.dumps(result['reconstruction']))
    for rnd in range(2):
        v=json.loads((OUT/f'round-{rnd+1}-advantages.json').read_text())
        print('ROUND',rnd+1,'positive',v['positive_calls'],'negative',v['negative_calls'])
        for g in sorted(FOCUS):print(g,json.dumps(v['all_games'][g]))
    print('REPLAY',json.dumps([{k:v for k,v in r.items() if k!='choices'} for r in replay]))
    print('EVENT_GROUPS',json.dumps(result['call_group_advantages']))


if __name__=='__main__':main()
