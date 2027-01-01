"""Conservative read-use proxy and local Memory turns, not causal COMA credit."""
import math
from collections import defaultdict
from outcome_cost_reward import READS,choice,owner
VERSION='verified-call-credit-v1'
DEFAULT={'version':VERSION,'read_share':.1,'read_episode_cap':.005,
    'memory_novel_mismatch_cost':.001,'memory_known_mismatch_cost':.005,
    'memory_ignored_click_cost':.002,'memory_cost_cap':.02,'require_memory_audit':False}


def spec(cfg):
    s={**DEFAULT,**cfg.get('credit_assignment',{})}
    if s['version']!=VERSION or not 0<=s['read_share']<=.1 or not 0<=s['read_episode_cap']<=.005:raise ValueError('bounded read credit required')
    for k in ['memory_novel_mismatch_cost','memory_known_mismatch_cost','memory_ignored_click_cost']:
        if not 0<s[k]<=.005:raise ValueError('bounded Memory costs required')
    if not 0<s['memory_cost_cap']<=.02:raise ValueError('bounded Memory cost budget required')
    return s


def box_used(result,action):
    if action.get('tool')!='click' or result.get('status') not in {'unique','ok','tracked','predicted'}:return False
    target=result.get('target') or result.get('prediction') or {}
    if not isinstance(target,dict):return False
    box=target.get('box');p=action.get('params',{});x,y=p.get('x'),p.get('y')
    if not all(isinstance(v,(float,int)) and math.isfinite(v) for v in [x,y]):return False
    if isinstance(box,list) and len(box)==4:return box[0]<=x<=box[2] and box[1]<=y<=box[3]
    center=target.get('center')
    return isinstance(center,list) and len(center)==2 and abs(center[0]-x)<=3 and abs(center[1]-y)<=3


def decorate(records,ledger,rows,cfg,game):
    s=spec(cfg);by_id={r['sample'].id:r for r in records};calls={c['sample_id']:c for row in rows for c in row.get('calls',[])}
    events={e['sample_id']:e for row in rows for e in row.get('trace',{}).get('events',[]) if e.get('sample_id') is not None}
    reads={sid for sid,c in calls.items() if choice(c).get('op')=='tool' and choice(c).get('name') in READS}
    timeline=[];row_by_owner={};execution_owners=[]
    for row in rows:
        sid=owner(row);frame=row.get('execution',{}).get('run_frame')
        if row.get('execution',{}).get('ok') and row.get('action',{}).get('tool') in {'click','press_key','move_mouse','drag','scroll'} and sid in by_id and sid not in reads and isinstance(frame,(int,float)):
            timeline.append((frame,sid));row_by_owner[sid]=row
            execution_owners.append({'step':row['step'],'run_frame':frame,'sample_id':sid})
    timeline.sort()
    def physical_at(elapsed):return next((sid for frame,sid in reversed(timeline) if frame<=elapsed*20+1e-6),None)
    credit={sid:0. for sid in by_id};bridges=[];read_paid=0.;memory_match={sid:0. for sid in by_id}
    # Only input-linked Target hits/Memory pairs support a read reward here.
    # In particular, passive Tower kills never validate a preceding query.
    for event in ledger['events']:
        gain=event['components'].get('score',0.);sid=physical_at(event['elapsed_s'])
        if gain<=0 or sid is None:continue
        row=row_by_owner[sid];a=row['reading_before'].get('details',{});b=row['reading_after'].get('details',{})
        supported=(game=='general_target_v1' and b.get('hits',0)>a.get('hits',0) or game=='general_memory_v1' and b.get('pairs',0)>a.get('pairs',0))
        candidates=[q for q in row.get('sample_ids',[]) if q in reads and q<sid and
            events.get(q,{}).get('tool_call',{}).get('name') in {'find_ui','track_objects','predict_point'} and
            box_used(events.get(q,{}).get('tool_result',{}),row.get('action',{}))]
        share=min(gain*s['read_share'],max(0.,s['read_episode_cap']-read_paid)) if supported and candidates else 0.
        if share:
            q=candidates[-1];credit[q]+=share;read_paid+=share
            bridges.append({'read':q,'consumer':sid,'native_point':event['point'],'native_gain':gain,'read_credit':share,
                'evidence':'same decision, reported target contains executed click and native hit/pair increase; bounded proxy, not counterfactual proof'})
        if game=='general_memory_v1':memory_match[sid]+=gain-share
    own=defaultdict(float)
    # Remove generic Memory repeat penalties, then replace with turn-aware ones.
    kept=[]
    for e in ledger['cost']['events']:
        if game=='general_memory_v1' and e['kind']=='unproductive-repeat-discrete-input':continue
        own[e['sample_id']]+=e['cost'];kept.append(e)
    memory_events=[];spent=0.;seen_serial=set();failed=set();first={};generation=None;last_xy=None
    audited_memory=game=='general_memory_v1' and any(row['reading_after'].get('details',{}).get('memory_audit') for row in rows)
    if game=='general_memory_v1' and s['require_memory_audit']:
        if any(row['reading_after'].get('state') in {'playing','terminal'} and
            row['reading_after'].get('details',{}).get('memory_audit',{}).get('contract')!='memory-input-outcome-v1' for row in rows):
            raise ValueError('live Memory training requires native input-outcome audit')
    if audited_memory:memory_match={sid:0. for sid in by_id}
    read_due=defaultdict(float)
    for bridge in bridges:read_due[bridge['consumer']]+=bridge['read_credit']
    best_pairs=0
    def charge(sid,kind,amount,step,proof):
        nonlocal spent
        if sid not in by_id:return
        amount=min(amount,max(0.,s['memory_cost_cap']-spent),max(0.,cfg['outcome_cost_reward']['cost_cap']-sum(own.values())))
        if amount>0:
            own[sid]+=amount;spent+=amount
            e={'sample_id':sid,'kind':kind,'cost':amount,'step':step,'proof':proof};kept.append(e);memory_events.append(e)
    if game=='general_memory_v1':
        active_sid=None;busy_streak=0
        for row in rows:
            sid=owner(row)
            previous_sid=active_sid
            if row.get('execution',{}).get('ok') and row.get('action',{}).get('tool')=='click' and sid in by_id and sid not in reads:active_sid=sid
            a=row['reading_before'].get('details',{});b=row['reading_after'].get('details',{});audit=b.get('memory_audit')
            if audit:
                for e in audit['events']:
                    serial=e['serial']
                    if serial in seen_serial:continue
                    seen_serial.add(serial)
                    if e['generation']!=generation:generation=e['generation'];failed.clear();first.clear()
                    kind=e['kind'];cards=tuple(sorted(e.get('cards',[])))
                    event_sid=previous_sid if serial<=a.get('memory_audit',{}).get('serial',-1) else active_sid
                    if event_sid not in by_id:continue
                    if kind=='first_reveal' and cards:first[cards[0]]=event_sid
                    if kind=='match' and cards:
                        pairs=e['pairs'];gain=max(0.,pairs-best_pairs)/8;best_pairs=max(best_pairs,pairs)
                        shared=min(gain,read_due[event_sid]);read_due[event_sid]-=shared;gain-=shared
                        gain=min(gain,max(0.,ledger['score_total']-sum(memory_match.values())-read_paid))
                        memory_match[event_sid]+=gain
                        # The earlier accepted reveal is a verified necessary input.
                        initial=next((first.pop(c,None) for c in cards if c in first),None)
                        if initial in memory_match and initial!=event_sid:
                            amount=gain*.5;memory_match[event_sid]-=amount;memory_match[initial]+=amount
                    if kind=='mismatch':
                        known=cards in failed;failed.add(cards)
                        for c in cards:first.pop(c,None)
                        charge(event_sid,'known-mismatch-reselected' if known else 'novel-mismatch',
                            s['memory_known_mismatch_cost'] if known else s['memory_novel_mismatch_cost'],row['step'],'native accepted second-card outcome')
                    elif kind in {'ignored_faceup','ignored_matched'}:
                        charge(event_sid,kind,s['memory_ignored_click_cost'],row['step'],'native ignored already-visible card')
                    if kind=='ignored_busy':
                        busy_streak+=1
                        if busy_streak>=2:charge(event_sid,kind,s['memory_ignored_click_cost'],row['step'],'repeated native ignored input while pair resolution busy')
                    else:busy_streak=0
                continue
            if sid not in by_id or sid in reads or not row.get('execution',{}).get('ok') or row.get('action',{}).get('tool')!='click':continue
            # Historical counters prove a mismatched turn; they do not reveal
            # which earlier card was accepted, nor prove a known failed pair.
            dm=b.get('moves',0)-a.get('moves',0);dp=b.get('pairs',0)-a.get('pairs',0)
            if dm==1 and dp==0:
                charge(sid,'novel-or-unknown-mismatch',s['memory_novel_mismatch_cost'],row['step'],'moves+1, pairs unchanged; pair identity unknown')
            action=row.get('action',{});p=action.get('params',{});xy=(p.get('x'),p.get('y')) if action.get('tool')=='click' else None
            if xy is not None and xy==last_xy and dm==0 and dp==0:
                charge(sid,'repeat-click-no-counter-progress',s['memory_ignored_click_cost'],row['step'],'same consecutive coordinate, moves/pairs unchanged; first click exempt')
            last_xy=xy
    costs_total=sum(own.values());ledger['cost'].update(events=kept,total=costs_total)
    # Keep future cost returns for the episode budget audit, not actor credit.
    from call_advantage import gae
    future=gae([own[r['sample'].id] for r in records],[0.]*len(records),[r['duration_s'] for r in records],gamma=1.,lam=1.)
    for i,r in enumerate(records):
        sid=r['sample'].id;r.update(cost_immediate=own[sid],cost_return=future[i],actor_own_cost=own[sid])
        if sid in reads:r.update(actor_task_return=credit[sid],actor_credit_scope='verified-read-local')
        elif game=='general_memory_v1':r.update(actor_task_return=memory_match[sid],actor_credit_scope='memory-pair-local')
        else:
            # Remove the bounded read share from physical team-return targets.
            removed=sum(x['read_credit'] for x in bridges if ledger['events'][x['native_point']]['elapsed_s']>=r['sample'].value_start['elapsed_s'])
            r.update(actor_task_return=r['mc_return']-removed,actor_credit_scope='physical-team-return')
    proof={'version':VERSION,'read_calls':len(reads),'read_future_team_reward_used':False,
        'read_sample_ids':sorted(reads),'physical_execution_owners':execution_owners,
        'read_credit_total':read_paid,'read_bridges':bridges,'memory_events':memory_events,
        'memory_cost_total':spent,'own_cost_not_future_team_cost':True,
        'memory_local_positive_total':sum(memory_match.values()),'native_score_total':ledger['score_total'],
        'causal_claim':False,'scope':'verified execution ownership and bounded read-use proxy; no COMA/counterfactual claim'}
    if game=='general_memory_v1':
        proof['memory_unallocated_native_gain']=ledger['score_total']-sum(memory_match.values())-read_paid
        if abs(proof['memory_unallocated_native_gain'])>1e-7:raise ValueError('Memory match credit does not conserve verified native gain')
    ledger['call_credit']=proof
    return records,ledger
