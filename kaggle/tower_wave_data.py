"""Whole-wave records, with sparse mechanically verified SFT targets.

Preparation belongs to the following wave. A wave return is an outcome label,
never a declaration that every coincident input was useful. Archived records
without clock proof are retained for audit and cannot supply training targets.
"""
import copy


def details(reading):return reading.get('details',{})


def mechanical_event(before,after):
    from tower_environment import check_reading
    try:a=check_reading(before);b=check_reading(after)
    except ValueError:return None
    if a.get('reset_serial')!=b.get('reset_serial'):return None
    ta={(t['cx'],t['cy']):t for t in a['tower_units']}
    tb={(t['cx'],t['cy']):t for t in b['tower_units']}
    new=[t for k,t in tb.items() if k not in ta]
    upgraded=[t for k,t in tb.items() if k in ta and t['level']>ta[k]['level']]
    if new:return {'kind':'placement','units':new}
    if upgraded:return {'kind':'upgrade','units':upgraded}
    return None


def split_waves(rows):
    """Preserve original rows/held input/calls; never fabricate a reset at cuts."""
    episodes=[];buffer=[];active=None
    for row in rows:
        before=row['reading_before'];after=row['reading_after'];a=details(before);b=details(after)
        # Reset invalidates a pending wave; it does not complete it.
        ra=a.get('tower_audit',{}).get('reset_serial');rb=b.get('tower_audit',{}).get('reset_serial')
        reset=(ra is not None and rb is not None and ra!=rb) or b.get('wave',0)<a.get('wave',0)
        if reset:
            if buffer:episodes.append(unit(buffer,active,False,'reset'))
            buffer=[];active=None
            continue
        if not buffer:
            if a.get('phase')=='wave':active=a.get('wave')
        buffer.append(row)
        if active is None and b.get('phase')=='wave':active=b.get('wave')
        # One observation gap can span two wave starts. Keep it ambiguous.
        if active is not None and b.get('wave',active)>active:
            episodes.append(unit(buffer,active,False,'unobserved-boundary'))
            buffer=[];active=None;continue
        if active is not None and (b.get('phase') in {'prep','win','over'}):
            complete=b.get('phase') in {'prep','win'}
            episodes.append(unit(buffer,active,complete,'cleared' if complete else 'defeat'))
            buffer=[];active=None
    if buffer:episodes.append(unit(buffer,active,False,'truncated'))
    return episodes


def unit(rows,wave,complete,reason):
    from tower_environment import check_reading
    before=rows[0]['reading_before'];after=rows[-1]['reading_after'];a=details(before);b=details(after)
    verified=True
    for row in rows:
        for reading in [row['reading_before'],row['reading_after']]:
            try:check_reading(reading)
            except ValueError:verified=False
    missing_start=a.get('phase')=='wave'
    kill_gain=b.get('kill_points',0)-a.get('kill_points',0)
    lost=max(0,a.get('lives',0)-b.get('lives',0))
    return {'wave':wave,'complete':complete and not missing_start,'end_reason':reason,
        'clock_verified_1x':verified,'preparation_missing':missing_start,
        'initial_reading':copy.deepcopy(before),'final_reading':copy.deepcopy(after),
        'initial_observation':copy.deepcopy(rows[0].get('observation')),
        'transitions':copy.deepcopy(rows),'outcome':{'kill_points':kill_gain,'lives_lost':lost,
            'wave_clear_bonus_used':False},
        'positive_demonstration':bool(complete and not missing_start and verified and kill_gain>0 and lost==0),
        'all_actions_positive':False,'reset_at_boundary':False}


def wave_sft_rows(records,actions,game,seed,evidence,initial_reading):
    """Label a direct mechanical change within a completed successful wave.

    Pure selection, n, waits and coincident clicks get no independent positive
    label. A model-authored sequence which actually places/upgrades is allowed.
    Current requests retain real history/memory/held input; no whole-wave prompt
    concatenation or post-outcome information is inserted into the actor input.
    """
    from correction_data import correction_row
    from repair_learning_data import unsafe_target
    by_id={r['sample_id']:r for r in records};rows=[];before=initial_reading
    for action in actions:
        rows.append({'step':action['step'],'reading_before':before,'reading_after':action['reading'],
            'action':action.get('action',{}),'last_action':action.get('last_action',{}),'trace':action.get('trace',{}),
            'observation':None})
        before=action['reading']
    result={}
    for episode in split_waves(rows):
        if not episode['positive_demonstration']:continue
        for row in episode['transitions']:
            event=mechanical_event(row['reading_before'],row['reading_after'])
            if not event or not row['last_action'].get('ok') or row['trace'].get('status')!='complete':continue
            if row['action'].get('tool') not in {'click','press_key','sequence','input_program'}:continue
            for e in row['trace'].get('events',[]):
                record=by_id.get(e.get('sample_id'))
                if not record or record['request']['metadata']['agent_role']!='main':continue
                target=record['target'];name=target.get('name')
                if name not in {'click','press_key','sequence','input_program'} or unsafe_target(target):continue
                # A key1 or n coincident with a queued action is not a placement.
                if name=='press_key' and not (event['kind']=='upgrade' and target.get('args',{}).get('key','').lower()=='u'):continue
                item=correction_row(record['request'],target,game,seed,kind='tower-wave-mechanical',
                    evidence={**evidence,'clock_contract':'tower-one-x-wave-v1','wave':episode['wave'],
                        'wave_completed':True,'wave_outcome':episode['outcome'],'mechanical_event':event,
                        'individual_action_optimality_claimed':False})
                item.update(source_weight=1.,origin='verified-tower-wave',kind='tower-wave-mechanical',phase='progress')
                result[item['id']]=item
    return list(result.values())


def eligible(row):
    if row.get('game')!='general_tower_v2':return True
    e=row.get('evidence',{})
    return (row.get('supervision_kind')=='tower-wave-mechanical' and
        e.get('clock_contract')=='tower-one-x-wave-v1' and e.get('wave_completed') is True and
        e.get('mechanical_event',{}).get('kind') in {'placement','upgrade'})
