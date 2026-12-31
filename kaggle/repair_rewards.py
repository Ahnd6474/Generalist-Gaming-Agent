"""Bounded, auditable training shaping; never exposed to the acting model."""
import bisect
import copy
import json
import math

VERSION='bounded-start-and-stagnation-v1'

def validate(spec):
    expected={'version','start_bonus','failure_penalty','menu_cost_per_second','menu_cost_cap',
              'menu_grace_seconds','stagnation_penalty','stagnation_cap','repeat_threshold','visible_change_max'}
    if set(spec)!=expected or spec['version']!=VERSION:raise ValueError('explicit repair reward contract required')
    for k in expected-{'version','repeat_threshold'}:
        if isinstance(spec[k],bool) or not isinstance(spec[k],(int,float)) or not math.isfinite(spec[k]) or spec[k]<0:
            raise ValueError('invalid shaping coefficient: '+k)
    if type(spec['repeat_threshold']) is not int or spec['repeat_threshold']<3:raise ValueError('repeat threshold >=3')
    if not 0<spec['start_bonus']<=.01 or not 0<spec['failure_penalty']<=.05:raise ValueError('bounded lifecycle coefficients required')
    if spec['menu_cost_cap']>.02 or spec['stagnation_cap']>.02:raise ValueError('shaping caps exceed contract')

def decorate(points,rows,spec):
    """Attach events to existing native clock points, preserving sample indices."""
    validate(spec)
    result=copy.deepcopy(points)
    if not result:raise ValueError('shaping requires the actual native timeline')
    for p in result:p.pop('repair_reward',None)
    times=[p['elapsed_s'] for p in result]
    if times!=sorted(times):raise ValueError('nonmonotonic shaping clock')
    events=[]
    def emit(at,kind,value):
        if value==0:return
        i=min(len(result)-1,bisect.bisect_left(times,at))
        result[i].setdefault('repair_reward',[]).append({'kind':kind,'reward':value})
        events.append({'point':i,'elapsed_s':times[i],'kind':kind,'reward':value})
    initial_menu=result[0]['reading'].get('state') in {'menu','setup'}
    started=not initial_menu;bonus_paid=False;wait_paid=0.
    for i,p in enumerate(result):
        reading=p['reading'];state=reading.get('state')
        if state=='playing' and reading.get('metric_valid',True):
            if initial_menu and not started and not bonus_paid:
                emit(times[i],'first_verified_start',spec['start_bonus']);bonus_paid=True
            started=True
        if initial_menu and not started and i and state in {'menu','setup'}:
            dt=max(0.,times[i]-max(times[i-1],times[0]+spec['menu_grace_seconds']))
            cost=min(max(0.,spec['menu_cost_cap']-wait_paid),dt*spec['menu_cost_per_second'])
            wait_paid+=cost;emit(times[i],'menu_delay',-cost)
    if initial_menu and not started:emit(times[-1],'never_started',-spec['failure_penalty'])
    # Only acknowledged discrete repeated inputs with negligible public change.
    # Waiting, held controls, programs and animated transitions are exempt.
    paid=0.;last=None;streak=0
    for row in rows:
        action=row.get('action') or {};name=action.get('tool');execution=row.get('execution') or {}
        if name not in {'click','press_key'} or execution.get('ok') is not True:
            last=None;streak=0;continue
        if (row.get('observation') or {}).get('program_left_s',0)>0:continue
        params=copy.deepcopy(action.get('params',{}));params.pop('hold_ms',None)
        # A key hold is an intentional temporal action, not a repeated tap.
        if name=='press_key' and action.get('params',{}).get('hold_ms',0)>100:continue
        key=json.dumps([name,params],sort_keys=True)
        streak=streak+1 if key==last else 1;last=key
        change=row.get('visible_change')
        before=row.get('reading_before') or {};after=row.get('reading_after') or {}
        progress_keys={'hits','pairs','moves','towers','wave','kill_points','lives','phase'}
        unchanged_details=all(before.get('details',{}).get(k)==after.get('details',{}).get(k) for k in progress_keys)
        no_progress=before.get('value')==after.get('value') and before.get('state')==after.get('state') and unchanged_details
        if streak>=spec['repeat_threshold'] and isinstance(change,(int,float)) and change<=spec['visible_change_max'] and no_progress:
            cost=min(max(0.,spec['stagnation_cap']-paid),spec['stagnation_penalty']);paid+=cost
            at=row['reward_end_frame']/20 if isinstance(row.get('reward_end_frame'),(int,float)) else row.get('elapsed_s',times[-1])
            emit(at,'unchanged_repeated_discrete_input',-cost)
    return result,{'version':VERSION,'events':events,'total':sum(e['reward'] for e in events),
                   'verified_start':started,'start_bonus_paid_once':bonus_paid,
                   'native_score_replaced':False,'wait_and_hold_penalized':False}
