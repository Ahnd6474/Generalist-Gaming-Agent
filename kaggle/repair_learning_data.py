"""Portable verified retention and strictly separated correction/validation rows."""
import copy
import json
import random
from collections import defaultdict
from pathlib import Path

FORBIDDEN={'skip','wait','wait_change','track_paddle','navigate_maze','crop','scroll'}

def unsafe_target(value):
    if isinstance(value,dict):
        if value.get('name',value.get('tool')) in FORBIDDEN:return True
        return any(unsafe_target(v) for v in value.values())
    return isinstance(value,list) and any(unsafe_target(x) for x in value)

def retention(cfg,*,validation=False):
    from ppo_preflight import request_from_row
    root=Path(cfg['retention_data'])
    path=root/('validation.jsonl' if validation else 'train.jsonl')
    groups=defaultdict(list);seen=set()
    rows=[json.loads(l) for l in path.read_text(encoding='utf-8').splitlines()]
    random.Random(cfg['sampling_seed']+(1 if validation else 0)).shuffle(rows)
    protected=set(cfg['repair_eval_seeds'])
    for row in rows:
        if row['game'] not in cfg['train_games'] or row.get('seed') in protected:continue
        if not row.get('native_event_verified') or unsafe_target(row['target']):continue
        if row.get('kind','').startswith('public_tool_'):continue
        key=(row['game'],row['id'])
        if key in seen:continue
        seen.add(key);groups[row['game']].append(row)
    result=[]
    for game,rows in sorted(groups.items()):
        # Preserve main/child return diversity before filling each game's quota.
        chosen=[];roles=set()
        limit=cfg.get('retention_validation_per_game',2) if validation else cfg.get('retention_sft_per_game',6)
        for row in rows:
            if row['role'] not in roles and len(chosen)<limit:chosen.append(row);roles.add(row['role'])
        ids={r['id'] for r in chosen}
        chosen.extend(r for r in rows if r['id'] not in ids)
        for row in chosen[:limit]:
            request=request_from_row(row,root)
            result.append({'id':row['id'],'game':game,'seed':row['seed'],'role':row['role'],
                'request':request,'target':copy.deepcopy(row['target']),
                'origin':'verified-success-retention','ppo_eligible':False,'native_verified':True})
    if not validation and {r['game'] for r in result}!=set(cfg['train_games']):
        raise ValueError('verified retention lost a declared training game')
    return result

def selection_score(rows,games,seeds):
    keys={(r['game'],r['seed']) for r in rows}
    if len(rows)!=len(games)*len(seeds) or keys!={(g,s) for g in games for s in seeds}:
        raise ValueError('incomplete paired model-selection panel')
    if any(r['status']!='complete' for r in rows):raise ValueError('incomplete real-game case')
    # Equal game weighting, genuine configured objectives (Tower = kill points).
    mean=sum(sum(r['normalized_score'] for r in rows if r['game']==g)/len(seeds) for g in games)/len(games)
    starts=sum(bool(r['started']) for r in rows)/len(rows)
    return {'mean_game_normalized_score':mean,'start_rate':starts,'selection_value':mean+.02*starts,
            'rule':'equal game mean + 0.02 start rate; ties prefer policy1215; registered before GPU run'}

def select_model(arms,games,seeds):
    reports={str(p):selection_score(rows,games,seeds) for p,rows in arms.items()}
    winner=max(reports,key=lambda p:(reports[p]['selection_value'],-int(p)))
    return int(winner),reports

def point_supervision(policy,cfg,split,limit):
    """Auxiliary public-snapshot SFT, with native coordinates only in labels.

    These are coordinate/tool lessons, not claimed successful game trajectories.
    """
    import base64
    from types import SimpleNamespace
    from agent_runtime import format_request
    from skill_runtime import extend_request
    from learned_pointer_tool import card,predict,NAME
    from target_motion_mse import image_path
    from structured_actions import validate_target
    root=Path(cfg['critic_input'])/'motion-data'
    source=[json.loads(l) for l in (root/(split+'.jsonl')).read_text().splitlines()]
    random.Random(cfg['sampling_seed']).shuffle(source);result=[]
    for row in source:
        label=row['label'];public=row['input']
        if not label['observable_alive'] or not label.get('xy') or not .05<=public['horizon_s']<=1.2:continue
        xy=[round(v) for v in label['xy']];w,h=public['width'],public['height']
        if not (0<=xy[0]<w and 0<=xy[1]<h):continue
        current=image_path(root,public['current_image']).read_bytes()
        previous=image_path(root,public['previous_image']).read_bytes() if public.get('previous_image') else None
        obs=SimpleNamespace(info={'width':w,'height':h},elapsed_s=10.,frame=200,image=current)
        args={'box':public['box'],'horizon_s':public['horizon_s']}
        prediction=predict(policy,obs,args,(10.-public['dt_s'],previous) if previous else None)
        state={'game':{'description':'Click visible moving circular targets accurately.',
                      'controls':'Click a visible target. Do not keep clicking an empty or stale location.',
                      'width':w,'height':h},'active_agent':'main','frame':200,'held':{'keys':[],'buttons':[]},
               'program':[],'program_left_s':0,'remaining_internal_calls':4,'returned_results':[],
               'task':'Choose an explicit input for the visible selected region. Public region/delay: '+json.dumps(args)+'. A learned point tool is available.',
               'public_selected_region':copy.deepcopy(args)}
        parts=[]
        # Match live language inputs: current frame and an explicit tool result.
        # Only the read-only predictor consumes the prior public image.
        for raw in [current]:
            if raw:parts.append({'type':'image_url','image_url':{'url':'data:image/jpeg;base64,'+base64.b64encode(raw).decode()}})
        for suffix,target in [('query',{'op':'tool','name':NAME,'args':args}),
                              ('click',{'op':'tool','name':'click','args':{'x':xy[0],'y':xy[1]}})]:
            if suffix=='click':state['returned_results']=[{'tool':NAME,'result':prediction}]
            messages=[{'role':'user','content':[{'type':'text','text':json.dumps(state)},*copy.deepcopy(parts)]}]
            request=format_request({'messages':messages,'metadata':{'agent_role':'main'},'max_tokens':192})
            request=extend_request(request,{NAME:card()},public_state={})
            validate_target(target,request['response_schema'])
            result.append({'id':row['id']+':'+suffix,'game':'general_target_v1','seed':row['episode'],
                'role':'main','request':request,'target':target,'ppo_eligible':False,
                'origin':'native-coordinate-public-tool-sft','supervision_kind':'native-coordinate-label',
                'native_verified':True,'evidence':{'native_truth_in_prompt':False,
                    'actual_input_success_claimed':False,'source_native_label_id':row['id'],
                    'auxiliary_snapshot_supervision':True,'split':split}})
        if len(result)>=limit*2:break
    if len(result)<limit:raise ValueError('insufficient observable native coordinate lessons')
    return result
