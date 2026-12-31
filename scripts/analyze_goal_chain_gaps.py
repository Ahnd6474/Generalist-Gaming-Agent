"""Read-only behavior audit of frozen SFT data and actual before/after traces."""
from collections import Counter,defaultdict
import csv
import hashlib
import json
from pathlib import Path
import statistics
import zipfile

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'.tools/goal-chain-sft-v1'


def load(path):return json.loads(path.read_text(encoding='utf-8'))
def lines(path):return [json.loads(l) for l in path.read_text(encoding='utf-8').splitlines() if l]
def mean(values):return statistics.mean(values) if values else None
def summary(values):
    return {'n':len(values),'mean':mean(values),'median':statistics.median(values) if values else None,
        'max':max(values) if values else None}


def state(messages):
    for m in messages:
        if m['role']!='user':continue
        parts=m['content'].splitlines() if isinstance(m['content'],str) else [p['text'] for p in m['content'] if p['type']=='text']
        for text in parts:
            try:v=json.loads(text)
            except (ValueError,TypeError):continue
            if isinstance(v,dict) and 'active_agent' in v and 'frame' in v:return v
    return {}


def keys(action):
    name=action.get('name',action.get('tool'));p=action.get('args',action.get('params',{}))
    if name=='sequence':return [k for s in p['steps'] for k in s.get('keys',[])]
    if name in {'press_key','key_down','key_up'}:return [p.get('key')]
    if name=='hold_keys':return p.get('keys',[])
    return []


def command(action):
    name=action.get('name',action.get('tool'));p=action.get('args',action.get('params',{}))
    return name+':'+json.dumps(p,separators=(',',':'),sort_keys=True)


def main():
    dest=OUT/'gap-audit';dest.mkdir(exist_ok=True)
    training=lines(OUT/'input/correction/train.jsonl');teacher={};teacher_cases=[]
    for game in ['general_tower_v2','general_target_v1']:
        rows=[r for r in training if r['game']==game];states=[state(r['messages']) for r in rows]
        physical=[r for r in rows if r['target'].get('name') in {'click','sequence'}]
        mismatch=Counter()
        for row in physical:
            target=row['target'];proof=row['execution_proof']
            if target['name']!=proof['physical_tool'] or target['args']!=proof['physical_params']:
                mismatch[row['kind']]+=1
        target_clicks=[r for r in rows if r['kind']=='fresh_visible_target' and r['target'].get('name')=='click']
        teacher[game]={'rows':len(rows),'kinds':dict(Counter(r['kind'] for r in rows)),
            'commands':dict(Counter(r['target']['name'] for r in rows)),
            'keys':dict(Counter(k for r in rows for k in keys(r['target']))),
            'held_keyboard_contexts':sum(bool(s.get('held',{}).get('keys')) for s in states),
            'held_Escape_contexts':sum('Escape' in s.get('held',{}).get('keys',[]) for s in states),
            'public_ui_status':dict(Counter(str(s.get('public_ui',{}).get('status')) for s in states)),
            'physical_target_mismatch_by_kind':dict(mismatch),
            'fresh_click_proposals':len(target_clicks),
            'fresh_click_immediate_physical_tools':dict(Counter(r['execution_proof']['physical_tool'] for r in target_clicks)),
            'fresh_click_immediate_hit_deltas':dict(Counter(str(r['execution_proof']['native_after']['details'].get('hits',0)-r['execution_proof']['native_before']['details'].get('hits',0)) for r in target_clicks)),
            'label_elapsed_s_by_kind':{kind:summary([s['elapsed_s'] for r,s in zip(rows,states) if r['kind']==kind]) for kind in sorted({r['kind'] for r in rows})}}
    for path in sorted((OUT/'collection-v1/episodes').glob('*/audit.json')):
        a=load(path);g=a['summary']['game'];events=[e for e in a['events'] if 'after' in e]
        first_place=next((e['execution']['frame']/20 for e in events if e['after']['details'].get('towers',0)>0),None)
        first_wave=next((e['execution']['frame']/20 for e in events if e['after']['details'].get('wave',0)>0),None)
        start=next((e['execution']['frame']/20 for e in events if e['before']['state']=='menu' and e['after']['state']=='playing'),None)
        end=events[-1]['execution']['frame']/20+(1. if g=='general_tower_v2' else .2)
        teacher_cases.append({'game':g,'split':a['summary']['split'],'seed':a['summary']['seed'],
            'first_place_s':first_place,'first_wave_s':first_wave,'events':len(events),
            'end_s':end,'round_duration_s':end-start if start is not None else None,
            'main_controlled_steps':sum(bool(e['trace'].get('calls')) for e in events),
            'automatic_steps':sum(e['trace'].get('calls')==0 for e in events)})
    for g in teacher:
        a=[e for e in teacher_cases if e['game']==g and e['split']=='train']
        teacher[g]['episodes']=a
        teacher[g]['first_place_s']=summary([e['first_place_s'] for e in a if e['first_place_s'] is not None])
        teacher[g]['first_wave_s']=summary([e['first_wave_s'] for e in a if e['first_wave_s'] is not None])
    teacher_next=[]
    for row in training:
        if row['game']!='general_target_v1' or row['kind']!='fresh_visible_target' or row['target'].get('name')!='click':continue
        episode=load(OUT/'collection-v1/episodes'/row['source_episode']/'audit.json')
        e=next(e for e in episode['events'] if e['step']==row['source_step']+1)
        teacher_next.append({'id':row['id'],'episode':row['source_episode'],'proposal_step':row['source_step'],
            'immediate_physical_tool':row['execution_proof']['physical_tool'],'next_tool':e['action']['tool'],
            'next_hit_delta':e['after']['details']['hits']-e['before']['details']['hits'],
            'next_miss_delta':e['after']['details']['misses']-e['before']['details']['misses']})
    z=zipfile.ZipFile(OUT/'output/focus-original-observations.zip');episodes=[];target_shots=[];tower_steps=[]
    for name in z.namelist():
        if not name.endswith('/transitions.jsonl'):continue
        rows=[json.loads(l) for l in z.read(name).decode().splitlines()];folder=name.split('/')[0]
        game='general_tower_v2' if 'general_tower_v2' in folder else 'general_target_v1';arm=folder.split('-')[0]
        first_place=next((r['elapsed_s'] for r in rows if r['reading_after']['details'].get('towers',0)>0),None)
        first_wave=next((r['elapsed_s'] for r in rows if r['reading_after']['details'].get('wave',0)>0),None)
        es={'case':folder,'game':game,'arm':arm,'first_place_s':first_place,'first_wave_s':first_wave,
            'steps':len(rows),'commands':dict(Counter(r['action']['tool'] for r in rows)),
            'keys':dict(Counter(k for r in rows for k in keys(r['action']))),
            'held_Escape_observations':sum('Escape' in r['observation']['held'].get('keys',[]) for r in rows),
            'repeated_metric_by_command':dict(Counter('sequence-Escape' if r['action']['tool']=='sequence' and keys(r['action']) and set(keys(r['action']))=={'Escape'} else r['action']['tool'] for r in rows if r.get('repeat_count',0)>=3)),
            'sources':dict(Counter(r['action']['meta'].get('source') for r in rows)),
            'model_calls_by_native_phase':{},'model_inference_by_native_phase':{},'host_tools_by_native_phase':{},
            'public_ui_context_status':{},'public_ui_rectangle_count':[]}
        phases=defaultdict(Counter);ui_status=Counter()
        for r in rows:
            phase=r['reading_before']['state'];phases[phase]['calls']+=len(r['calls']);phases[phase]['inference_s']+=r['inference_s']
            for event in r['trace'].get('events',[]):
                call=event.get('tool_call',{})
                if call.get('name'):phases[phase][call['name']]+=1
            for sample in r['calls']:
                s=state(sample.get('messages',[]))
                if not s:raise ValueError('actual public context was not parsed')
                v=s.get('public_ui',{})
                ui_status[str(v.get('status'))]+=1;es['public_ui_rectangle_count'].append(len(v.get('rectangles',[])))
        es['public_ui_context_status']=dict(ui_status)
        es['model_calls_by_native_phase']={k:v['calls'] for k,v in phases.items()}
        es['model_inference_by_native_phase']={k:v['inference_s'] for k,v in phases.items()}
        es['host_tools_by_native_phase']={k:{kk:vv for kk,vv in v.items() if kk not in {'calls','inference_s'}} for k,v in phases.items()}
        if game=='general_tower_v2':
            for row in rows:
                a=row['action'];b=row['reading_before']['details'];n=row['reading_after']['details'];s=a['params'].get('steps',[])
                tower_steps.append({'case':folder,'arm':arm,'step':row['step'],'seconds':row['elapsed_s'],
                    'command':command(a),'keys':keys(a),'held_before':row['observation']['held'].get('keys'),
                    'incomplete_final_release':a['tool']=='sequence' and bool(s) and bool(s[-1].get('keys') or s[-1].get('buttons')),
                    'repeat_metric':row.get('repeat_count',0)>=3,'towers_before':b.get('towers'),'towers_after':n.get('towers'),
                    'wave_before':b.get('wave'),'wave_after':n.get('wave'),'state_before':row['reading_before']['state'],
                    'inference_s':row['inference_s'],'execution_ok':row['execution']['ok']})
        else:
            first_start=next(r['elapsed_s'] for r in rows if r['reading_before']['state']=='menu' and r['reading_after']['state']=='playing')
            for row in rows:
                a=row['action'];b=row['reading_before']['details'];n=row['reading_after']['details'];meta=a['meta']
                if a['tool']!='click' or row['reading_before']['state']!='playing' or not row['execution'].get('ok'):continue
                motion=meta.get('public_motion',{});box=meta.get('box',[])
                frame=row['observation']['frame'];run=row['execution'].get('run_frame')
                target_shots.append({'case':folder,'arm':arm,'step':row['step'],'x':a['params']['x'],'y':a['params']['y'],
                    'since_start_transition_s':row['elapsed_s']-first_start,
                    'skill':meta.get('visual_skill','unmodified'),'source':meta.get('source'),
                    'hit':n['hits']-b['hits'],'miss':n['misses']-b['misses'],
                    'associated':motion.get('associated'),'velocity':motion.get('velocity_px_s'),
                    'estimated_delay_s':motion.get('estimated_dispatch_delay_s'),
                    'ack_frame_minus_observation_s':(run-frame)/20 if isinstance(run,int) else None,
                    'pre_boundary_age_s':row['elapsed_s']-row['observation']['elapsed_s'],
                    'box_width':box[2]-box[0] if box else None,'box_height':box[3]-box[1] if box else None,
                    'box':box,'image':folder+'/'+row['observation']['image'],
                    'post_image':folder+'/'+row.get('post_effect_observation',row['observation'])['image']})
        episodes.append(es)
    runtime={}
    for game in teacher:
        runtime[game]={}
        for arm in ['before','after']:
            e=[r for r in episodes if r['game']==game and r['arm']==arm]
            aggregate=lambda field:dict(sum((Counter(r[field]) for r in e),Counter()))
            runtime[game][arm]={'cases':e,'first_place_s':summary([r['first_place_s'] for r in e if r['first_place_s'] is not None]),
                'first_wave_s':summary([r['first_wave_s'] for r in e if r['first_wave_s'] is not None]),
                'keys':aggregate('keys'),'commands':aggregate('commands'),'repeated_metric_by_command':aggregate('repeated_metric_by_command'),
                'held_Escape_observations':sum(r['held_Escape_observations'] for r in e)}
    shots={}
    for arm in ['before','after']:
        allshots=[r for r in target_shots if r['arm']==arm];groups={}
        for name,select in [('all',lambda r:True),('fresh',lambda r:r['skill']=='fresh_visible_target'),
            ('cached',lambda r:r['skill']=='cached_visible_target'),('unassociated',lambda r:r['associated'] is False),
            ('associated',lambda r:r['associated'] is True),('unmodified',lambda r:r['skill']=='unmodified')]:
            selected=[r for r in allshots if select(r)]
            groups[name]={'shots':len(selected),'hits':sum(r['hit'] for r in selected),'misses':sum(r['miss'] for r in selected),
                'pre_boundary_age_s':summary([r['pre_boundary_age_s'] for r in selected]),
                'ack_frame_minus_observation_s':summary([r['ack_frame_minus_observation_s'] for r in selected if r['ack_frame_minus_observation_s'] is not None])}
        shots[arm]=groups
    loss={}
    byid={r['id']:r for r in lines(OUT/'input/correction/validation.jsonl')}
    for label in ['before','after']:
        rows=[r for r in load(OUT/f'output/validation-{label}-sft.json')['rows'] if r['origin']=='goal-chain-correction']
        loss[label]={}
        for game in teacher:
            selected=[r for r in rows if r['game']==game];fields={}
            for field in set(k for r in selected for k in r['fields']):
                nll=sum(r['fields'].get(field,{}).get('nll_sum',0) for r in selected)
                tokens=sum(r['fields'].get(field,{}).get('tokens',0) for r in selected)
                fields[field]={'tokens':tokens,'token_ce':nll/tokens if tokens else None,
                    'contribution_to_mean_ce':sum(r['fields'].get(field,{}).get('nll_sum',0)/r['tokens'] for r in selected)/len(selected)}
            kinds={}
            for kind in sorted({byid[r['id']]['kind'] for r in selected}):
                rs=[r for r in selected if byid[r['id']]['kind']==kind]
                kinds[kind]={'rows':len(rs),'mean_ce':mean([r['ce'] for r in rs])}
            actions={}
            for kind,name in sorted({(byid[r['id']]['kind'],byid[r['id']]['target'].get('name')) for r in selected}):
                rs=[r for r in selected if byid[r['id']]['kind']==kind and byid[r['id']]['target'].get('name')==name]
                actions[kind+'/'+name]={'rows':len(rs),'mean_ce':mean([r['ce'] for r in rs])}
            loss[label][game]={'rows':len(selected),'mean_ce':mean([r['ce'] for r in selected]),'fields':fields,'kinds':kinds,'target_actions':actions}
    for label,games in loss.items():
        for game,values in games.items():
            if abs(sum(v['contribution_to_mean_ce'] for v in values['fields'].values())-values['mean_ce'])>1e-5:
                raise ValueError('field decomposition does not conserve reported CE')
    for arm in ['before','after']:
        data=json.loads((OUT/'output/goal-behavior-analysis.json').read_text())['cases']
        cases=[r for r in data if r['game']=='general_target_v1' and r['arm'].startswith(arm+'-')]
        if shots[arm]['all']['hits']!=sum(r['max_hits'] for r in cases) or shots[arm]['all']['misses']!=sum(r['max_misses'] for r in cases):
            raise ValueError('shot attribution does not conserve actual native totals')
    windows={}
    for arm in ['before','after']:
        windows[arm]={}
        for lo,hi in [(0,6),(6,15),(15,40)]:
            selected=[r for r in target_shots if r['arm']==arm and lo<=r['since_start_transition_s']<hi]
            windows[arm][f'{lo}-{hi}']={'shots':len(selected),'hits':sum(r['hit'] for r in selected),
                'misses':sum(r['miss'] for r in selected),'unassociated':sum(r['associated'] is False for r in selected)}
    comparison=load(OUT/'output/comparison.json');valid=[r for r in comparison['games'] if r['normalized_delta'] is not None]
    total=sum(r['normalized_delta'] for r in valid)
    connect=next(r for r in valid if r['game']=='diverse_connect_four_v1')
    proof={'teacher_training':teacher,'runtime':runtime,'target_shots_summary':shots,'correction_validation_loss':loss,
        'teacher_delayed_target_proposals':teacher_next,
        'target_round_windows':windows,'round_window_clock':'relative to recorded menu-to-playing transition, not native target lifetime',
        'loaded_point_head_status':load(OUT/'output/checkpoints/sft-final/policy.json')['stats']['point_head'],
        'overall_score_sample':{'valid_games':len(valid),'summed_game_delta':total,
            'connect_four_delta':connect['normalized_delta'],'connect_four_share_of_net_decrease':connect['normalized_delta']/total},
        'sources':{'trace_zip_sha256':hashlib.sha256((OUT/'output/focus-original-observations.zip').read_bytes()).hexdigest(),
            'correction_manifest_sha256':hashlib.sha256((OUT/'input/correction/manifest.json').read_bytes()).hexdigest()},
        'PPO_enabled':False,'new_training_started':False,'per_shot_deltas_are_execution_aligned_intervals':True,
        'native_hit_miss_totals_verified':True,'loss_field_decomposition_verified':True}
    (dest/'summary.json').write_text(json.dumps(proof,ensure_ascii=False,indent=2),encoding='utf-8')
    for name,rows in [('tower-steps',tower_steps),('target-shots',target_shots),('teacher-delayed-target-proposals',teacher_next)]:
        (dest/(name+'.json')).write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf-8')
        with (dest/(name+'.csv')).open('w',newline='',encoding='utf-8-sig') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    print('GOAL_GAP_AUDIT',len(episodes),'episodes',len(tower_steps),'Tower steps',len(target_shots),'Target shots')


if __name__=='__main__':main()
