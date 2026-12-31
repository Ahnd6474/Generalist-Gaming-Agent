"""Explicit human-observed SFT input, separate from native-verified teachers.

No success filtering, replay audit, invented tools or changed verification flags.
Raw recordings/converted rows remain intact. This is a bounded sampling view.
"""
from __future__ import annotations
from collections import Counter,defaultdict
import copy
import hashlib
import json
from pathlib import Path
import random
import shutil
from human_input_program import observed_program,project_pointer


SCHEMA='gga-human-observed-sft-v1'


def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def lines(path):return [json.loads(s) for s in Path(path).read_text(encoding='utf-8').splitlines() if s.strip()]


def inside(root,name):
    path=(Path(root)/name).resolve()
    if not path.is_relative_to(Path(root).resolve()) or not path.is_file():raise ValueError('missing/unsafe human input: '+str(name))
    return path


def write_json(path,value):
    Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')


def action_duration(event,future,*,cap_ms=1000):
    """Observed hold until the first actual held-state change, not mouse hover.

    A long observed hold becomes a bounded prefix for the next decision. Future
    states/results never enter the observation. The native motor's 50ms quantum
    remains explicit; raw timing stays available in provenance.
    """
    start=event.get('active_elapsed_s',event.get('performance_ms',0)/1000)
    state=(event.get('keys',[]),event.get('buttons',[]))
    end=start+cap_ms/1000;release_observed=False
    for other in future:
        if other.get('active_segment',0)!=event.get('active_segment',0):break
        t=other.get('active_elapsed_s',other.get('performance_ms',0)/1000)
        if t>=end:break
        if other['kind']=='pause_state' and other.get('paused'):end=t;break
        if other['kind'] in {'keydown','keyup','pointerdown','pointerup','blur'}:
            if (other.get('keys',[]),other.get('buttons',[]))!=state:
                end=t;release_observed=True;break
    measured=max(0,round((end-start)*1000))
    return max(50,min(cap_ms,measured)),{'observed_window_ms':measured,
        'motor_quantum_ms':50,'held_state_change_observed':release_observed,'max_window_ms':cap_ms}


def choose_rows(rows,raw_events,*,per_game=128,per_situation=4,seed=2891000):
    candidates=defaultdict(lambda:defaultdict(list));last_motion={}
    for row in rows:
        event=raw_events[row['source_recording']][row['source_event']]
        kind=event['kind']
        eligible=kind in {'pointerdown','pointerup','keyup','blur','wheel'} or kind=='keydown' and not event.get('repeat')
        # Pong's pointer position is a real controller. Idle cursor movement in
        # other games is still retained in the source, but does not dominate CE.
        if kind=='pointermove' and row['game']=='general_pong_v1':
            key=row['source_episode'];t=row['active_elapsed_s']
            eligible=t-last_motion.get(key,-1e9)>=.25
            if eligible:last_motion[key]=t
        if eligible:candidates[row['game']][row['situation_id']].append(row)
    rng=random.Random(seed);selected=[]
    for game,groups in sorted(candidates.items()):
        pools=[]
        for _,values in sorted(groups.items()):
            buckets=defaultdict(list)
            for row in values:
                kind=raw_events[row['source_recording']][row['source_event']]['kind']
                category='release' if kind in {'keyup','pointerup','blur'} else 'motion' if kind=='pointermove' else 'press'
                buckets[category].append(row)
            for pool in buckets.values():rng.shuffle(pool)
            balanced=[]
            for i in range(per_situation):
                for category in ['release','press','motion']:
                    if i<len(buckets[category]) and len(balanced)<per_situation:balanced.append(buckets[category][i])
            pools.append(balanced)
        rng.shuffle(pools);game_rows=[]
        # Round-robin scenarios instead of taking the first/longest attempt.
        for i in range(per_situation):
            for pool in pools:
                if i<len(pool) and len(game_rows)<per_game:game_rows.append(pool[i])
        selected.extend(game_rows)
    return selected


def prepare(converted,recordings,destination,*,per_game=128,per_situation=4,seed=2891000):
    converted=Path(converted).resolve();recordings=Path(recordings).resolve();destination=Path(destination).resolve()
    destination.mkdir(parents=True,exist_ok=False)
    original=lines(converted/'train.jsonl');episodes={e['id']:e for e in lines(converted/'episodes.jsonl')}
    raw_events={};frames={};raw_proofs={}
    for source in sorted({r['source_recording'] for r in original}):
        folder=recordings/source
        events=lines(folder/'events.jsonl');raw_events[source]={e['event_id']:e for e in events}
        frames[source]=lines(folder/'frames.jsonl')
        raw_proofs[source]={n:sha(folder/n) for n in ['session.json','frames.jsonl','events.jsonl']}
    selected=choose_rows(original,raw_events,per_game=per_game,per_situation=per_situation,seed=seed)
    values=[];files={};event_lists={s:list(d.values()) for s,d in raw_events.items()}
    def picture(source,path,relative=None):
        src=inside(source,path);relative=relative or path;target=destination/relative;target.parent.mkdir(parents=True,exist_ok=True)
        if relative not in files:shutil.copyfile(src,target);files[relative]=sha(target)
        return {'type':'image','path':relative}
    for raw in selected:
        row=copy.deepcopy(raw);source=row['source_recording'];event=raw_events[source][row['source_event']]
        state=json.loads(row['messages'][0]['content'][0]['text']);ep=episodes[row['source_episode']]
        target=row['target']
        if event['kind']!='wheel':
            from gga.protocol import normalize_key
            frame=next(f for f in frames[source] if f['seq']==row['source_view_seq'])
            css=frame['capture_after'].get('viewport',{'width':state['game']['width'],'height':state['game']['height']})
            def point(e):
                return project_pointer(e.get('pointer'),css,(state['game']['width'],state['game']['height']))
            target,proof=observed_program(event,
                (e for e in event_lists[source] if e['event_id']>event['event_id'] and
                 ep['start_frame']<=e.get('view_seq',-1)<=ep['end_frame']),point=point,normalize_key=normalize_key,
                 previous_held=state.get('held'))
        else:
            proof={'source':'observed-wheel-input'}
            frame=next(f for f in frames[source] if f['seq']==row['source_view_seq'])
            css=frame['capture_after'].get('viewport',{'width':state['game']['width'],'height':state['game']['height']})
            pointer=event.get('pointer')
            if pointer is None:raise ValueError('wheel has no observed pointer; preserve source and supply alignment before SFT')
            target['args'].update(x=round(pointer[0]*state['game']['width']/css['width']),
                                  y=round(pointer[1]*state['game']['height']/css['height']))
        goal=state.pop('memory','')
        state.update(memory={},active_agent='main',remaining_internal_calls=4,
                     allowed_callees=['perceive','coach','critic','skill'])
        if goal:state['task']=goal
        parts=[{'type':'text','text':json.dumps(state,ensure_ascii=False)}]
        past=[]
        if not row.get('episode_boundary_uncertain'):
            valid=[f for f in frames[source] if ep['start_frame']<=f['seq']<row['source_view_seq']
                and f.get('active_segment',0)==row.get('active_segment',0)]
            for ago in [8.,1.]:
                candidates=[f for f in valid if f.get('active_elapsed_s',f['elapsed_wall_s'])<=row['active_elapsed_s']-ago]
                if candidates and candidates[-1]['seq'] not in [f['seq'] for f in past]:past.append(candidates[-1])
        for frame in past:
            t=frame.get('active_elapsed_s',frame['elapsed_wall_s'])
            parts.append({'type':'text','text':f'Screenshot at game time {t:.3f}s (earlier observation, same attempt)'})
            parts.append(picture(recordings/source,frame['image'],f'images/{source}/{Path(frame["image"]).name}'))
        current=next(p for p in row['messages'][0]['content'] if p['type']=='image')
        parts.extend([{'type':'text','text':f'Screenshot at game time {row["active_elapsed_s"]:.3f}s (current observation)'},picture(converted,current['path'])])
        row.update(messages=[{'role':'user','content':parts}],target=target,kind='human_observed_action_window',
            human_observed_input=True,native_event_verified=False,ppo_eligible=False,audit_status='deferred',
            supervision={**row['supervision'],'kind':'human_observed_action_window','native_game_effect_verified':False,
                'timing':proof,'earlier_frames':[f['seq'] for f in past],'future_results_in_prompt':False,
                'human_used_agent_tools':False})
        values.append(row)
    target=destination/'train.jsonl';target.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in values),encoding='utf-8');files['train.jsonl']=sha(target)
    report={'schema':SCHEMA,'preparer_sha256':sha(__file__),'input_program_sha256':sha(Path(__file__).with_name('human_input_program.py')),
        'input_representation':'observed-state-transitions-v2','rows':len(values),'games':dict(Counter(r['game'] for r in values)),
        'source_recordings':len(raw_proofs),'source_raw_files_sha256':raw_proofs,
        'source_converted_manifest_sha256':sha(converted/'manifest.json'),'files_sha256':files,
        'sampling':{'per_game':per_game,'per_situation':per_situation,'seed':seed,'success_filter':False},
        'human_observed_inputs_are_not_native_verified':True,'native_event_verified':False,'audit_status':'deferred',
        'original_recordings_modified':False,'ppo_eligible':False,'data_audit_performed':False}
    write_json(destination/'manifest.json',report)
    return report


def load_human(root,*,allow_human_observed_inputs=False,expected_manifest_sha=None):
    if not allow_human_observed_inputs:raise ValueError('explicit human-observed input authorization required')
    root=Path(root);manifest=inside(root,'manifest.json')
    if expected_manifest_sha and sha(manifest)!=expected_manifest_sha:raise ValueError('human manifest differs')
    spec=json.loads(manifest.read_text(encoding='utf-8'))
    if spec['schema']!=SCHEMA:raise ValueError('not a human-observed SFT bundle')
    for name,expected in spec['files_sha256'].items():
        if sha(inside(root,name))!=expected:raise ValueError('human input changed: '+name)
    rows=lines(root/'train.jsonl')
    if len(rows)!=spec['rows'] or not rows:raise ValueError('human input count differs')
    for row in rows:
        if row.get('human_observed_input') is not True or row.get('native_event_verified') is not False or row.get('ppo_eligible') is not False:
            raise ValueError('human observation provenance must remain explicit')
        if row['supervision']['future_results_in_prompt'] is not False:raise ValueError('future result in human prompt')
        for m in row['messages']:
            for p in m['content']:
                if p['type']=='image' and p['path'] not in spec['files_sha256']:raise ValueError('unpinned human image')
    return rows,spec
