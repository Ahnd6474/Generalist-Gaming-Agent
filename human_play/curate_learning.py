"""Evidence-based curation of an existing, representation-checked human bundle.

No loss/causality label is inferred merely from an eventual game failure.
Uncertain actions remain in review, and originals are never overwritten.
"""
from bisect import bisect_left, bisect_right
from collections import Counter
import copy
import json
from pathlib import Path
import re
import shutil

import numpy as np
from PIL import Image

from human_play.paths import ROOT, HOME, configure_runtime
configure_runtime()
from human_sft_data import lines, inside, sha
from human_mined_data import load_mined
from human_play.mine_learning import dump, write_rows, phase_evidence


def release_only(row):
    return row['target']['name'] == 'sequence' and all(not s['keys'] and not s['buttons']
        for s in row['target']['args']['steps'])


def point(row):
    if row['supervision']['raw_event_kind'] != 'pointerdown': return None
    return next(((s['x'], s['y']) for s in row['target']['args'].get('steps', []) if 'x' in s), None)


def covered_key(row, event):
    return row['source_recording'], row['source_episode'], event


def terminal_recovery(row, texts):
    p = point(row)
    if p:
        return any(re.search(r'\b(restart|play again|retry|try again|new game)\b', t['text'], re.I)
            and t['box'][0]-12 <= p[0] <= t['box'][2]+12 and t['box'][1]-12 <= p[1] <= t['box'][3]+12 for t in texts)
    keys = {k for s in row['target']['args'].get('steps', []) for k in s['keys']}
    description = json.loads(row['messages'][0]['content'][0]['text'])['game']['controls'].lower()
    return any(re.search(r'\b'+re.escape(k.lower())+r'(?:\s+key)?\s+(?:to\s+)?(?:restart|retry|start|continues after death)',description)
        for k in keys)


def text_signature(row):
    text = row['target']['result']['summary']
    # Collapse digit/coordinate jitter for semantic quota, but keep original
    # target coordinates and exact wording in retained examples.
    return row['game'], row['role'], re.sub(r'\d+', '#', text.lower())


def target_contains(path, xy):
    """Visible red target geometry only; this does not prove a recorded hit."""
    with Image.open(path) as im: a = np.asarray(im.convert('RGB'))
    h, w = a.shape[:2]; rgb = a.astype(np.int16)
    mask = (rgb[:,:,0] > 160) & (rgb[:,:,0]-rgb[:,:,1] > 28) & (rgb[:,:,0]-rgb[:,:,2] > 28)
    mask[:int(h*.13)] = False
    scale=4; ph=(-h)%scale; pw=(-w)%scale
    small=np.pad(mask,((0,ph),(0,pw))).reshape((h+ph)//scale,scale,(w+pw)//scale,scale).max(axis=(1,3))
    seen=np.zeros_like(small); boxes=[]
    for y,x in zip(*np.nonzero(small)):
        if seen[y,x]: continue
        stack=[(y,x)]; seen[y,x]=True; xs=[]; ys=[]
        while stack:
            yy,xx=stack.pop();xs.append(xx);ys.append(yy)
            for dy in [-1,0,1]:
                for dx in [-1,0,1]:
                    ny,nx=yy+dy,xx+dx
                    if 0<=ny<small.shape[0] and 0<=nx<small.shape[1] and small[ny,nx] and not seen[ny,nx]:
                        seen[ny,nx]=True;stack.append((ny,nx))
        left,right=min(xs)*scale,(max(xs)+1)*scale;top,bottom=min(ys)*scale,(max(ys)+1)*scale
        width,height=right-left,bottom-top
        if len(xs)>=6 and min(width,height)>=12 and .6<width/height<1.6:
            boxes.append([int(left),int(top),int(right),int(bottom)])
    matches=[b for b in boxes if ((xy[0]-(b[0]+b[2])/2)/max(1,(b[2]-b[0])/2))**2
        +((xy[1]-(b[1]+b[3])/2)/max(1,(b[3]-b[1])/2))**2 <= 1.1]
    return bool(matches), boxes


def decide(row, evidence, covered):
    """Return training/review/exclude with auditable, non-causal reasons."""
    event=row['supervision']['raw_event_kind']
    if event=='blur': return 'exclude','window_focus_event'
    if covered_key(row,row['source_event']) in covered: return 'exclude','release_or_transition_already_in_retained_gesture'
    if row['target']['name']=='scroll': return 'review','page_scroll_not_confirmed_as_game_control'
    if evidence.get('stalled_recording'): return 'review','recording_never_progressed_beyond_initial_tower_state'
    if row['supervision']['timing'].get('terminal_state_persists'):
        return 'review','censored_hold_requires_closed_loop_release_context'
    if evidence.get('non_game_control'): return 'exclude','pause_sound_or_speed_control'
    if release_only(row):
        state=json.loads(row['messages'][0]['content'][0]['text'])
        if not state.get('held',{}).get('keys') and not state.get('held',{}).get('buttons'):
            return 'exclude','empty_release_when_observation_already_has_no_held_input'
        return 'train','observed_release_from_held_state'
    if evidence.get('terminal'):
        if evidence.get('recovery'): return 'train','documented_restart_input_on_visible_terminal_screen'
        return 'review','input_on_terminal_screen_without_confirmed_restart'
    if evidence.get('near_failure'): return 'review','near_observed_failure_causality_unknown'
    if evidence.get('repeated'): return 'exclude','identical_observation_and_action_duplicate'
    if row['game']=='general_target_v1' and point(row):
        if evidence.get('visible_target'): return 'train','click_intersects_visible_target_not_hit_certification'
        return 'review','click_not_grounded_in_detected_target'
    if point(row) and row['game'] in {'general_memory_v1','general_mines_v1','general_tower_v2'}:
        if evidence.get('isolated') and evidence.get('visible_change'): return 'train','isolated_input_followed_by_local_visual_change'
        return 'review','click_effect_missing_or_other_inputs_intervened'
    return 'train','observed_active_control_not_optimality_label'


def build(source=HOME/'sft/mined-learning-v2', out=HOME/'sft/curated-learning-v3'):
    source=Path(source);out=Path(out)
    if out.exists(): raise FileExistsError('use a fresh output; preserve existing datasets')
    rows=[];aux=[]
    for split in ['train','validation']:
        rs,_=load_mined(source/'actor',split=split,allow_human_observed_inputs=True);rows+=rs
        rs,_=load_mined(source/'auxiliary',split=split,allow_ocr_supervision=True);aux+=rs
    records={}; raw_hashes={}
    source_manifest=json.loads((source/'actor/manifest.json').read_text())
    for recording in sorted({r['source_recording'] for r in rows}):
        folder=HOME/'recordings'/recording; frames=lines(folder/'frames.jsonl');events=lines(folder/'events.jsonl')
        obs=lines(HOME/'annotations'/recording/'observations.jsonl')
        records[recording]={'folder':folder,'frames':frames,'frame_map':{f['seq']:f for f in frames},
            'events':events,'event_map':{e['event_id']:e for e in events},'obs':obs,
            'obs_seqs':[o['frame_seq'] for o in obs], 'starts':[f['capture_before']['performance_ms'] for f in frames]}
        raw_hashes[recording]={n:sha(folder/n) for n in ['session.json','frames.jsonl','events.jsonl']}
        if raw_hashes[recording]!=source_manifest['source_raw_files_sha256'][recording]:
            raise ValueError('raw evidence differs from pinned source recording')
    episodes={e['id']:e for e in lines(HOME/'converted/episodes-20261226-v1/episodes.jsonl')}
    covered=set();seen=set();accepted=[];review=[];excluded=[];ledger=[]
    for row in sorted(rows,key=lambda r:(r['source_recording'],r['source_event'])):
        rec=records[row['source_recording']]; event=rec['event_map'][row['source_event']]
        oi=bisect_right(rec['obs_seqs'],row['source_view_seq'])-1
        obs=rec['obs'][oi] if oi>=0 else {};texts=obs.get('texts',[])
        recent=obs and row['active_elapsed_s']-obs['active_s']<=2
        explicit=phase_evidence([t for t in texts if t.get('score',0)>=.95]) if recent else None
        evidence={'terminal':bool(explicit and explicit[0].startswith('result_')),
            'stalled_recording':row['source_recording']=='20261226T032605-9a90cd4073',
            'phase_annotation_frame':obs.get('frame_seq'),'individual_causal_effect_verified':False}
        evidence['recovery']=terminal_recovery(row,texts) if evidence['terminal'] else False
        p=point(row)
        evidence['non_game_control']=bool(p and recent and any(re.fullmatch(r'pause|resume|sfx\s*(?:on|off)|siege\s*(?:on|off)|[124][×x]',t['text'].strip(),re.I)
            and t['box'][0]<=p[0]<=t['box'][2] and t['box'][1]<=p[1]<=t['box'][3] for t in texts))
        next_failure=next((o for o in rec['obs'][oi+1:] if o['active_s']>=row['active_elapsed_s'] and
            phase_evidence(o.get('texts',[])) and phase_evidence(o.get('texts',[]))[0]=='result_failure'),None)
        evidence['near_failure']=bool(next_failure and next_failure['active_s']-row['active_elapsed_s']<=1.)
        image_parts=[p for m in row['messages'] for p in m['content'] if p['type']=='image']
        current=inside(source/'actor',image_parts[-1]['path'])
        signature=(row['split'],sha(current),json.dumps(row['target'],sort_keys=True),json.dumps(json.loads(row['messages'][0]['content'][0]['text']).get('held'),sort_keys=True))
        evidence['repeated']=signature in seen
        if p and row['game']=='general_target_v1':
            evidence['visible_target'],evidence['detected_target_boxes']=target_contains(current,p)
        if p and row['game'] in {'general_memory_v1','general_mines_v1','general_tower_v2'}:
            end=event['performance_ms']+max(row['supervision']['timing'].get('observed_window_ms',0),
                sum(s['duration_ms'] for s in row['target']['args'].get('steps',[])))+80
            fi=bisect_left(rec['starts'],end)
            if fi<len(rec['frames']):
                after=rec['frames'][fi]
                allowed=set(row['supervision']['timing'].get('observed_transition_event_ids',[]))|{event['event_id']}
                extras=[e['event_id'] for e in rec['events'] if event['performance_ms']<e['performance_ms']<=after['capture_after']['performance_ms']
                    and e['kind'] in {'keydown','keyup','pointerdown','pointerup','pointermove','wheel','blur'} and e['event_id'] not in allowed]
                evidence.update(after_frame=after['seq'],other_input_events=extras,
                    isolated=not extras and after.get('active_segment',0)==row.get('active_segment',0)
                        and after['seq']<=episodes[row['source_episode']]['end_frame']
                        and after['capture_before']['performance_ms']-end<=600)
                after_path=inside(rec['folder'],after['image'])
                with Image.open(current) as a,Image.open(after_path) as b:
                    if a.size==b.size:
                        radius=max(24,round(a.width*.025));x,y=map(round,p)
                        box=(max(0,x-radius),max(0,y-radius),min(a.width,x+radius),min(a.height,y+radius))
                        if box[2]>box[0] and box[3]>box[1]:
                            delta=np.max(np.abs(np.asarray(a.convert('RGB').crop(box)).astype(np.int16)-np.asarray(b.convert('RGB').crop(box)).astype(np.int16)),axis=2)
                            evidence['changed_pixel_fraction']=float((delta>25).mean())
                            evidence['visible_change']=evidence['changed_pixel_fraction']>=.02
        status,reason=decide(row,evidence,covered)
        entry={'id':row['id'],'game':row['game'],'source_recording':row['source_recording'],'source_event':row['source_event'],
            'split':row['split'],'status':status,'reason':reason,'evidence':evidence}
        ledger.append(entry)
        if status=='train':
            cleaned=copy.deepcopy(row);cleaned['curation']={'status':'selected-action-demonstration','reason':reason,
                'optimality_verified':False,'individual_causal_effect_verified':False}
            # Do not condition cleaned targets on earlier rejected actions.
            state=json.loads(cleaned['messages'][0]['content'][0]['text']);state['recent_requests_not_confirmed_execution']=[]
            cleaned['messages'][0]['content'][0]['text']=json.dumps(state,ensure_ascii=False)
            cleaned['supervision']['past_input_context']=0
            accepted.append(cleaned);seen.add(signature)
            covered.update(covered_key(row,eid) for eid in row['supervision']['timing'].get('observed_transition_event_ids',[]))
        elif status=='review': review.append(entry)
        else: excluded.append(entry)
        if len(ledger)%500==0:
            print('CURATION_PROGRESS',len(ledger),dict(Counter(e['status'] for e in ledger)),flush=True)
    aux_kept=[];aux_seen=Counter();aux_ledger=[]
    for row in aux:
        key=(row['split'],*text_signature(row));limit=3 if row['role']=='critic' else 2
        if aux_seen[key]>=limit:
            aux_ledger.append({'id':row['id'],'reason':'repeated_semantic_ocr_template'});continue
        aux_seen[key]+=1;aux_kept.append(row)
    out.mkdir(parents=True)
    source_build=json.loads((source/'build-report.json').read_text())
    for category,kept in [('actor',accepted),('auxiliary',aux_kept)]:
        folder=out/category;folder.mkdir();spec=json.loads((source/category/'manifest.json').read_text());files={}
        for row in kept:
            for message in row['messages']:
                for part in message['content']:
                    if part['type']!='image' or part['path'] in files:continue
                    name=part['path'];src=inside(source/category,name);dst=folder/name;dst.parent.mkdir(parents=True,exist_ok=True)
                    shutil.copyfile(src,dst);files[name]=sha(dst)
        for split in ['train','validation']:
            write_rows(folder/(split+'.jsonl'),[r for r in kept if r['split']==split]);files[split+'.jsonl']=sha(folder/(split+'.jsonl'))
        spec.update(rows=sum(r['split']=='train' for r in kept),validation_rows=sum(r['split']=='validation' for r in kept),
            games=dict(Counter(r['game'] for r in kept if r['split']=='train')),
            validation_games=dict(Counter(r['game'] for r in kept if r['split']=='validation')),files_sha256=files,
            curation_source_manifest_sha256=sha(source/category/'manifest.json'),curator_sha256=sha(Path(__file__)))
        dump(folder/'manifest.json',spec)
    report={**source_build,'schema':'gga-curated-human-learning-v1','source_bundle':str(source.relative_to(ROOT)),
        'actor_train':sum(r['split']=='train' for r in accepted),'actor_validation':sum(r['split']=='validation' for r in accepted),
        'actor_games':dict(Counter(r['game'] for r in accepted if r['split']=='train')),
        'actor_validation_games':dict(Counter(r['game'] for r in accepted if r['split']=='validation')),
        'auxiliary_train':sum(r['split']=='train' for r in aux_kept),'auxiliary_validation':sum(r['split']=='validation' for r in aux_kept),
        'actor_rows_with_past_actions':0,'actor_observed_release_programs':sum(r['supervision']['timing'].get('release_observed',False) for r in accepted),
        'actor_target_kinds':dict(Counter(r['target']['name'] for r in accepted)),
        'auxiliary_roles':dict(Counter(r['role'] for r in aux_kept)),
        'curation_decisions':dict(Counter(e['status'] for e in ledger)),
        'input_actor_rows':len(rows),'input_auxiliary_rows':len(aux),
        'curation_reasons':dict(Counter(e['reason'] for e in ledger)),
        'auxiliary_duplicates_removed':len(aux_ledger),'optimality_verified':False,
        'source_builder':'human_play/curate_learning.py',
        'artifact_manifest_sha256':{c:sha(out/c/'manifest.json') for c in ['actor','auxiliary']}}
    write_rows(out/'curation-ledger.jsonl',ledger);write_rows(out/'review.jsonl',review)
    write_rows(out/'excluded-actions.jsonl',excluded);write_rows(out/'auxiliary-excluded.jsonl',aux_ledger)
    for recording,expected in raw_hashes.items():
        assert all(sha(HOME/'recordings'/recording/n)==digest for n,digest in expected.items())
    dump(out/'build-report.json',report)
    print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)
    return report


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,default=HOME/'sft/curated-learning-v3')
    build(out=parser.parse_args().out)
