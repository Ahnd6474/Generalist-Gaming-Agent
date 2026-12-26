"""Loss-preserving recording -> episode -> situation indexes.

Only public screen text and recorded inputs are used. Segmentation is not a
success filter, replay audit, or a source of invented reasoning/tool targets.
"""
from __future__ import annotations

from bisect import bisect_right
import hashlib
import json
import re
from pathlib import Path

from human_play.paths import HOME


def read_lines(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines() if line.strip()]


def merge_visual_labels(annotation_dir,observations):
    """Keep explicit image annotations separate from OCR evidence/cache."""
    path=Path(annotation_dir)/'visual-labels.jsonl';combined={o['frame_seq']:o for o in observations}
    if path.is_file():
        for label in read_lines(path):
            if label['phase'] not in {'unknown','menu','play','paused','loading','result_success','result_failure','result_end'}:
                raise ValueError('unknown visual phase')
            seq=label['frame_seq']
            combined[seq]={**combined.get(seq,{'frame_seq':seq,'texts':[],'counters':{}}),
                'phase':label['phase'],'visual_annotation':label}
    return sorted(combined.values(),key=lambda o:o['frame_seq'])


def source_signature(folder):
    digest=hashlib.sha256()
    for name in ['session.json','frames.jsonl','events.jsonl']:
        digest.update(name.encode());digest.update((Path(folder)/name).read_bytes())
    return digest.hexdigest()


def describe_screen(game, texts):
    """Interpret explicit visible words/counters; never guess success from points."""
    items=[x for x in texts if x.get('score',1)>=.8]
    joined=' '.join(x['text'] for x in items).lower()
    phase='unknown';counters={}
    if re.search(r'\b(you win|you won|victory|level complete|all pairs)\b',joined):phase='result_success'
    elif re.search(r'\b(game over|you died|defeat|you lose|you lost)\b',joined):phase='result_failure'
    elif re.search(r'\b(time up|time[’\']?s up|round over)\b',joined):phase='result_end'
    elif re.search(r'\b(paused|game paused|resume game)\b',joined):phase='paused'
    elif 'loading' in joined:phase='loading'
    elif ('press space to start' in joined or 'select class' in joined or
          'start game' in joined or 'start run' in joined):phase='menu'
    def nearby(label):
        candidates=[]
        for x in items:
            if x['text'].strip().lower()!=label:continue
            a=x['box'];cx=(a[0]+a[2])/2
            for y in items:
                if not re.fullmatch(r'\d+(?::\d+)?',y['text'].strip()):continue
                b=y['box'];cy=(b[0]+b[2])/2
                # Numeric HUD value directly below/above its label.
                if abs(cx-cy)<max(a[2]-a[0],b[2]-b[0],20) and abs((a[1]+a[3]-b[1]-b[3])/2)<160:
                    candidates.append((abs(cx-cy)+abs(a[1]-b[1]),y['text'].strip()))
        if not candidates:return None
        text=min(candidates)[1]
        return sum(int(n)*60**i for i,n in enumerate(reversed(text.split(':'))))
    if game=='general_memory_v1':
        counters={k:v for k in ['moves','time'] if (v:=nearby(k)) is not None}
        if 'memory match' in joined and phase=='unknown':phase='play'
    elif game=='general_mines_v1':
        if (v:=nearby('time')) is not None:counters['time']=v
        if 'minesweeper' in joined and phase=='unknown':phase='play'
    elif game=='general_target_v1':
        counters={k:v for k in ['score','hits','time'] if (v:=nearby(k)) is not None}
        if 'accuracy' in joined and phase=='unknown':phase='play'
    elif game=='independent_phaser_platformer_v1':
        match=re.search(r'score\s*:?\s*(\d+)',joined)
        if match:counters['score']=int(match[1])
        if match and phase=='unknown':phase='play'
    elif game=='general_pong_v1':
        match=re.search(r'\b(\d+)\s*:\s*(\d+)\b',joined)
        if match:counters['points']=sum(map(int,match.groups()))
        if 'pong' in joined and phase=='unknown':phase='play'
    elif game=='independent_diegeist_v1':
        if 'floor' in joined and ('hp' in joined or 'essence' in joined) and phase=='unknown':phase='play'
    elif game=='independent_pixel_hop_v1':
        if 'crystal caverns' in joined and phase=='unknown':phase='play'
    elif game=='independent_hextris_v1':
        if 'high score' in joined and phase=='unknown':phase='play'
    elif game=='general_tower_v2':
        if 'lives' in joined and phase=='unknown':phase='play'
    # OFF LINE gameplay has only a numeric counter, whereas its menu has text.
    elif game=='off_line' and phase=='unknown' and any(re.fullmatch(r'\d+',x['text']) for x in items):phase='play'
    return {'phase':phase,'counters':counters}


def reset_evidence(game, previous, current):
    a=previous.get('counters',{});b=current.get('counters',{})
    keys={'general_memory_v1':['moves'], 'general_mines_v1':['time'],
          'independent_phaser_platformer_v1':['score'],'general_pong_v1':['points']}.get(game,[])
    for key in keys:
        if key in a and key in b and a[key]>b[key]:return 'visible-'+key+'-reset'
    if game=='general_target_v1':
        if all(k in a and k in b for k in ['hits','time']) and b['hits']<a['hits'] and b['time']>a['time']:
            return 'visible-hits-and-timer-reset'
    return None


def boundary_input(game, left, right, events, frames):
    """Ground a reset interval in a visible restart button/key when possible."""
    lo=left['frame_seq'];hi=right['frame_seq'];candidates=[]
    restart_words=re.compile(r'^(play again|restart|start game|start run|try again|new game)$',re.I)
    buttons=[t['box'] for t in left.get('texts',[]) if restart_words.fullmatch(t['text'].strip()) and t.get('score',1)>=.8]
    menu=left.get('phase') in {'menu','result_failure','result_success'}
    for e in events:
        if not lo<=e.get('view_seq',-1)<hi:continue
        is_restart=False
        if e['kind']=='pointerdown' and e.get('pointer'):
            x,y=e['pointer'];f=next((f for f in frames if f['seq']==e['view_seq']),None)
            if f:
                size=f.get('image_size',[1,1]);view=f['capture_after'].get('viewport',{'width':size[0],'height':size[1]})
                x*=size[0]/view['width'];y*=size[1]/view['height']
                is_restart=any(a<=x<=c and b<=y<=d for a,b,c,d in buttons)
        if e['kind']=='keydown' and not e.get('repeat') and menu:
            allowed={'off_line':['Space'],'independent_pixel_hop_v1':['Enter'],
                     'independent_diegeist_v1':['Enter','z'],
                     'independent_hextris_v1':['Space','Enter']}.get(game,[])
            is_restart=e.get('key') in allowed
        if is_restart:candidates.append(e)
    if len(candidates)==1:
        e=candidates[0]
        # Start at the already visible pre-action image, so the restart action
        # and its observation belong to the new episode together.
        return e['view_seq'],{'method':'visible-control-and-recorded-input','event_id':e['event_id'],
            'uncertainty_frames':[lo,hi],'confidence':'supported'}
    return hi,{'method':'sampled-visible-transition','uncertainty_frames':[lo,hi],
        'confidence':'provisional','candidate_inputs':len(candidates)}


def build_index(meta, frames, events, observations, *, situation_seconds=5):
    observations=sorted(observations,key=lambda x:x['frame_seq'])
    boundaries=[];last=None;seen_play=False;pending_result=None
    for obs in observations:
        phase=obs.get('phase','unknown')
        if phase.startswith('result_') and pending_result is None:pending_result=obs
        if phase=='play':
            reason=None;left=last
            if seen_play and pending_result is not None:
                reason='result-to-new-play';left=pending_result
            elif seen_play and last and last.get('phase')=='menu':reason='menu-to-new-play'
            elif last and last.get('phase')=='play':reason=reset_evidence(meta['game'],last,obs)
            if reason and left:
                seq,proof=boundary_input(meta['game'],left,obs,events,frames)
                # Canvas game-over titles may blink or disappear from OCR.
                # In games that explicitly require a restart key, a missing
                # title by itself cannot create another episode.
                if (meta['game'] in {'independent_pixel_hop_v1','off_line'} and pending_result is not None
                    and proof.get('candidate_inputs')==0):
                    continue
                if not boundaries or seq>boundaries[-1]['frame_seq']:
                    boundaries.append({'frame_seq':seq,'reason':reason,**proof})
            seen_play=True;pending_result=None
        # A pause/unknown/loading sample must not reset the whole game or erase
        # a terminal screen before the next observed play.
        if phase not in {'paused','unknown','loading'}:last=obs
    # Future recordings preserve actual public button click labels. Use those
    # explicit restart clicks directly, without treating a pointer-down alone,
    # an initial Start button, or Pause/Resume as a new episode.
    for event in events:
        ui=event.get('target_ui') or {}
        if (event.get('kind')=='ui_action' and event.get('trusted') is True and not ui.get('disabled')
            and re.fullmatch(r'(restart|play again|new game|try again)',ui.get('text','').strip(),re.I)
            and event.get('view_seq',-1)>0):
            seq=event['view_seq']
            # Replace an inferred reset for the same interval instead of
            # creating a duplicate episode from the same click.
            boundaries=[b for b in boundaries if not b.get('uncertainty_frames',[b['frame_seq']]*2)[0]<=seq<=b.get('uncertainty_frames',[b['frame_seq']]*2)[1]]
            boundaries.append({'frame_seq':seq,'reason':'public-restart-click','method':'recorded-public-ui-click',
                'event_id':event['event_id'],'confidence':'supported','uncertainty_frames':[seq,seq]})
    boundaries=sorted({b['frame_seq']:b for b in boundaries}.values(),key=lambda b:b['frame_seq'])
    if not frames:return {'episodes':[],'situations':[],'boundaries':boundaries,'observations':observations}
    starts=[frames[0]['seq']]+[b['frame_seq'] for b in boundaries if b['frame_seq']>frames[0]['seq']]
    by_seq={f['seq']:f for f in frames};episodes=[];situations=[]
    for i,start in enumerate(starts):
        end=starts[i+1]-1 if i+1<len(starts) else frames[-1]['seq']
        ep_id=f'{meta["id"]}:ep{i:04d}'
        proof=next((b for b in boundaries if b['frame_seq']==start),{'method':'recording-start','confidence':'observed'})
        episode={'id':ep_id,'source_recording':meta['id'],'game':meta['game'],'index':i,
            'start_frame':start,'end_frame':end,'start_s':by_seq[start].get('active_elapsed_s',by_seq[start]['elapsed_wall_s']),
            'end_s':by_seq[end].get('active_elapsed_s',by_seq[end]['elapsed_wall_s']),
            'boundary':proof,'outcome':'unknown','audit_status':'deferred'}
        ends=[o for o in observations if start<=o['frame_seq']<=end and o.get('phase','').startswith('result_')]
        if ends:episode['outcome']=ends[-1]['phase'];episode['outcome_evidence_frame']=ends[-1]['frame_seq']
        episodes.append(episode)
        current=None
        observed_seqs=[o['frame_seq'] for o in observations]
        for frame in frames:
            if not start<=frame['seq']<=end:continue
            oi=bisect_right(observed_seqs,frame['seq'])-1
            obs=observations[oi] if oi>=0 else None
            phase=obs['phase'] if obs and obs['frame_seq']>=start else 'unknown'
            segment=frame.get('active_segment',0)
            t=frame.get('active_elapsed_s',frame['elapsed_wall_s'])
            if current is None or phase!=current['phase'] or segment!=current['active_segment'] or t-current['start_s']>=situation_seconds:
                if current:situations.append(current)
                current={'id':f'{ep_id}:s{len(situations):06d}','episode_id':ep_id,'source_recording':meta['id'],
                    'phase':phase,'start_frame':frame['seq'],'end_frame':frame['seq'],'start_s':t,'end_s':t,
                    'active_segment':segment,'label_available_from_frame':obs['frame_seq'] if obs else None,
                    'observation_frame':frame['seq'],'outcome_frame':frame['seq'],
                    'future_outcome_is_metadata_only':True,'audit_status':'deferred'}
            current.update(end_frame=frame['seq'],end_s=t,outcome_frame=frame['seq'])
        if current:situations.append(current)
    return {'episodes':episodes,'situations':situations,'boundaries':boundaries,'observations':observations}


def load_index(folder,meta,frames,events,annotations=None):
    annotation_dir=Path(annotations or HOME/'annotations')/meta['id']
    manifest=annotation_dir/'segmentation.json'
    observations=[]
    if manifest.is_file():
        spec=json.loads(manifest.read_text(encoding='utf-8'))
        if spec['source_signature']!=source_signature(folder):raise ValueError('segmentation belongs to a different raw recording: '+meta['id'])
        observations=read_lines(annotation_dir/'observations.jsonl')
    else:
        last_stamp=None
        for frame in frames:
            scene=frame['capture_after'].get('public_scene')
            if not scene or scene.get('performance_ms')==last_stamp:continue
            last_stamp=scene.get('performance_ms')
            observations.append({'frame_seq':frame['seq'],'method':'captured-public-dom','texts':scene['texts'],
                **describe_screen(meta['game'],scene['texts'])})
    return build_index(meta,frames,events,merge_visual_labels(annotation_dir,observations))


def locate(index,seq):
    episode=next((e for e in index['episodes'] if e['start_frame']<=seq<=e['end_frame']),None)
    situation=next((s for s in index['situations'] if s['start_frame']<=seq<=s['end_frame']),None)
    return episode,situation


def trajectory_chunks(rows, max_steps=8, max_seconds=5):
    """Real observation/action conversations, never straddling episode/pause/phase.

    Outcome labels/frames remain outside messages. No post-hoc intentions,
    thoughts, hypotheses, memory notes or tool executions are fabricated.
    """
    pending=[];key=None
    def finish():
        first=pending[0];messages=[]
        for row in pending:
            messages.extend(row['messages'])
            messages.append({'role':'assistant','content':json.dumps(row['target'],ensure_ascii=False)})
        return {'id':first['id']+':trajectory','game':first['game'],'source_recording':first['source_recording'],
            'split_group':first['source_recording'],
            'source_episode':first['source_episode'],'situation_id':first['situation_id'],
            'source_rows':[r['id'] for r in pending],'source_events':[r['source_event'] for r in pending],
            'episode_boundary_uncertain':any(r.get('episode_boundary_uncertain') for r in pending),
            'messages':messages,'audit_status':'deferred','native_event_verified':False,'ppo_eligible':False,
            'supervision':'observed-human-actions-only','future_outcome_in_messages':False}
    for row in rows:
        k=(row['source_recording'],row['source_episode'],row['situation_id'],row.get('active_segment',0),
           row['id'] if row.get('episode_boundary_uncertain') else None)
        gap=row.get('active_elapsed_s',0)-pending[0].get('active_elapsed_s',0) if pending else 0
        if pending and (k!=key or len(pending)>=max_steps or gap>max_seconds):
            yield finish();pending=[]
        pending.append(row);key=k
    if pending:yield finish()
