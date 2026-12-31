"""Outcome-supported, per-game human action units from saved recordings.

No replay, native/hidden state, generated teacher actions, policy training or
network access. Original gesture timelines and closed-loop held prefixes are
preserved. Future outcome evidence selects rows but is excluded from prompts.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import copy
import hashlib
import html
import json
import math
from pathlib import Path
import shutil

import numpy as np
from PIL import Image

from human_play.paths import ROOT, HOME, configure_runtime
configure_runtime()
from human_play.tower_bursts import Recording, held, compile_sequence, dump, write_rows, INPUT_EVENTS
from human_play.game_evidence import Evidence, target_at
from human_sft_data import sha, lines
from human_input_program import project_pointer

CLICK_GAMES = {'general_target_v1', 'general_memory_v1', 'general_mines_v1'}
KEYS = {
    'general_pong_v1': {'ArrowUp', 'ArrowDown', 'w', 's', 'W', 'S', 'Enter'},
    'independent_diegeist_v1': {'ArrowUp','ArrowDown','ArrowLeft','ArrowRight','w','a','s','d','W','A','S','D','q','e','r','f'},
    'independent_hextris_v1': {'ArrowLeft','ArrowRight','ArrowDown','a','d','s'},
    'independent_phaser_platformer_v1': {'ArrowLeft','ArrowRight','Space',' '},
    'independent_pixel_hop_v1': {'ArrowLeft','ArrowRight','ArrowUp','a','d','w','A','D','W','Space',' '},
    'off_line': {'ArrowUp','ArrowDown','ArrowLeft','ArrowRight','Space',' '},
}


def control_window(rec, start, end, *, motion=False):
    """Observed state prefix; a held endpoint remains held, never auto-released."""
    before = rec.before(start)
    if before is None:raise ValueError('no completed pre-action frame')
    episode = rec.episode(before)
    if episode is None or start < episode['start_s'] or end > episode['end_s']:
        raise ValueError('episode boundary')
    events = [e for e in rec.events if e['kind'] in INPUT_EVENTS and not e.get('recorder_control') and not e.get('recorder_paused')]
    prior = [e for e in events if e['t'] <= start]
    if not prior:raise ValueError('no observed input-state anchor')
    anchor = prior[-1]
    later = [e for e in events if start < e['t'] <= end]
    if any(e['kind'] in {'blur','wheel'} for e in later):raise ValueError('focus/scroll inside action window')
    all_events = [anchor, *later]
    if len({e.get('active_segment', 0) for e in all_events}) != 1:raise ValueError('pause boundary')
    if len({tuple(e['viewport'][k] for k in ['width','height']) for e in all_events}) != 1:raise ValueError('resize boundary')
    states = []; current = None
    for i, e in enumerate(all_events):
        state = {'keys': list(held(e)[0]), 'buttons': list(held(e)[1])}
        if set(state['keys'])-KEYS.get(rec.meta['game'], set()):raise ValueError('non-game/pause/menu keys')
        if motion or state['buttons']:
            if e['kind'].startswith('pointer') and (i > 0 or abs(e['t']-start) < .001):
                point = project_pointer(e.get('pointer'), e['viewport'], before['image_size'])
                if point:state.update(point)
        if current == state:continue
        states.append((start if i == 0 else e['t'], state)); current = state
    if not states:raise ValueError('empty input timeline')
    steps = []
    for i, (t, state) in enumerate(states):
        next_t = states[i+1][0] if i+1 < len(states) else end
        step = dict(state); step['duration_ms'] = max(0, round((next_t-t)*1000))
        if state['keys'] or state['buttons']:step['duration_ms'] = max(50, step['duration_ms'])
        steps.append(step)
    if not any(s['keys'] or s['buttons'] or 'x' in s for s in steps):raise ValueError('independent idle/release window')
    target = {'op':'tool','name':'sequence','args':{'steps':steps}}
    if len(steps) > 14 or len(json.dumps(target,separators=(',',':'))) > 1400:raise ValueError('output budget')
    return {'start_s':start,'end_s':end,'events':[e for e in events if start <= e['t'] <= end],
        'anchor_event_id':anchor['event_id'],'target':target,'closed':not bool(steps[-1]['keys'] or steps[-1]['buttons'])}


def candidate_windows(rec):
    if rec.meta['game'] in CLICK_GAMES:
        # The original capture=True blur listener also catches an element
        # losing focus. Pair actual trusted pointerdown/up rather than treating
        # every blur as a physical mouse release. Only immediate (<10ms)
        # ambiguous focus events inside a complete short pointer pair may be
        # omitted; visible positive outcomes are still required downstream.
        for i, event in enumerate(rec.events):
            if event['kind']!='pointerdown':continue
            end=None
            for later in rec.events[i+1:]:
                if later['t']-event['t']>1.5:break
                if later['kind']=='pointerdown':break
                if later['kind']=='pointerup' and later.get('button',0)==event.get('button',0):end=later;break
            if end is None:
                yield {'start_s':event['t'],'end_s':event['t'],'events':[event]},'no actual matching pointerup';continue
            raw=[e for e in rec.events[i:] if e['t']<=end['t'] and e['event_id']<=end['event_id']]
            blurs=[e for e in raw if e['kind']=='blur']
            if any(e['t']-event['t']>.01 for e in blurs):
                yield {'start_s':event['t'],'end_s':end['t'],'events':raw},'non-immediate or unresolved focus loss';continue
            unit={'events':[e for e in raw if e['kind']!='blur'],'closed':True,'start_s':event['t'],'end_s':end['t'],
                'ambiguous_immediate_blur_ids':[e['event_id'] for e in blurs]}
            try:
                before=rec.before(unit['start_s'])
                if before is None:raise ValueError('no completed pre-action frame')
                target=compile_sequence([unit],before['image_size'])
                yield {**unit,'target':target,'anchor_event_id':unit['events'][0]['event_id']},None
            except ValueError as error:yield unit,str(error)
        return
    # Grid windows retain complete physical state transitions inside each
    # prefix. A prefix cut through a long hold is explicitly marked as such.
    step = .35 if rec.meta['game']=='general_pong_v1' else .75
    for i in range(math.ceil(rec.frames[-1]['t']/step)):
        start=i*step+.3;end=min(start+step,rec.frames[-1]['t']-.1)
        if end-start < .15:continue
        try:yield control_window(rec,start,end,motion=rec.meta['game']=='general_pong_v1'),None
        except ValueError as error:yield {'start_s':start,'end_s':end,'events':[]},str(error)


def public_terminal(value):
    o=value.get('past_ocr')
    return bool(o and value['time_s']-o['active_s'] < 1.2 and o.get('phase','').startswith('result_'))


def public_failure(value):
    o=value.get('past_ocr')
    return bool(o and value['time_s']-o['active_s']<1.2 and o.get('phase')=='result_failure')


def episode_safe(rec, start, end):
    first=rec.before(start);last=rec.after(end)
    if first is None:return False
    a,b=rec.episode(first),rec.episode(last)
    if not a or not b or a['id']!=b['id']:return False
    # Provisional resets have an uncertainty band, not an exact reset point.
    bounds=HOME/'annotations'/rec.id/'boundaries.jsonl'
    for boundary in lines(bounds) if bounds.exists() else []:
        if boundary.get('confidence')!='provisional':continue
        low,high=boundary.get('uncertainty_frames',[boundary['frame_seq']]*2)
        if first['seq'] <= high+3 and last['seq'] >= max(0,low-3):return False
    return first.get('active_segment',0)==last.get('active_segment',0)


def positive_score(rec, unit, before, after):
    b=before['numbers'].get('score');a=after['numbers'].get('score')
    if b is None or a is None or not 0 < a-b <= 5000:return None
    if rec.meta['game']=='off_line' and not (before.get('live_court') and after.get('live_court')):return None
    return {'type':'visible_score_progress','score_before':b,'score_after':a,'delta':a-b,
        'causal_credit':'associated observed control window; not a counterfactual action effect'}


def card_index(point):
    if point is None:return None
    x,y=point;col=round((x-1115)/216);row=round((y-573)/216)
    if 0 <= row < 4 and 0 <= col < 4 and abs(x-(1115+216*col))<96 and abs(y-(573+216*row))<96:return row*4+col
    return None


def navigation_translation(rec, first, last):
    """Camera-relative floor translation from public pixels, not hidden x/y."""
    def patch(f):
        with Image.open(rec.folder/f['image']) as im:return np.asarray(im.convert('L').crop((900,200,1900,1100)).resize((62,56)),dtype=float)
    a,b=patch(first),patch(last); center=a[5:-5,5:-5];base=float(np.abs(center-b[5:-5,5:-5]).mean());best=(base,0,0)
    for dy,dx in [(0,-4),(0,-2),(0,2),(0,4),(-4,0),(-2,0),(2,0),(4,0)]:
        cost=float(np.abs(center-b[5+dy:51+dy,5+dx:57+dx]).mean())
        if cost<best[0]:best=(cost,dx*16,dy*16)
    return [best[1],best[2]] if base>2 and best[0]<base*.6 else None


def split_candidates(game, rows, rec):
    """Whole attempts if possible; otherwise purged within-record time blocks."""
    groups=defaultdict(list)
    for row in rows:groups[row['source_episode']].append(row)
    ordered=sorted(groups,key=lambda key:min(r['start_s'] for r in groups[key]))
    if len(ordered)>=2:
        n=max(1,round(len(ordered)*.2));validation=set(ordered[-n:])
        for row in rows:
            row['split']='validation' if row['source_episode'] in validation else 'train'
            ep=next(e for e in rec.episodes if e['id']==row['source_episode'])
            row['split_group']=row['source_episode'];row['split_lower_s']=ep['start_s']
        return {'method':'whole-attempt-holdout-within-one-recording','train_groups':ordered[:-n],
            'validation_groups':ordered[-n:],'independent_recording':False,
            'limitation':'same recording/player/style; source was used in previous mixed SFT'}
    if not rows:return {'method':'no-supported-labels','independent_recording':False}
    # Purge uses the full outcome interval and previous-context horizon.
    values=sorted(rows,key=lambda r:r['start_s']);cut=values[max(1,int(len(values)*.75))-1]['start_s']
    # Twelve seconds separate even the validation's earliest possible public
    # context from the last training outcome; actions begin two seconds later.
    val_start=cut+14.;eligible=[r for r in values if r['start_s']>=val_start]
    if not eligible:
        val_start=values[-1]['start_s'];cut=val_start-14.
    for row in values:
        if row['outcome_end_s']<=cut:
            row.update(split='train',split_group=rec.id+':earlier-block',split_lower_s=0.)
        elif row['start_s']>=val_start:
            row.update(split='validation',split_group=rec.id+':later-block',split_lower_s=val_start-2.)
        else:row['split']='embargo'
    return {'method':'purged-temporal-holdout-within-one-attempt','train_outcomes_end_by_s':cut,
        'validation_actions_start_s':val_start,'validation_context_start_s':val_start-2.,'embargo_seconds':val_start-2.-cut,
        'independent_recording':False,'limitation':'same evolving game state; conditional diagnostic validation, not independent generalization; source previously used in mixed SFT'}


def memory_history(rec, t, lower_s):
    """Only earlier public faces; reset at attempt/split boundaries."""
    cache_key=(rec.id,round(t,2),round(lower_s,2))
    if cache_key in memory_history.cache:return memory_history.cache[cache_key]
    progress_key=(rec.id,round(lower_s,2))
    progress=memory_history.progress.get(progress_key)
    if progress is None or t<progress['last_t']:
        progress={'last_t':-1,'last_sample':-99,'cells':{},'prototypes':[]}
        memory_history.progress[progress_key]=progress
    previous=[]
    last_sample=progress['last_sample']
    for f in rec.frames:
        if f['end_t']>t:break
        if f['end_t']<=progress['last_t'] or f['t']<lower_s or f['t']-last_sample<.45:continue
        last_sample=f['t'];previous.append(f)
    # Keep a bounded timeline of actual visible card-face descriptors. This is
    # host-side public perception, not a claim that the human wrote agent notes.
    cells=progress['cells'];prototypes=progress['prototypes']
    for f in previous:
        with Image.open(rec.folder/f['image']) as image:a=np.asarray(image.convert('RGB'),dtype=np.int16)
        for row in range(4):
            for col in range(4):
                x,y=1115+216*col,573+216*row;q=a[y-53:y+53:3,x-53:x+53:3]
                lo,hi=q.min(2),q.max(2);ink=(hi-lo>55)&(lo<160)
                if int(ink.sum())<30:continue
                bits=np.asarray(Image.fromarray(ink.astype('uint8')*255).resize((20,20)))>127
                distances=[float((bits!=p).mean()) for p in prototypes]
                if distances and min(distances)<.12:identity=int(np.argmin(distances))
                else:identity=len(prototypes);prototypes.append(bits)
                cells[str(row*4+col)]={'visual_face_id':f'face_{identity}','last_seen_frame':f['seq'],'last_seen_s':f['t']}
    progress.update(last_t=t,last_sample=last_sample)
    result={'source':'past public screenshot descriptors; no hidden board identities', 'cards':copy.deepcopy(cells)}
    memory_history.cache[cache_key]=result;return result


memory_history.cache={}
memory_history.progress={}


def make_row(rec, candidate, picture):
    unit=candidate['unit'];t=unit['start_s'];frame=rec.before(t);episode=rec.episode(frame)
    lower=max(candidate['split_lower_s'],episode['start_s']);size=frame['image_size']
    point=project_pointer(frame['capture_after'].get('pointer'),frame['capture_after']['viewport'],size)
    previous=[g for g in getattr(rec,'rebuilt_units',rec.units) if g['closed'] and lower<=g['start_s'] and g['end_s']<=frame['t'] and g['end_s']>=t-8]
    context=[]
    for g in previous[-3:]:
        try:command=g.get('target') or compile_sequence([g],size)
        except ValueError:continue
        context.append({'observed_start_s':g['start_s'],'observed_end_s':g['end_s'],
            'requested':{'tool':command['name'],'params':command['args']},'source':'actual recorded input, goal effect not assumed'})
    past=[o for o in rec.ocr if lower<=o['active_s']<=frame['t'] and o['frame_seq']<=frame['seq']]
    # Use past public card detections only to select real observation images.
    # Do not inject synthetic host-side card identities into the agent's notes:
    # the inference harness does not promise that representation.
    card_history=memory_history(rec,frame['t'],lower) if rec.meta['game']=='general_memory_v1' else {}
    card_frames=sorted({c['last_seen_frame'] for c in card_history.get('cards',{}).values()
        if c['last_seen_frame']<frame['seq']})[-4:]
    controls=rec.meta['controls']
    if rec.meta['game']=='independent_hextris_v1':
        controls+=' The saved game input bindings also accept A/D to rotate and S to accelerate.'
    state={'game':{'description':rec.meta['description'],'controls':controls,'width':size[0],'height':size[1]},
        'frame':frame['seq'],'elapsed_s':frame['t'],'held':{'keys':frame['capture_after'].get('keys',[]),
            'buttons':frame['capture_after'].get('buttons',[]),'pointer':[point['x'],point['y']] if point else None},
        'memory':{},'active_agent':'main','allowed_callees':['perceive','coach','critic','skill'],
        'remaining_internal_calls':4,'recent_requests_not_confirmed_execution':context,
        'past_public_observation':{'frame_seq':past[-1]['frame_seq'],'texts':past[-1].get('texts',[]),'counters':past[-1].get('counters',{})} if past else None}
    parts=[{'type':'text','text':json.dumps(state,ensure_ascii=False)}]
    earlier=rec.before(t-1.5)
    context_frames=set(card_frames)
    if earlier and earlier['t']>=lower and earlier['seq']<frame['seq']:
        context_frames.add(earlier['seq'])
    for frame_id in sorted(context_frames):
        observed=rec.frame_by_id[frame_id]
        parts += [{'type':'text','text':f'Earlier public screenshot from the same attempt, frame {frame_id}, elapsed {observed["t"]:.3f}s.'},picture(rec,observed)]
    parts += [{'type':'text','text':'Current completed public screenshot; return the next input program.'},picture(rec,frame)]
    identity=[rec.id,unit['start_s'],unit['end_s'],unit['target']]
    return {'id':hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest(),'game':rec.meta['game'],
        'seed':rec.meta['seed'],'role':'main','split':candidate['split'],'split_group':candidate['split_group'],
        'source_recording':rec.id,'source_episode':episode['id'],'source_view_seq':frame['seq'],
        'source_events':[e['event_id'] for e in unit['events'] if e['kind'] in INPUT_EVENTS],
        'initial_state_anchor_event_id':unit.get('anchor_event_id'),'situation_id':candidate['unit_id'],
        'active_elapsed_s':t,'active_segment':frame.get('active_segment',0),
        'kind':'outcome_supported_observed_gesture' if unit['closed'] else 'outcome_supported_observed_held_prefix',
        'messages':[{'role':'user','content':parts}],'target':unit['target'],
        'sft_weight':candidate.get('weight',1.),'native_event_verified':False,'ppo_eligible':False,'human_observed_input':True,
        'supervision':{'future_results_in_prompt':False,'observed_start_s':unit['start_s'],'observed_end_s':unit['end_s'],
            'prompt_capture_completed_s':frame['end_t'],'split_context_lower_s':lower,
            'terminal_state_persists':not unit['closed'],'invented_release':False,
            'ambiguous_immediate_blur_ids':unit.get('ambiguous_immediate_blur_ids',[]),
            'past_card_observation_frames':card_frames,'card_history_for_audit_only':card_history,
            'synthetic_card_identities_in_prompt':False,'human_used_agent_tools':False,
            'evidence_type':candidate['evidence']['type'],'outcome_unit_id':candidate['unit_id'],
            'outcome_end_s':candidate['outcome_end_s'],'causal_or_optimality_certified':False,
            'timing':'actual state changes, rounded milliseconds, explicit 50ms motor minimum'},
        'audit_status':'public-screen-supported observation; not native or expert certification'}


def paddle_outcomes(rec, evidence):
    frames=[];next_t=0
    for f in rec.frames:
        if f['t']>=next_t:frames.append(f);next_t=f['t']+.19
    scenes=[evidence.paddle(f) for f in frames];outcomes=[];last=-10
    for i in range(1,len(frames)-1):
        a,b,c=scenes[i-1:i+2]
        if not all(s and s.get('axis')=='vertical' for s in [a,b,c]):continue
        x0,x1,x2=[s['ball'][0] for s in [a,b,c]]
        paddle=b['paddle_box'];y=b['ball'][1]
        if (x1-x0 < -4 and x2-x1 > 4 and x1 < paddle[2]+140
                and paddle[1]-40<y<paddle[3]+40
                and math.dist(a['ball'],b['ball'])<230 and math.dist(b['ball'],c['ball'])<230
                and frames[i]['t']-last>1):
            last=frames[i]['t'];outcomes.append({'type':'visible_left_paddle_return','time_s':last,
                'frame_ids':[f['seq'] for f in frames[i-1:i+2]],'balls':[s['ball'] for s in [a,b,c]],
                'paddle_box':paddle,'score_or_contact_native_event_verified':False})
    return outcomes


def collect(rec,evidence):
    game=rec.meta['game'];candidates=[];review=[];units=[]
    bounces=paddle_outcomes(rec,evidence) if game=='general_pong_v1' else []
    down_times=[e['t'] for e in rec.events if e['kind']=='pointerdown']
    candidate_list=list(candidate_windows(rec))
    rec.rebuilt_units=[u for u,error in candidate_list if not error]
    for index,(unit,error) in enumerate(candidate_list):
        ident=rec.id+f':unit{index:05}'
        if error:
            review.append({'id':ident,'game':game,'start_s':unit['start_s'],'end_s':unit['end_s'],'reason':error});continue
        start,end=unit['start_s'],unit['end_s'];before_frame=rec.before(start)
        next_down=next((t for t in down_times if t>start+.01),rec.frames[-1]['t'])
        after_t=min(end+.45,rec.frames[-1]['t']-.1)
        if game in {'general_target_v1','general_mines_v1'}:after_t=min(after_t,next_down-.15)
        if after_t<=start+.08 or not episode_safe(rec,start,after_t):
            review.append({'id':ident,'game':game,'start_s':start,'end_s':end,'reason':'outcome crosses boundary/another rapid input'});continue
        after_frame=rec.after(after_t)
        if game in {'general_target_v1','general_mines_v1'} and after_frame['end_t']>=next_down:
            review.append({'id':ident,'game':game,'start_s':start,'end_s':end,'reason':'screenshot contains another click'});continue
        before=evidence.frame(before_frame);after=evidence.frame(after_frame);support=None;weight=1.
        first=unit['events'][0] if unit['events'] else None
        point=project_pointer(first.get('pointer'),first['viewport'],before_frame['image_size']) if first and first.get('pointer') else None
        xy=[point['x'],point['y']] if point else None
        if game=='general_target_v1':
            b,a=before['numbers'],after['numbers']
            with Image.open(rec.folder/before_frame['image']) as image:grounded=target_at(np.asarray(image.convert('RGB'),dtype=np.int16),xy)
            if grounded and b.get('hits') is not None and a.get('hits')==b['hits']+1 and (a.get('misses') is None or b.get('misses') is None or a['misses']==b['misses']):
                support={'type':'target_hit_counter_increase','hits_before':b['hits'],'hits_after':a['hits'],
                    'score_before':b.get('score'),'score_after':a.get('score'),'pointer_intersects_visible_red_or_purple_target':True,
                    'no_other_click_before_outcome_capture':True}
        elif game=='general_memory_v1':
            later_frame=rec.after(min(end+.95,rec.frames[-1]['t']-.1))
            if episode_safe(rec,start,later_frame['t']):
                later=evidence.frame(later_frame)
                new=set(after.get('matched_cards',[])) & set(later.get('matched_cards',[]))-set(before.get('matched_cards',[]))
                cell=card_index(xy)
                if len(new)>=2 and cell in new:
                    support={'type':'memory_pair_persistently_matched','new_matched_cells':sorted(new),'clicked_cell':cell,
                        'two_outcome_frames':[after_frame['seq'],later_frame['seq']]};after_frame=later_frame;after=later
        elif game=='general_mines_v1':
            b=before.get('number_centers',[]);a=after.get('number_centers',[])
            new=[p for p in a if not any(math.dist(p,q)<15 for q in b)]
            if (first and first.get('button',0)==0 and xy and 1000<xy[0]<1900 and 540<xy[1]<1240
                    and new and not after.get('mine_explosion_color') and not public_terminal(after)):
                support={'type':'mines_visible_safe_reveal','new_number_centers':new,'number_cells_before':len(b),
                    'number_cells_after':len(a),'flag_clicks_not_rewarded':True,'mine_explosion_color':False,
                    'scope':'new visible blue/green numbered cells; no claim of optimal inference'}
        elif game=='general_pong_v1':
            positive=next((b for b in bounces if end<=b['time_s']+.05 and start>=b['time_s']-1.2 and start<b['time_s']-.15),None)
            if positive:
                support=positive;after_frame=rec.frame_by_id[positive['frame_ids'][-1]];after=evidence.frame(after_frame)
        elif game=='independent_diegeist_v1':
            p,q=before.get('player'),after.get('player');keys=set(k for s in unit['target']['args']['steps'] for k in s['keys'])
            dx=(int('ArrowRight' in keys)-int('ArrowLeft' in keys));dy=(int('ArrowDown' in keys)-int('ArrowUp' in keys))
            if (dx or dy) and p and q and 16<math.dist(p,q)<300 and (q[0]-p[0])*dx+(q[1]-p[1])*dy>12:
                support={'type':'visible_navigation_displacement','player_before':p,'player_after':q,'scope':'local navigation, not combat or floor completion'};weight=.5
            elif (dx or dy) and not public_terminal(after):
                shift=navigation_translation(rec,before_frame,after_frame)
                if shift and shift[0]*dx+shift[1]*dy<0:
                    support={'type':'visible_camera_relative_navigation','world_shift':shift,'scope':'local navigation, not combat or floor completion'};weight=.5
        else:
            support=positive_score(rec,unit,before,after)
        if support and public_failure(after):support=None
        if support and unit.get('ambiguous_immediate_blur_ids'):weight=min(weight,.5)
        entry={'id':ident,'game':game,'start_s':start,'end_s':end,'before_frame':before_frame['seq'],
            'after_frame':after_frame['seq'],'source_recording':rec.id,
            'source_episode':rec.episode(before_frame)['id'],'selected':bool(support),
            'evidence':support,'before_numbers':before.get('numbers',{}),'after_numbers':after.get('numbers',{})}
        units.append(entry)
        if support:
            candidate={'unit':unit,'unit_id':ident,'start_s':start,'source_episode':entry['source_episode'],
                'outcome_end_s':after_frame['end_t'],'evidence':support,'weight':weight,
                'before_frame':before_frame['seq'],'after_frame':after_frame['seq']}
            candidates.append(candidate)
        else:review.append({k:v for k,v in entry.items() if k!='selected'}|{'reason':'no game-specific positive outcome support; not a negative label'})
        if index%80==0:print('GAME_UNIT_PROGRESS',game,index,'supported',len(candidates),flush=True)
    return candidates,units,review,bounces


def build(out,ocr=None):
    out=out.resolve()
    if not out.is_relative_to(HOME/'sft') or out.exists():raise ValueError('fresh human_play/sft output required')
    out.mkdir(parents=True);actor=out/'actor';actor.mkdir();files={};all_rows=[];all_units=[];review=[];split_plan={};reader_reports={};raw_proofs={};sources={}
    cache=ROOT/'.tools/game-unit-evidence-v1';cache.mkdir(exist_ok=True)
    def picture(rec,frame):
        path='images/'+rec.id+'/'+Path(frame['image']).name;target=actor/path
        if path not in files:
            target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(rec.folder/frame['image'],target);files[path]=sha(target)
        return {'type':'image','path':path}
    for folder in sorted((HOME/'recordings').iterdir()):
        if not (folder/'session.json').exists():continue
        meta=json.loads((folder/'session.json').read_text(encoding='utf-8'))
        if meta['game']=='general_tower_v2':continue
        rec=Recording(folder,cache);game=meta['game'];sources[rec.id]=rec;raw_proofs[rec.id]=rec.source_hashes
        evidence=Evidence(rec,cache,ocr);evidence.seed_extra_numbers()
        reader=evidence.bank.summary()
        if reader['mismatches']:raise ValueError('numeric reader failed independent OCR examples: '+game)
        reader_reports[game]=reader
        print('GAME_UNIT_START',game,'numeric_digits',reader['known_digits'],flush=True)
        candidates,units,skips,bounces=collect(rec,evidence)
        split_plan[game]=split_candidates(game,candidates,rec);all_units+=units;review+=skips
        for candidate in candidates:
            if candidate['split']=='embargo':
                review.append({'id':candidate['unit_id'],'game':game,'reason':'split embargo; input/outcome/context separated'});continue
            try:
                row=make_row(rec,candidate,picture)
                # Outcome images are audit-only, even though the portable
                # manifest also pins them. Training uses only messages[].
                row['outcome_evidence_id']=candidate['unit_id'];all_rows.append(row)
                candidate['before_image']=picture(rec,rec.frame_by_id[candidate['before_frame']])['path']
                candidate['after_image']=picture(rec,rec.frame_by_id[candidate['after_frame']])['path']
            except ValueError as error:review.append({'id':candidate['unit_id'],'game':game,'reason':str(error)})
        dump(out/'audit'/(game+'-candidates.json'),[{k:v for k,v in c.items() if k!='unit'} for c in candidates])
        if bounces:dump(out/'audit'/(game+'-visible-returns.json'),bounces)
        print('GAME_UNIT_DONE',game,'rows',dict(Counter(r['split'] for r in all_rows if r['game']==game)),flush=True)
    # Carry the separately checked Tower replacement, not the old 55/70 labels.
    tower=HOME/'sft/tower-bursts-v7';tower_spec=json.loads((tower/'actor/manifest.json').read_text())
    for split in ['train','validation']:
        for row in lines(tower/'actor'/(split+'.jsonl')):
            all_rows.append(row)
            for m in row['messages']:
                for p in m['content']:
                    if p['type']=='image' and p['path'] not in files:
                        target=actor/p['path'];target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(tower/'actor'/p['path'],target);files[p['path']]=sha(target)
    raw_proofs.update(tower_spec['source_raw_files_sha256'])
    split_plan['general_tower_v2']={'method':'independent-recording-holdout','source':'tower-bursts-v7',
        'independent_recording':True,'actor_manifest_sha256':sha(tower/'actor/manifest.json')}
    # Identical initial/setup screenshots can recur between different rounds.
    # Remove overlapping training rows rather than silently treating them as
    # independent validation observations.
    def image_hashes(row):return {files[p['path']] for m in row['messages'] for p in m['content'] if p['type']=='image'}
    valid_images=set().union(*(image_hashes(r) for r in all_rows if r['split']=='validation'))
    clean=[]
    for row in all_rows:
        if row['split']=='train' and image_hashes(row)&valid_images:
            review.append({'id':row['id'],'game':row['game'],'reason':'identical prompt image also occurs in validation'});continue
        clean.append(row)
    all_rows=clean
    for split in ['train','validation']:
        rows=[r for r in all_rows if r['split']==split];write_rows(actor/(split+'.jsonl'),rows);files[split+'.jsonl']=sha(actor/(split+'.jsonl'))
    games=sorted({r['game'] for r in all_rows})
    for game in games:
        for split in ['train','validation']:
            write_rows(out/'by-game'/game/(split+'.jsonl'),[r for r in all_rows if r['game']==game and r['split']==split])
        dump(out/'by-game'/game/'view.json',{'image_root':'../../actor','row_paths_resolve_against':'bundle actor directory, not this view',
            'split_method':split_plan[game]})
    manifest={'schema':'gga-human-observed-sft-v1','rows':sum(r['split']=='train' for r in all_rows),
        'validation_rows':sum(r['split']=='validation' for r in all_rows),
        'games':dict(Counter(r['game'] for r in all_rows if r['split']=='train')),
        'validation_games':dict(Counter(r['game'] for r in all_rows if r['split']=='validation')),
        'files_sha256':files,'source_raw_files_sha256':raw_proofs,
        'builder_sha256':sha(Path(__file__)),'evidence_code_sha256':sha(ROOT/'human_play/game_evidence.py'),
        'native_event_verified':False,'ppo_eligible':False,'source_kind':'outcome-supported recorded human controls',
        'future_images_only_in_audit':True,'replacement_for':'curated-learning-v3 human actor rows; do not append old actor rows'}
    dump(actor/'manifest.json',manifest);write_rows(out/'units.jsonl',all_units);write_rows(out/'review.jsonl',review)
    dump(out/'split-plan.json',split_plan);dump(out/'audit/reader-validation.json',reader_reports)
    counts={game:{split:sum(r['game']==game and r['split']==split for r in all_rows) for split in ['train','validation']} for game in split_plan}
    summary={'schema':'gga-game-outcome-human-sft-v1','train_rows':manifest['rows'],'validation_rows':manifest['validation_rows'],
        'games':counts,'units_checked':len(all_units),'review_items':len(review),
        'evidence_types':dict(Counter(r['supervision'].get('evidence_type',r['supervision'].get('selection')) for r in all_rows)),
        'sources_unchanged':all(sha(HOME/'recordings'/rid/name)==digest for rid,proofs in raw_proofs.items() for name,digest in proofs.items()),
        'new_training_started':False,'native_event_verified':False,
        'validation_limit':'most games have one recording; per-game attempt/block holdouts are not fresh-recording or previously-unseen policy benchmarks'}
    dump(out/'build-report.json',summary)
    cards=['<!doctype html><meta charset="utf-8"><title>Game outcome units</title><style>body{font:15px system-ui;margin:25px}img{max-width:46%}pre{white-space:pre-wrap}section{border-top:1px solid #ccc;padding:15px 0}</style>',
        '<h1>게임별 조작·결과 검토</h1><p>후속 결과 화면은 검토용이며 행동의 학습 입력에는 포함되지 않음. 원본 관측과 실제 입력만 사용. native·인과·최적 행동 인증과 구분.</p>']
    for game in sorted(split_plan):
        cards.append('<h2>'+html.escape(game)+'</h2><pre>'+html.escape(json.dumps(counts[game],ensure_ascii=False))+'</pre>')
        audit=out/'audit'/(game+'-candidates.json')
        if not audit.exists():continue
        valid_ids={r.get('outcome_evidence_id') for r in all_rows if r['game']==game}
        for c in json.loads(audit.read_text(encoding='utf-8')):
            if c['unit_id'] not in valid_ids:continue
            cards += ['<section><h3>'+html.escape(c['unit_id'])+'</h3>',f'<p>{c["split"]} · {c["start_s"]:.2f}s · '+html.escape(c['evidence']['type'])+'</p>',
                '<img loading="lazy" src="actor/'+c['before_image']+'"><img loading="lazy" src="actor/'+c['after_image']+'">',
                '<details><summary>관측 결과·분할 근거</summary><pre>'+html.escape(json.dumps(c,ensure_ascii=False,indent=2))+'</pre></details></section>']
    (out/'review.html').write_text('\n'.join(cards),encoding='utf-8')
    print('ALL_GAME_UNITS_COMPLETE',json.dumps(summary,ensure_ascii=False),flush=True)
    return summary


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,default=HOME/'sft/game-outcomes-v1')
    parser.add_argument('--no-extra-ocr',action='store_true');args=parser.parse_args()
    if args.no_extra_ocr:build(args.out)
    else:
        from offline_ocr import OCRProcess
        with OCRProcess(ROOT/'.tools/perception/venv/Scripts/python.exe',ROOT/'.tools/perception/bundle',timeout_s=30) as ocr:build(args.out,ocr)
