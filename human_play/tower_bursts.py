"""Reconstruct Tower gestures and control bursts from immutable recordings.

Screenshots provide conservative visual evidence, not hidden native events or
expert/causal certification. Future evidence selects labels but never enters
their prompts. Recording splits and whole-game episode identities are retained.
"""
from __future__ import annotations

import argparse
from bisect import bisect_left, bisect_right
from collections import Counter, deque
import hashlib
import html
import json
import math
from pathlib import Path
import re
import shutil

import numpy as np
from PIL import Image

from human_play.paths import ROOT, HOME, configure_runtime
configure_runtime()
from human_sft_data import sha, lines
from human_input_program import project_pointer

GAME = 'general_tower_v2'
STATE_EVENTS = {'pointerdown', 'pointerup', 'keydown', 'keyup', 'blur'}
PRESS_EVENTS = {'pointerdown', 'keydown'}
INPUT_EVENTS = STATE_EVENTS | {'pointermove', 'wheel'}


def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows), encoding='utf-8')


def held(event):
    return (tuple(sorted(event.get('keys', []))), tuple(sorted(event.get('buttons', []))))


def gestures(events):
    """Never invent a release, cut through a hold, or cross an active segment."""
    result = []; pending = None
    for event in events:
        if event['kind'] == 'pause_state' and event.get('paused'):
            if pending:
                result.append({'events': pending, 'closed': False}); pending = None
            continue
        if pending and event.get('active_segment', 0) != pending[0].get('active_segment', 0):
            result.append({'events': pending, 'closed': False}); pending = None
        if event.get('recorder_paused') or event.get('recorder_control'):
            continue
        if pending is None:
            if event['kind'] in PRESS_EVENTS and not event.get('repeat'):
                pending = [event]
            continue
        if event['event_id'] != pending[0]['event_id']:
            pending.append(event)
        if event['kind'] in STATE_EVENTS and not any(held(event)):
            result.append({'events': pending, 'closed': event['kind'] != 'blur'}); pending = None
    if pending:
        result.append({'events': pending, 'closed': False})
    for index, gesture in enumerate(result):
        gesture.update(index=index, start_s=gesture['events'][0]['t'], end_s=gesture['events'][-1]['t'])
    return result


def bursts(units, idle_seconds=2.5):
    """An all-inputs-up quiet gap separates bursts; peaks stay in one game."""
    result = []
    for unit in units:
        segment = unit['events'][0].get('active_segment', 0)
        if (not result or not result[-1]['units'][-1]['closed']
                or segment != result[-1]['active_segment']
                or unit['start_s'] - result[-1]['end_s'] >= idle_seconds):
            result.append({'units': [], 'start_s': unit['start_s'], 'active_segment': segment})
        result[-1]['units'].append(unit); result[-1]['end_s'] = unit['end_s']
    return result


def compile_sequence(units, size, *, max_duration_ms=1500):
    """Complete observed gestures, including pointer moves during a hold."""
    if not units or not all(g['closed'] for g in units):
        raise ValueError('open or blur-terminated gesture')
    events = [e for unit in units for e in unit['events']]
    if any(e['kind'] in {'blur', 'wheel'} for e in events):
        raise ValueError('blur/wheel inside gesture')
    if len({e.get('active_segment', 0) for e in events}) != 1:
        raise ValueError('active-segment crossing')
    if len({tuple(e['viewport'][k] for k in ['width', 'height']) for e in events}) != 1:
        raise ValueError('viewport crossing')
    start, end = events[0]['t'], events[-1]['t']
    if (end-start)*1000 > max_duration_ms:
        raise ValueError('gesture longer than closed-loop horizon')
    states = []
    for e in events:
        if e['kind'] not in INPUT_EVENTS:
            continue
        state = {'keys': list(held(e)[0]), 'buttons': list(held(e)[1])}
        if e['kind'].startswith('pointer'):
            point = project_pointer(e.get('pointer'), e['viewport'], size)
            if point is not None:
                state.update(point)
        # Stationary pointermove events are not additional motor decisions.
        if states and states[-1][1] == state:
            continue
        states.append((e['t'], state, e['event_id']))
    steps = []
    for i, (time_s, state, _) in enumerate(states):
        next_s = states[i+1][0] if i+1 < len(states) else end
        step = dict(state)
        step['duration_ms'] = max(0, round((next_s-time_s)*1000))
        if state['keys'] or state['buttons']:
            step['duration_ms'] = max(50, step['duration_ms'])
        steps.append(step)
    if not steps or steps[-1]['keys'] or steps[-1]['buttons']:
        raise ValueError('missing observed terminal release')
    target = {'op': 'tool', 'name': 'sequence', 'args': {'steps': steps}}
    if len(steps) > 14 or len(json.dumps(target, separators=(',', ':'))) > 1400:
        raise ValueError('gesture too large for output budget')
    return target


def screen_counters(texts):
    """Only explicit HUD OCR; score is never converted into invented kills."""
    good = [t for t in texts if t.get('score', 0) >= .85]
    hud = ' '.join(t['text'] for t in good if t['box'][1] < 150)
    wave = re.search(r'\b(\d{1,2})\s*/\s*20\b', hud)
    score = re.search(r'[★☆]\s*(\d+)\b', hud)
    gold = re.search(r'\b(\d+)\s*GOLD\b', hud, re.I)
    lives = re.search(r'\b(\d+)\s*L[I1]VES\b', hud, re.I)
    all_text = ' '.join(t['text'] for t in good)
    return {'wave': int(wave[1]) if wave else None, 'score': int(score[1]) if score else None,
        'gold': int(gold[1]) if gold else None, 'lives': int(lives[1]) if lives else None,
        'wave_running_text': bool(re.search(r'Wave\s*\d+\s*[—–·-].*(?:left|remaining)', all_text, re.I)),
        'paused_text': bool(re.search(r'\bResume\b|\bPAUSED\b', all_text, re.I)),
        'terminal_text': bool(re.search(r'\bGAME OVER\b|\bVICTORY\b|\bDEFEAT\b', all_text, re.I)),
        'method': 'literal existing public screenshot OCR; missing values remain unknown'}


def tower_candidates(path, pointer=None):
    """Conservative blue-ring tower detector for the visually reviewed layout.

    These recordings share a 2880x1530 screenshot and board rectangle. Dark
    connected cores plus saturated outer rings reject the translucent hover
    preview. UI icons/road/castle are excluded by board bounds and shape.
    Multiple later frames are still required for placement support. Pointer
    proximity alone cannot remove an already placed tower from the baseline.
    """
    with Image.open(path) as image:
        if image.size != (2880, 1530):
            return {'supported_layout': False, 'centers': []}
        full = np.asarray(image.convert('RGB'), dtype=np.int16)
        a = full[::4, ::4]
    r, g, b = a[:, :, 0], a[:, :, 1], a[:, :, 2]
    mask = (r < 80) & (g < 100) & (b < 125) & (b > r+10) & (g > r+5)
    mask[:40] = False; mask[338:] = False; mask[:, :136] = False; mask[:, 584:] = False
    seen = np.zeros_like(mask); centers = []
    for y, x in zip(*np.nonzero(mask)):
        if seen[y, x]:
            continue
        seen[y, x] = True; queue = deque([(int(y), int(x))]); xs = []; ys = []
        while queue:
            yy, xx = queue.popleft(); xs.append(xx); ys.append(yy)
            for dy, dx in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
                ny, nx = yy+dy, xx+dx
                if 0 <= ny < mask.shape[0] and 0 <= nx < mask.shape[1] and mask[ny, nx] and not seen[ny, nx]:
                    seen[ny, nx] = True; queue.append((ny, nx))
        width, height = max(xs)-min(xs)+1, max(ys)-min(ys)+1
        if not (8 <= width <= 20 and 8 <= height <= 20 and .65 <= width/height <= 1.5 and len(xs) > 35):
            continue
        cx, cy = round(float(np.mean(xs))*4), round(float(np.mean(ys))*4)
        crop = full[cy-34:cy+35, cx-34:cx+35]
        if crop.shape[:2] != (69, 69):
            continue
        yy, xx = np.indices((69, 69)); radius2 = (xx-34)**2 + (yy-34)**2
        ring = (radius2 > 21**2) & (radius2 < 32**2)
        blue = (crop[:, :, 2]-crop[:, :, 0] > 80) & (crop[:, :, 2] > 170)
        if int((blue & ring).sum()) >= 400:
            centers.append([cx, cy])
    return {'supported_layout': True, 'centers': centers,
        'scope': 'visible blue-ring towers, not an exhaustive detector for every tower type'}


class Recording:
    def __init__(self, folder, cache):
        self.folder = folder; self.id = folder.name; self.cache = cache
        self.meta = json.loads((folder/'session.json').read_text(encoding='utf-8'))
        self.frames = lines(folder/'frames.jsonl'); self.events = lines(folder/'events.jsonl')
        with Image.open(folder/self.frames[0]['image']) as image:
            legacy_size = list(image.size)
        self.frame_by_id = {f['seq']: f for f in self.frames}
        self.origin = self.frames[0]['capture_after']['performance_ms']/1000-self.frames[0]['elapsed_wall_s']
        for e in self.events:
            e['t'] = e.get('active_elapsed_s', e['performance_ms']/1000-self.origin)
            e.setdefault('viewport', dict(zip(['width', 'height'], self.meta['viewport'])))
        for f in self.frames:
            f.setdefault('image_size', legacy_size)
            f['capture_after'].setdefault('viewport', dict(zip(['width', 'height'], self.meta['viewport'])))
            f['t'] = f.get('active_elapsed_s', f['elapsed_wall_s'])
            # Capture completion is a conservative time bound for prompts.
            f['end_t'] = f['t'] + max(0, (f['capture_after']['performance_ms']-f['capture_before']['performance_ms'])/1000)
        self.starts = [f['t'] for f in self.frames]; self.ends = [f['end_t'] for f in self.frames]
        self.ocr = lines(HOME/'annotations'/self.id/'observations.jsonl')
        self.episodes = lines(HOME/'annotations'/self.id/'episodes.jsonl')
        self.source_hashes = {n: sha(folder/n) for n in ['session.json', 'events.jsonl', 'frames.jsonl']}
        self.units = gestures(self.events)

    def before(self, t):
        i = bisect_right(self.ends, t)-1
        return self.frames[max(0, i)] if i >= 0 else None

    def after(self, t):
        return self.frames[min(bisect_left(self.starts, t), len(self.frames)-1)]

    def vision(self, frame):
        image = self.folder/frame['image']; digest = sha(image)
        # Pointer-specific exclusion means the frame metadata is part of cache key.
        css = frame['capture_after']['viewport']; point = project_pointer(frame['capture_after'].get('pointer'), css, frame['image_size'])
        pointer = [point['x'], point['y']] if point else None
        key = hashlib.sha256(json.dumps([digest, pointer, 'blue-core-v2']).encode()).hexdigest()
        path = self.cache/(key+'.json')
        if path.exists():
            return json.loads(path.read_text(encoding='utf-8'))
        result = tower_candidates(image, pointer)
        result.update(frame_seq=frame['seq'], time_s=frame['t'], image_sha256=digest)
        dump(path, result); return result

    def past_ocr(self, frame):
        values = [o for o in self.ocr if o['frame_seq'] <= frame['seq']]
        if not values:
            return None
        o = values[-1]; result = screen_counters(o['texts'])
        result.update(frame_seq=o['frame_seq'], time_s=o['active_s'], age_s=max(0, frame['t']-o['active_s']))
        return result

    def episode(self, frame):
        return next((e for e in self.episodes if e['start_frame'] <= frame['seq'] <= e['end_frame']), None)

    def ui(self, unit):
        e = unit['events'][0]
        explicit = e.get('target_ui')
        if explicit and explicit.get('text'):
            return explicit['text']
        if e['kind'] == 'keydown':
            key = e.get('key', '')
            return {'1': 'Archer', '2': 'Mortar', '3': 'Frost', 'n': 'Send Wave', 'N': 'Send Wave', 'u': 'Upgrade', 'Escape': 'Cancel'}.get(key, '')
        if e['kind'] != 'pointerdown' or e.get('pointer') is None:
            return ''
        f = self.before(e['t'])
        if f is None:
            return ''
        p = project_pointer(e['pointer'], e['viewport'], f['image_size'])
        obs = [o for o in self.ocr if o['frame_seq'] <= f['seq'] and e['t']-o['active_s'] <= 6]
        if not obs:
            return ''
        matches = [t['text'] for t in obs[-1]['texts'] if t.get('score', 0) >= .85 and
            t['box'][0]-18 <= p['x'] <= t['box'][2]+18 and t['box'][1]-18 <= p['y'] <= t['box'][3]+18]
        return matches[0] if matches else ''


def is_non_goal_ui(text):
    return bool(re.search(r'\b(pause|resume|restart|sfx|siege)\b|^[124]\s*[x×]$', text, re.I))


def apply_idle_quota(rows, segments, review):
    removed = set()
    for split in ['train', 'validation']:
        actions = [r for r in rows if r['split'] == split and r['kind'] != 'tower_observed_idle_prefix']
        waits = [r for r in rows if r['split'] == split and r['kind'] == 'tower_observed_idle_prefix']
        for row in waits[len(actions)//4:]:
            removed.add(row['id'])
            review.append({'segment': row['situation_id'], 'reason': 'idle-label quota; observation retained'})
    retained = [r for r in rows if r['id'] not in removed]
    selected_idle = {r['situation_id'] for r in retained if r['kind'] == 'tower_observed_idle_prefix'}
    for segment in segments:
        idle = segment['following_idle']
        idle['supported_candidate_before_quota'] = idle['selected_wait_row']
        idle['selected_wait_row'] = segment['id']+':idle' in selected_idle
    return retained


def supported_changes(before, after1, after2):
    a = before['centers']; b = after1['centers']; c = after2['centers']
    return [p for p in b if any(math.dist(p, q) < 24 for q in c)
        and not any(math.dist(p, q) < 32 for q in a)]


def make_row(rec, unit, split, segment_id, support, picture, *, wait=False):
    t = unit['start_s']; before = rec.before(t)
    if before is None:
        raise ValueError('no completed pre-action screenshot')
    episode = rec.episode(before)
    if episode is None or unit['end_s'] > episode['end_s']:
        raise ValueError('whole-game episode crossing')
    size = before['image_size']
    target = unit.get('target') or compile_sequence([unit], size)
    css = before['capture_after']['viewport']
    pointer = project_pointer(before['capture_after'].get('pointer'), css, size)
    past = [g for g in rec.units if g['closed'] and g['end_s'] <= before['t'] and g['end_s'] >= t-12
        and g['start_s'] >= episode['start_s']
        and g['events'][0].get('active_segment', 0) == before.get('active_segment', 0)]
    prior = []
    for g in past[-3:]:
        try:
            command = compile_sequence([g], size)
        except ValueError:
            continue
        prior.append({'observed_start_s': g['start_s'], 'observed_end_s': g['end_s'],
            'requested': {'tool': command['name'], 'params': command['args']},
            'source': 'recorded-human-input; goal effect not assumed'})
    state = {'game': {'description': rec.meta['description'], 'controls': rec.meta['controls'],
        'width': size[0], 'height': size[1]}, 'elapsed_s': before['t'], 'frame': before['seq'],
        'held': {'keys': before['capture_after'].get('keys', []), 'buttons': before['capture_after'].get('buttons', []),
            'pointer': [pointer['x'], pointer['y']] if pointer else None},
        'memory': {}, 'active_agent': 'main', 'remaining_internal_calls': 4,
        'allowed_callees': ['perceive', 'coach', 'critic', 'skill'],
        'recent_requests_not_confirmed_execution': prior,
        'past_public_ocr': rec.past_ocr(before)}
    if wait and any((state['held']['keys'], state['held']['buttons'])):
        raise ValueError('wait prefix would invent a release')
    parts = [{'type': 'text', 'text': json.dumps(state, ensure_ascii=False)}]
    earlier = rec.before(t-4)
    if earlier and earlier['seq'] < before['seq'] and earlier['seq'] >= episode['start_frame']:
        parts += [{'type': 'text', 'text': 'Earlier observation from the same ongoing game.'}, picture(rec, earlier)]
    parts += [{'type': 'text', 'text': 'Current completed observation; respond with the next input program.'}, picture(rec, before)]
    event_ids = [e['event_id'] for e in unit['events'] if e['kind'] in INPUT_EVENTS]
    identity = [rec.id, segment_id, event_ids, t, target]
    return {'id': hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest(), 'game': GAME,
        'seed': rec.meta['seed'], 'role': 'main', 'split': split,
        'kind': 'tower_observed_idle_prefix' if wait else 'tower_complete_observed_gesture',
        'messages': [{'role': 'user', 'content': parts}], 'target': target,
        'human_observed_input': True, 'native_event_verified': False, 'ppo_eligible': False,
        'source_recording': rec.id, 'split_group': rec.id, 'source_episode': episode['id'],
        'situation_id': segment_id, 'source_view_seq': before['seq'],
        'source_event': event_ids[0] if event_ids else None, 'source_events': event_ids,
        'active_elapsed_s': t, 'active_segment': unit['events'][0].get('active_segment', 0) if unit['events'] else 0,
        'sft_weight': .25 if wait else 1.,
        'supervision': {'future_results_in_prompt': False, 'human_used_agent_tools': False,
            'native_game_effect_verified': False, 'selection': support,
            'observed_start_s': t, 'observed_end_s': unit['end_s'],
            'prompt_capture_completed_s': before['end_t'], 'prior_action_context': len(prior),
            'terminal_state_persists': False, 'invented_release': False,
            'label_timing': 'observed durations rounded to milliseconds; nonempty steps have explicit 50ms motor minimum',
            'wait_intention_or_optimality_claimed': False},
        'audit_status': 'screen-supported association; not native-certified expert'}


def build(out, idle_seconds=2.5):
    out = out.resolve()
    if not out.is_relative_to(HOME/'sft'):
        raise ValueError('new human_play/sft output required')
    if out.exists():
        raise FileExistsError('preserve existing dataset; choose a fresh output')
    old = HOME/'sft/curated-learning-v3/actor'
    old_rows = {s: lines(old/(s+'.jsonl')) for s in ['train', 'validation']}
    splits = {r['source_recording']: s for s, rows in old_rows.items() for r in rows if r['game'] == GAME}
    cache = ROOT/'.tools/tower-burst-evidence-cache-v1'; cache.mkdir(exist_ok=True)
    actor = out/'actor'; actor.mkdir(parents=True); files = {}
    result_rows = []; review = []; segments = []; raw_proofs = {}; records = []

    def picture(rec, frame):
        relative = 'images/'+rec.id+'/'+Path(frame['image']).name
        target = actor/relative
        if relative not in files:
            target.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(rec.folder/frame['image'], target); files[relative] = sha(target)
        return {'type': 'image', 'path': relative}

    for folder in sorted((HOME/'recordings').iterdir()):
        if not (folder/'session.json').is_file() or json.loads((folder/'session.json').read_text())['game'] != GAME:
            continue
        rec = Recording(folder, cache); records.append(rec); raw_proofs[rec.id] = rec.source_hashes
        split = splits.get(rec.id); peaks = bursts(rec.units, idle_seconds)
        print('TOWER_RESEGMENT_RECORDING', rec.id, 'gestures', len(rec.units), 'bursts', len(peaks), flush=True)
        for i, peak in enumerate(peaks):
            sid = rec.id+f':burst{i:03}'
            next_start = peaks[i+1]['start_s'] if i+1 < len(peaks) else rec.frames[-1]['t']
            before = rec.before(peak['start_s'])
            if before is None:
                review.append({'segment': sid, 'reason': 'no pre-action screenshot'}); continue
            # Outcomes stay inside the quiet gap, before the next control burst.
            limit = min(next_start-.08, rec.frames[-1]['t'])
            t1 = min(peak['end_s']+.5, limit); t2 = min(peak['end_s']+1.5, limit)
            after1, after2 = rec.after(t1), rec.after(t2)
            episode_ids = [rec.episode(f)['id'] if rec.episode(f) else None for f in [before, after1, after2]]
            enough = (after2['t']-after1['t'] >= .3 and after2['t'] < next_start
                and episode_ids[0] is not None and len(set(episode_ids)) == 1)
            visions = [rec.vision(f) for f in [before, after1, after2]]
            previous = rec.before(peak['start_s']-.5)
            earlier_vision = rec.vision(previous) if previous else {'centers': []}
            baseline = {**visions[0], 'centers': visions[0]['centers']+earlier_vision['centers']}
            new = supported_changes(baseline, visions[1], visions[2]) if enough and all(v['supported_layout'] for v in visions) else []
            os = [o for o in rec.ocr if peak['start_s']-.1 <= o['active_s'] <= min(next_start-.01, peak['end_s']+6)]
            before_ocr = rec.past_ocr(before)
            after_ocr = [screen_counters(o['texts']) | {'frame_seq': o['frame_seq'], 'time_s': o['active_s']} for o in os]
            base_wave = before_ocr.get('wave') if before_ocr else None
            wave_progress = any(o['wave'] is not None and base_wave is not None and o['wave'] > base_wave for o in after_ocr)
            scores = [o['score'] for o in after_ocr if o['score'] is not None]
            base_score = before_ocr.get('score') if before_ocr else None
            score_progress = bool(scores and base_score is not None and max(scores) > base_score)
            ui = [rec.ui(g) for g in peak['units']]
            non_goal = any(is_non_goal_ui(t) for t in ui)
            evidence = {'before': visions[0], 'earlier_baseline': earlier_vision, 'after1': visions[1], 'after2': visions[2],
                'persistent_new_blue_ring_towers': new, 'two_outcome_frames_available': enough,
                'past_ocr': before_ocr, 'outcome_ocr': after_ocr, 'wave_progress': wave_progress,
                'score_progress_not_kill_certification': score_progress, 'non_goal_ui_in_burst': non_goal,
                'causal_effect_certified': False, 'native_event_verified': False}
            seg = {'id': sid, 'source_recording': rec.id, 'split': split or 'review',
                'whole_game_episode': rec.episode(before)['id'] if rec.episode(before) else None,
                'start_s': peak['start_s'], 'end_s': peak['end_s'],
                'next_control_s': next_start, 'input_gestures': len(peak['units']),
                'press_count': sum(e['kind'] == 'pointerdown' for g in peak['units'] for e in g['events']),
                'source_event_ids': [e['event_id'] for g in peak['units'] for e in g['events']],
                'previous_segment': peaks[i-1].get('id') if i else None, 'evidence': evidence,
                'before_image': picture(rec, before)['path'], 'after_image': picture(rec, after2)['path'],
                'selected_rows': 0}
            peak['id'] = sid
            # Match a new stable tower to the last observed click near its cell.
            supported_units = set()
            for point in new:
                candidates = []
                for j, g in enumerate(peak['units']):
                    e = g['events'][0]
                    if e['kind'] == 'pointerdown' and e.get('pointer'):
                        p = project_pointer(e['pointer'], e['viewport'], before['image_size'])
                        if math.dist(point, [p['x'], p['y']]) < 60:
                            candidates.append(j)
                if candidates:
                    supported_units.add(candidates[-1])
            # The most recent selection/cancel preceding a supported placement
            # belongs to that observed control chain, including failed trials.
            selected = {j: 'persistent visible tower after observed placement' for j in supported_units}
            for j in supported_units:
                for k in range(j-1, -1, -1):
                    if re.search(r'\b(Archer|Mortar|Frost)\b', ui[k], re.I):
                        selected[k] = 'observed selection preceding screen-supported placement'; break
            if wave_progress:
                for j, text in enumerate(ui):
                    if re.search(r'Send Wave', text, re.I):
                        selected[j] = 'wave-send input followed by visible wave increase'
            if not split or non_goal:
                selected = {}
            for j, unit in enumerate(peak['units']):
                reason = selected.get(j)
                if not reason:
                    review.append({'segment': sid, 'gesture': unit['index'], 'start_s': unit['start_s'],
                        'ui': ui[j], 'reason': 'non-goal UI mixed in burst' if non_goal else 'no placement/progression support for this gesture'})
                    continue
                try:
                    row = make_row(rec, unit, split, sid, reason, picture)
                    result_rows.append(row); seg['selected_rows'] += 1
                except ValueError as error:
                    review.append({'segment': sid, 'gesture': unit['index'], 'reason': str(error)})
            # Keep idle intervals as observations first. Only a stable observed
            # empty-input prefix with later visible progress gets a low-weight
            # wait label. It never fabricates human intent or unseen releases.
            idle = {'start_s': peak['end_s'], 'end_s': next_start,
                'duration_s': max(0, next_start-peak['end_s']), 'selected_wait_row': False}
            if split and not non_goal and idle['duration_s'] >= idle_seconds:
                eligible = [o for o in rec.ocr if peak['end_s']+.5 <= o['active_s'] < next_start-.7]
                for o in eligible[:3]:
                    counters = screen_counters(o['texts']); start = rec.frame_by_id[o['frame_seq']]['end_t']+.02
                    late = [v for v in rec.ocr if start+.5 < v['active_s'] < next_start]
                    future_progress = any((counters['wave'] is not None and (v2:=screen_counters(v['texts']))['wave'] is not None and v2['wave'] > counters['wave'])
                        or (counters['score'] is not None and screen_counters(v['texts'])['score'] is not None and screen_counters(v['texts'])['score'] > counters['score']) for v in late)
                    if not counters['wave_running_text'] or counters['paused_text'] or not future_progress:
                        continue
                    if any(start <= e['t'] <= start+.5 and e['kind'] in INPUT_EVENTS for e in rec.events):
                        continue
                    unit = {'events': [], 'start_s': start, 'end_s': start+.5,
                        'target': {'op': 'tool', 'name': 'sequence', 'args': {'steps': [{'keys': [], 'buttons': [], 'duration_ms': 500}]}}}
                    try:
                        row = make_row(rec, unit, split, sid+':idle', 'observed empty-input prefix during visible wave progression; intention unverified', picture, wait=True)
                        result_rows.append(row); idle['selected_wait_row'] = True; break
                    except ValueError:
                        continue
            seg['following_idle'] = idle; segments.append(seg)
            print('TOWER_BURST', sid, 'new_visible_towers', len(new), 'action_rows', seg['selected_rows'], flush=True)
    # Prevent idle rows from dominating the main action objective.
    result_rows = apply_idle_quota(result_rows, segments, review)
    for split in ['train', 'validation']:
        rs = [r for r in result_rows if r['split'] == split]
        write_rows(actor/(split+'.jsonl'), rs); files[split+'.jsonl'] = sha(actor/(split+'.jsonl'))
    manifest = {'schema': 'gga-human-observed-sft-v1',
        'rows': sum(r['split'] == 'train' for r in result_rows), 'validation_rows': sum(r['split'] == 'validation' for r in result_rows),
        'games': dict(Counter(r['game'] for r in result_rows if r['split'] == 'train')),
        'validation_games': dict(Counter(r['game'] for r in result_rows if r['split'] == 'validation')),
        'files_sha256': files, 'source_raw_files_sha256': raw_proofs,
        'builder_sha256': sha(Path(__file__)), 'native_event_verified': False, 'ppo_eligible': False,
        'semantic_action_boundaries': True, 'outcome_scope': 'conservative public-screen support; no optimality/causal/native certification',
        'sampling': {'idle_gap_seconds': idle_seconds, 'recording_split_preserved': True, 'independent_release_labels': False,
            'wait_row_weight': .25, 'wait_row_max_fraction_of_actions': .25}}
    dump(actor/'manifest.json', manifest)
    write_rows(out/'segments.jsonl', segments); write_rows(out/'review.jsonl', review)
    summary = {'schema': 'gga-tower-burst-sft-v1', 'train_rows': manifest['rows'], 'validation_rows': manifest['validation_rows'],
        'rows_by_kind_split': {s: dict(Counter(r['kind'] for r in result_rows if r['split'] == s)) for s in ['train', 'validation']},
        'recordings': {r.id: {'split': splits.get(r.id, 'review'), 'raw_complete_gestures': sum(g['closed'] for g in r.units),
            'bursts': sum(s['source_recording'] == r.id for s in segments)} for r in records},
        'segments': len(segments), 'review_items': len(review), 'independent_release_rows': 0,
        'sources_unchanged': all(sha(rec.folder/n) == h for rec in records for n, h in rec.source_hashes.items()),
        'raw_left_press_5s_histograms': {rec.id: np.histogram([e['t'] for e in rec.events
            if e['kind'] == 'pointerdown' and e.get('button') == 0], bins=np.arange(0, 306, 5))[0].tolist() for rec in records},
        'original_dataset_modified': False, 'training_launched': False, 'native_event_verified': False}
    dump(out/'build-report.json', summary)
    cards = ['<!doctype html><meta charset="utf-8"><title>Tower burst review</title><style>body{font:15px system-ui;margin:24px}img{width:46%;vertical-align:top}pre{white-space:pre-wrap}section{border-top:1px solid #ddd;padding:20px 0}</style>',
        '<h1>Tower 조작 구간·후속 결과 검토</h1><p>파란 링 타워의 지속 관측과 공개 OCR 근거. 미래 화면은 검토용이며 학습 입력에 포함하지 않음. 원본 기록·이전 자료 보존.</p>']
    for s in segments:
        e = s['evidence']
        cards += [f'<section><h2>{html.escape(s["id"])}</h2><p>{s["start_s"]:.2f}–{s["end_s"]:.2f}s · {s["split"]} · 선택 {s["selected_rows"]}행 · 새 지속 타워 {len(e["persistent_new_blue_ring_towers"])}</p>',
            f'<img loading="lazy" src="actor/{s["before_image"]}"><img loading="lazy" src="actor/{s["after_image"]}">',
            '<details><summary>구간·결과 근거</summary><pre>'+html.escape(json.dumps(s, ensure_ascii=False, indent=2))+'</pre></details></section>']
    (out/'review.html').write_text('\n'.join(cards), encoding='utf-8')
    print('TOWER_DATASET_COMPLETE', json.dumps(summary, ensure_ascii=False), flush=True)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--out', type=Path, default=HOME/'sft/tower-bursts-v1')
    parser.add_argument('--idle-seconds', type=float, default=2.5); args = parser.parse_args()
    if args.idle_seconds < 1:
        raise ValueError('idle boundary must allow a completed gesture and follow-up observation')
    build(args.out, args.idle_seconds)
