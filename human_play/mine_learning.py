"""Build past-only action SFT and separately identified OCR supervision.

Reads existing recordings; never replays a game, changes a recorder or launches
training. Output must be a fresh project directory. Auxiliary returns are
offline annotations, not claims that the human called an agent tool.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import copy
import hashlib
import json
from pathlib import Path
import re
import shutil

from human_play.paths import ROOT, HOME, configure_runtime

configure_runtime()
from human_input_program import event_time
from human_sft_data import prepare, lines, sha, inside, load_human
from human_play.episodes import source_signature


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def write_rows(path, rows):
    path.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows), encoding='utf-8')


def phase_evidence(texts):
    """Require literal terminal/menu wording, never infer success from points."""
    patterns = [
        ('result_success', r'\b(you win|you won|victory|level complete|all pairs)\b'),
        ('result_failure', r'\b(game over|you died|defeat|you lose|you lost)\b'),
        ('result_end', r'\b(time up|time[’\x27]?s up|round over)\b'),
        ('paused', r'\b(paused|game paused|resume game)\b'),
        ('loading', r'\bloading\b'),
        ('menu', r'\b(press space to start|start game|start run|select class)\b'),
    ]
    for phase, pattern in patterns:
        evidence = [t['text'] for t in texts if re.search(pattern, t['text'], re.I)]
        if evidence:
            return phase, evidence[0]
    return None


def action_end(row, event):
    """Include observed label horizon and the motor's explicit quantization."""
    timing = row['supervision']['timing']
    duration = timing.get('observed_window_ms', 0)
    if row['target']['name'] == 'sequence':
        duration = max(duration, sum(s['duration_ms'] for s in row['target']['args']['steps']))
    return event_time(event) + duration / 1000


def add_history(row, earlier):
    """Only completed earlier labels may become this decision's context."""
    row = copy.deepcopy(row)
    state = json.loads(row['messages'][0]['content'][0]['text'])
    # Legacy rows sometimes label elapsed_s at capture start and the row time
    # at capture completion. Use the earlier bound, never assume simultaneity.
    horizon = min(row['active_elapsed_s'], state.get('elapsed_s', row['active_elapsed_s']))
    context = []
    for prev, event, end in earlier:
        if (prev['source_episode'] != row['source_episode'] or
                prev.get('active_segment', 0) != row.get('active_segment', 0)):
            continue
        if end > horizon or prev['source_view_seq'] >= row['source_view_seq']:
            continue
        if row['active_elapsed_s'] - event_time(event) > 8:
            continue
        target = prev['target']
        # Very long drags would crowd out the current observation.
        if len(json.dumps(target, ensure_ascii=False)) > 600:
            continue
        context.append({'observed_frame': prev['source_view_seq'], 'elapsed_s': event_time(event),
            'requested': {'tool': target['name'], 'params': target['args']},
            'source': 'recorded-human-input; native effect unverified'})
    state['recent_requests_not_confirmed_execution'] = context[-2:]
    row['messages'][0]['content'][0]['text'] = json.dumps(state, ensure_ascii=False)
    row['supervision'].update(past_input_context=len(context[-2:]), future_results_in_prompt=False)
    return row


def check_alignment(row, source, episode):
    """A source image must have finished capture before the actual input."""
    event = source['events'][row['source_event']]
    frame = source['frames'][row['source_view_seq']]
    if row.get('episode_boundary_uncertain'):
        return 'uncertain_episode'
    if frame['capture_after']['performance_ms'] > event['performance_ms']:
        return 'image_capture_after_input'
    if row.get('situation_phase') in {'paused', 'loading'}:
        return 'noninteractive_phase'
    if row.get('episode_boundary_uncertain') or not episode['start_frame'] <= frame['seq'] <= episode['end_frame']:
        return 'episode_boundary'
    if action_end(row, event) > source['frame_end_times'][episode['end_frame']]:
        return 'action_extends_beyond_episode'
    state = json.loads(row['messages'][0]['content'][0]['text'])
    size = [state['game']['width'], state['game']['height']]
    viewport = frame['capture_after'].get('viewport', {'width': size[0], 'height': size[1]})
    end = event_time(event) + row['supervision']['timing'].get('observed_window_ms', 0) / 1000
    for later in source['event_list']:
        t = event_time(later)
        if t <= event_time(event):
            continue
        if t > end:
            break
        if later.get('active_segment', 0) != event.get('active_segment', 0):
            return 'pause_crossing'
    # A resize during a multi-event program changes coordinate projection.
    for f in source['frame_list']:
        t = f.get('active_elapsed_s', f['elapsed_wall_s'])
        if event_time(event) <= t <= action_end(row, event):
            if f['capture_after'].get('viewport', viewport) != viewport:
                return 'resize_during_action'
    return None


def choose_holdout(sources):
    """Only withhold a whole recording when another of that game remains."""
    by_game = defaultdict(list)
    for source, data in sources.items():
        by_game[data['meta']['game']].append(source)
    return {sorted(ids)[-1] for ids in by_game.values() if len(ids) >= 2}


def build(converted, recordings, annotations, out, candidates, *, per_game=512, per_situation=8):
    out = Path(out).resolve(); candidates = Path(candidates).resolve()
    for p in [out, candidates]:
        if not p.is_relative_to(ROOT):
            raise ValueError('project output required')
    if out.exists():
        raise FileExistsError('use a new output directory; existing data are retained')
    source_manifest = json.loads((converted / 'manifest.json').read_text(encoding='utf-8'))
    for name in ['train.jsonl', 'episodes.jsonl']:
        if sha(converted / name) != source_manifest['files_sha256'][name]:
            raise ValueError('converted input changed: ' + name)
    if not candidates.exists():
        prepare(converted, recordings, candidates, per_game=per_game, per_situation=per_situation)
    values, candidate_spec = load_human(candidates, allow_human_observed_inputs=True)
    if (candidate_spec['sampling']['per_game'] != per_game or
            candidate_spec['sampling']['per_situation'] != per_situation or
            candidate_spec['source_converted_manifest_sha256'] != sha(converted / 'manifest.json') or
            candidate_spec['input_program_sha256'] != sha(ROOT / 'kaggle/human_input_program.py')):
        raise ValueError('candidate view differs; use a fresh candidate directory')
    sources = {}; raw_hashes = {}
    for recording in sorted({r['source_recording'] for r in values}):
        folder = recordings / recording
        fs = lines(folder / 'frames.jsonl'); es = lines(folder / 'events.jsonl')
        sources[recording] = {'folder': folder, 'frames': {f['seq']: f for f in fs},
            'frame_list': fs, 'events': {e['event_id']: e for e in es}, 'event_list': es,
            'frame_end_times': {f['seq']: f.get('active_elapsed_s', f['elapsed_wall_s']) for f in fs},
            'meta': json.loads((folder / 'session.json').read_text(encoding='utf-8'))}
        raw_hashes[recording] = {n: sha(folder / n) for n in ['session.json', 'frames.jsonl', 'events.jsonl']}
        if raw_hashes[recording] != candidate_spec['source_raw_files_sha256'][recording]:
            raise ValueError('raw recording changed after candidate preparation')
    holdout = choose_holdout(sources)
    episodes = {e['id']: e for e in lines(converted / 'episodes.jsonl')}
    rejected = []; actor = []; history = defaultdict(list)
    actor_dir = out / 'actor'; auxiliary_dir = out / 'auxiliary'
    actor_dir.mkdir(parents=True); auxiliary_dir.mkdir()
    split_for = lambda recording: 'validation' if recording in holdout else 'train'
    for row in sorted(values, key=lambda r: (r['source_recording'], r['source_event'])):
        source = sources[row['source_recording']]
        reason = check_alignment(row, source, episodes[row['source_episode']])
        if reason:
            rejected.append({'id': row['id'], 'game': row['game'], 'reason': reason}); continue
        key = (row['source_episode'], row.get('active_segment', 0))
        event = source['events'][row['source_event']]
        enriched = add_history(row, history[key])
        enriched['split'] = split_for(row['source_recording'])
        enriched['origin'] = 'aligned-human-input-history'
        enriched['id'] = hashlib.sha256((row['id'] + ':mined-input-history-v1').encode()).hexdigest()
        enriched['source_action_row_id'] = row['id']
        enriched['supervision']['selection'] = 'causal-observation-and-boundary-check; no success claim'
        actor.append(enriched)
        history[key].append((row, event, action_end(row, event)))
    if not actor or not {r['game'] for r in actor if r['split'] == 'train'} == set(candidate_spec['games']):
        raise ValueError('empty actor dataset or missing training game')

    auxiliary = []; auxiliary_rejected = Counter()
    for recording, source in sources.items():
        folder = annotations / recording
        if not (folder / 'segmentation.json').is_file():
            continue
        segmentation = json.loads((folder / 'segmentation.json').read_text(encoding='utf-8'))
        if segmentation['source_signature'] != source_signature(source['folder']):
            raise ValueError('stale screen annotations: ' + recording)
        source['annotation_sha256'] = sha(folder / 'observations.jsonl')
        observations = lines(folder / 'observations.jsonl')
        # Bound repeated HUD images. Terminal/menu evidence is retained first.
        observations.sort(key=lambda o: (phase_evidence([t for t in o.get('texts', []) if t.get('score', 0) >= .97]) is None, o['frame_seq']))
        selected = 0
        for observation in observations:
            if selected >= 64:
                break
            frame = source['frames'][observation['frame_seq']]
            frame_episodes = [e for e in episodes.values() if e['source_recording'] == recording
                and e['start_frame'] <= frame['seq'] <= e['end_frame']]
            if not frame_episodes or frame_episodes[0]['boundary']['confidence'] == 'provisional':
                auxiliary_rejected['uncertain_episode'] += 1; continue
            meta = source['meta']; img = inside(source['folder'], frame['image'])
            from PIL import Image
            with Image.open(img) as im:
                width, height = im.size
            texts = []
            for t in observation.get('texts', []):
                if t.get('score', 0) < .97 or not t.get('text', '').strip():
                    continue
                box = [round(v) for v in t['box']]
                if len(box) != 4 or not (0 <= box[0] < box[2] <= width and 0 <= box[1] < box[3] <= height):
                    auxiliary_rejected['ocr_box_outside_image'] += 1; continue
                texts.append({'text': t['text'].strip(), 'box': box, 'score': t['score']})
            if not texts:
                continue
            ep = frame_episodes[0]
            base = {'game': meta['game'], 'seed': meta['seed'], 'source_recording': recording,
                'source_episode': ep['id'], 'split_group': recording, 'split': split_for(recording),
                'source_view_seq': frame['seq'], 'source_actor': 'offline-ocr-annotation',
                'native_event_verified': False, 'human_observed_input': False, 'ppo_eligible': False,
                'audit_status': 'pseudo-label', 'ocr_supervision': True,
                'supervision': {'source': observation.get('method'), 'confidence_threshold': .97,
                    'future_results_in_prompt': False, 'human_used_agent_tools': False,
                    'source_annotation_sha256': source['annotation_sha256']}}
            state = {'game': {'width': width, 'height': height, 'description': meta['description'], 'controls': meta['controls']},
                'active_agent': 'perceive', 'allowed_callees': [], 'remaining_internal_calls': 0,
                'memory': {}, 'elapsed_s': frame.get('active_elapsed_s', frame['elapsed_wall_s']),
                'frame': frame['seq']}
            summary = 'Visible text boxes (image pixels): '
            for text in texts:
                segment = json.dumps({'text': text['text'], 'box': text['box']}, ensure_ascii=False, separators=(',', ':'))
                if len(summary + segment) <= 180:
                    summary += segment + ';'
                if len(summary) >= 160:
                    break
            if summary == 'Visible text boxes (image pixels): ':
                continue
            relative = f'images/{recording}/{img.name}'
            parts = lambda s: [{'type': 'text', 'text': json.dumps(s, ensure_ascii=False)}, {'type': 'image', 'path': relative}]
            state['task'] = 'Read a few visible text labels and their text boxes in original image pixels. Report observed text only; do not infer button bounds or click success.'
            perception = {**copy.deepcopy(base), 'id': f'{recording}:{frame["seq"]}:ocr-text', 'role': 'perceive',
                'kind': 'visible-text-grounding', 'messages': [{'role': 'user', 'content': parts(state)}],
                'target': {'op': 'return', 'result': {'summary': summary.rstrip(';')}}}
            auxiliary.append(perception); selected += 1
            explicit = phase_evidence(texts)
            if explicit:
                phase, evidence = explicit
                state['active_agent'] = 'critic'
                state['task'] = 'Classify only the current visible screen using explicit menu, pause, loading or terminal words. Do not judge past action quality or future results.'
                target_summary = f'Visible phase: {phase}. Evidence: {json.dumps(evidence, ensure_ascii=False)}.'
                if len(target_summary) <= 180:
                    auxiliary.append({**copy.deepcopy(base), 'id': f'{recording}:{frame["seq"]}:visible-phase',
                        'role': 'critic', 'kind': 'visible-phase-verification',
                        'messages': [{'role': 'user', 'content': parts(state)}],
                        'target': {'op': 'return', 'result': {'summary': target_summary}}})

    # A common menu screenshot can be byte-identical in different recordings.
    # Remove exact image overlap from the holdout as well as recording overlap.
    image_digests = {}
    def input_hashes(category, row):
        digests = []
        for message in row['messages']:
            for part in message['content']:
                if part['type'] != 'image':
                    continue
                relative = part['path']
                path = (inside(candidates, relative) if category == 'actor' else
                    inside(sources[row['source_recording']]['folder'], 'images/' + Path(relative).name))
                key = str(path)
                if key not in image_digests:
                    image_digests[key] = sha(path)
                digests.append(image_digests[key])
        return digests
    training_images = {digest for category, rows in [('actor', actor), ('auxiliary', auxiliary)]
        for row in rows if row['split'] == 'train' for digest in input_hashes(category, row)}
    overlap_removed = Counter()
    def remove_overlap(category, rows):
        kept = []
        for row in rows:
            if row['split'] == 'validation' and set(input_hashes(category, row)) & training_images:
                overlap_removed[category] += 1
            else:
                kept.append(row)
        return kept
    actor = remove_overlap('actor', actor); auxiliary = remove_overlap('auxiliary', auxiliary)

    def package(folder, rows, source_images, schema):
        files = {}
        for row in rows:
            for message in row['messages']:
                for part in message['content']:
                    if part['type'] != 'image' or part['path'] in files:
                        continue
                    relative = part['path']; src = source_images(row, relative)
                    dst = folder / relative; dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(src, dst); files[relative] = sha(dst)
        for split in ['train', 'validation']:
            write_rows(folder / (split + '.jsonl'), [r for r in rows if r['split'] == split])
            files[split + '.jsonl'] = sha(folder / (split + '.jsonl'))
        train = [r for r in rows if r['split'] == 'train']; validation = [r for r in rows if r['split'] == 'validation']
        manifest = {'schema': schema, 'rows': len(train), 'validation_rows': len(validation),
            'games': dict(Counter(r['game'] for r in train)), 'validation_games': dict(Counter(r['game'] for r in validation)),
            'files_sha256': files, 'source_raw_files_sha256': raw_hashes,
            'source_converted_manifest_sha256': sha(converted / 'manifest.json'),
            'split_unit': 'whole-recording', 'holdout_recordings': sorted(holdout),
            'validation_scope': 'held-out recordings only; most games have one recording and no independent human validation',
            'original_recordings_modified': False, 'native_event_verified': False, 'ppo_eligible': False,
            'audit_status': 'representation-checked; no native replay or success certification',
            'preparer_sha256': sha(Path(__file__)), 'future_results_in_actor_prompt': False}
        if schema == 'gga-human-observed-sft-v1':
            manifest.update(human_observed_inputs_are_not_native_verified=True,
                input_representation='observed-state-transitions-v2-with-past-inputs',
                sampling=candidate_spec['sampling'], input_program_sha256=candidate_spec['input_program_sha256'])
        else:
            manifest.update(ocr_supervision=True, minimum_ocr_confidence=.97,
                human_agent_tool_execution_claimed=False, default_training_weight=.25)
        dump(folder / 'manifest.json', manifest)
        return manifest

    actor_spec = package(actor_dir, actor, lambda r, rel: inside(candidates, rel), 'gga-human-observed-sft-v1')
    aux_spec = package(auxiliary_dir, auxiliary,
        lambda r, rel: inside(sources[r['source_recording']]['folder'], 'images/' + Path(rel).name),
        'gga-human-screen-aux-sft-v1')
    write_rows(out / 'excluded-actions.jsonl', rejected)
    # Preserve analysis-only evidence without upgrading it to success labels.
    evidence = ROOT / '.tools/human-evidence-audit-v1'
    for name in ['effect-evidence.jsonl', 'outcome-evidence.jsonl']:
        if (evidence / name).is_file():
            shutil.copyfile(evidence / name, out / ('analysis-only-' + name))
    for recording, expected in raw_hashes.items():
        for name, digest in expected.items():
            if sha(recordings / recording / name) != digest:
                raise ValueError('source changed during build')
    report = {'schema': 'gga-mined-human-learning-v1', 'candidate_rows': len(values),
        'actor_train': actor_spec['rows'], 'actor_validation': actor_spec['validation_rows'],
        'actor_games': actor_spec['games'], 'actor_validation_games': actor_spec['validation_games'],
        'actor_rows_with_past_actions': sum(r['supervision']['past_input_context'] > 0 for r in actor),
        'actor_observed_release_programs': sum(r['supervision']['timing'].get('release_observed', False) for r in actor),
        'actor_target_kinds': dict(Counter(r['target']['name'] for r in actor)),
        'excluded_actions': dict(Counter(r['reason'] for r in rejected)),
        'auxiliary_train': aux_spec['rows'], 'auxiliary_validation': aux_spec['validation_rows'],
        'auxiliary_roles': dict(Counter(r['role'] for r in auxiliary)),
        'exact_train_image_overlap_removed_from_validation': dict(overlap_removed),
        'auxiliary_rejections': dict(auxiliary_rejected), 'holdout_recordings': sorted(holdout),
        'native_verified_rows_added': 0, 'human_tool_usage_labels_invented': 0,
        'raw_metadata_unchanged': True, 'training_started': False,
        'artifact_manifest_sha256': {'actor': sha(actor_dir / 'manifest.json'), 'auxiliary': sha(auxiliary_dir / 'manifest.json')}}
    dump(out / 'build-report.json', report)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--converted', type=Path, default=HOME / 'converted/episodes-20261226-v1')
    parser.add_argument('--recordings', type=Path, default=HOME / 'recordings')
    parser.add_argument('--annotations', type=Path, default=HOME / 'annotations')
    parser.add_argument('--out', type=Path, default=HOME / 'sft/mined-learning-v2')
    parser.add_argument('--candidates', type=Path, default=ROOT / '.tools/human-mined-learning-v1/candidates')
    args = parser.parse_args()
    result = build(args.converted, args.recordings, args.annotations, args.out, args.candidates)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
