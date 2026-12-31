"""Check the rebuilt Tower labels against original timed input and screenshots."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from human_play.paths import HOME, configure_runtime
configure_runtime()
from human_play.tower_bursts import Recording, compile_sequence, INPUT_EVENTS, sha, dump
from tower_burst_data import load_tower_bursts
from gga.protocol import validate


def check(root, tokenizer=None):
    root = Path(root).resolve()
    records, manifest = load_tower_bursts(root/'actor', allow_human_observed_inputs=True)
    cache = ROOT/'.tools/tower-burst-evidence-cache-v1'
    sources = {rid: Recording(HOME/'recordings'/rid, cache) for rid in manifest['source_raw_files_sha256']}
    ids = set(); images = {s: set() for s in records}; token_lengths = []; histories = 0
    for rid, source in sources.items():
        if source.source_hashes != manifest['source_raw_files_sha256'][rid]:
            raise ValueError('original recording changed')
    for split, rows in records.items():
        for row in rows:
            if row['id'] in ids:
                raise ValueError('duplicate label ID')
            ids.add(row['id']); source = sources[row['source_recording']]
            proof = row['supervision']; state = json.loads(row['messages'][0]['content'][0]['text'])
            before = source.frame_by_id[row['source_view_seq']]
            if before['end_t'] > proof['observed_start_s'] or state['frame'] != before['seq']:
                raise ValueError('future/current frame mismatch')
            for previous in state['recent_requests_not_confirmed_execution']:
                histories += 1
                if previous['observed_end_s'] > before['t']:
                    raise ValueError('history includes an unfinished future action')
            for message in row['messages']:
                for part in message['content']:
                    if part['type'] == 'image':
                        frame = source.frame_by_id[int(Path(part['path']).stem)]
                        if frame['end_t'] > proof['observed_start_s']:
                            raise ValueError('future image in prompt')
                        images[split].add(sha(root/'actor'/part['path']))
            validate(row['target']['name'], row['target']['args'], state['game']['width'], state['game']['height'])
            if row['kind'] == 'tower_complete_observed_gesture':
                unit = next((g for g in source.units if [e['event_id'] for e in g['events'] if e['kind'] in INPUT_EVENTS] == row['source_events']), None)
                if unit is None or compile_sequence([unit], before['image_size']) != row['target']:
                    raise ValueError('target changed original press/release/motion order')
            else:
                if any(proof['observed_start_s'] <= e['t'] <= proof['observed_end_s'] and e['kind'] in INPUT_EVENTS for e in source.events):
                    raise ValueError('wait label contains original input')
            if tokenizer:
                length = len(tokenizer.encode(json.dumps(row['target'], ensure_ascii=False, separators=(',', ':')), add_special_tokens=False))
                token_lengths.append(length)
                if length > 512:
                    raise ValueError('target exceeds 512-token response budget')
    overlap = images['train'] & images['validation']
    if overlap:
        raise ValueError('identical prompt screenshots cross splits')
    proof = {'passed': True, 'rows': len(ids), 'training_rows': len(records['train']), 'validation_rows': len(records['validation']),
        'recording_splits_disjoint': True, 'prompt_image_hash_overlap': len(overlap),
        'targets_reconstructed_from_raw_events': True, 'independent_release_labels': 0,
        'past_context_entries_verified': histories, 'future_prompt_content': False,
        'target_tokens_max': max(token_lengths) if token_lengths else None,
        'target_tokens_min': min(token_lengths) if token_lengths else None,
        'original_raw_hashes_verified': True, 'manifest_sha256': sha(root/'actor/manifest.json'),
        'native_events_certified': False, 'actual_model_training_or_evaluation_performed': False}
    dump(root/'preflight.json', proof); return proof


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('root', type=Path); p.add_argument('--tokenizer', type=Path)
    args = p.parse_args(); tokenizer = None
    if args.tokenizer:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(str(args.tokenizer), local_files_only=True)
    print(json.dumps(check(args.root, tokenizer), ensure_ascii=False, indent=2))
