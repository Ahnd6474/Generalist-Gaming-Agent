"""Check pinned files, recording splits, actor history and inference grammar."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from human_play.paths import configure_runtime
configure_runtime()
from human_mined_data import load_mined
from human_sft_data import sha
from agent_runtime import format_request, canonical_target
from structured_actions import validate_target


def check(root):
    root = Path(root); rejected = []; splits = {'train': set(), 'validation': set()}
    build_report = json.loads((root / 'build-report.json').read_text(encoding='utf-8'))
    counts = {}; roles = Counter(); max_tokens = 0; token_lengths = []
    image_hashes = {'train': set(), 'validation': set()}
    from tokenizers import Tokenizer
    tokenizer_file = ROOT / '.tools/branch-sft-round-v1/sources/flowkite/checkpoints/sft-final/processor/tokenizer.json'
    tokenizer = Tokenizer.from_file(str(tokenizer_file))
    for category in ['actor', 'auxiliary']:
        for split in ['train', 'validation']:
            rows, spec = load_mined(root / category, split=split,
                allow_human_observed_inputs=True, allow_ocr_supervision=True,
                expected_manifest_sha=build_report['artifact_manifest_sha256'][category])
            counts[f'{category}_{split}'] = len(rows)
            for row in rows:
                try:
                    request = format_request({'messages': row['messages'], 'metadata': {'agent_role': row['role']}})
                    validate_target(canonical_target(row['target']), request['response_schema'])
                    state = json.loads(row['messages'][0]['content'][0]['text'])
                    if category == 'actor':
                        for past in state.get('recent_requests_not_confirmed_execution', []):
                            duration = sum(s['duration_ms'] for s in past['requested']['params'].get('steps', [])) / 1000
                            if past['elapsed_s'] + duration > state['elapsed_s'] + 1e-6:
                                raise ValueError('future action label in history')
                        if row['supervision']['timing'].get('invented_release') is not False:
                            # Wheel labels have no held-state program.
                            if row['target']['name'] != 'scroll':
                                raise ValueError('release provenance missing')
                    if any(k in state for k in ['outcome', 'outcome_evidence_frame', 'future_image']):
                        raise ValueError('future result in observation')
                    tokens = len(tokenizer.encode(json.dumps(canonical_target(row['target']), ensure_ascii=False), add_special_tokens=False).ids)
                    if tokens + 8 > 512:
                        raise ValueError('target cannot fit the documented 512-token response budget')
                    token_lengths.append(tokens); max_tokens = max(max_tokens, tokens)
                    roles[row['role']] += 1; splits[split].add(row['source_recording'])
                    image_hashes[split].update(spec['files_sha256'][part['path']]
                        for message in row['messages'] for part in message['content'] if part['type'] == 'image')
                except Exception as error:
                    rejected.append({'id': row['id'], 'category': category, 'split': split, 'reason': str(error)[:400]})
    if splits['train'] & splits['validation']:
        rejected.append({'reason': 'recording split leakage'})
    if image_hashes['train'] & image_hashes['validation']:
        rejected.append({'reason': 'exact image overlap between train and validation'})
    # The actual image-decoding request path is exercised for each role.
    from ppo_preflight import request_from_row
    roles_checked = set()
    for category in ['actor', 'auxiliary']:
        rows, _ = load_mined(root / category, allow_human_observed_inputs=True, allow_ocr_supervision=True)
        for row in rows:
            if row['role'] not in roles_checked:
                request = request_from_row(row, root / category)
                validate_target(canonical_target(row['target']), request['response_schema'])
                roles_checked.add(row['role'])
    report = {'passed': not rejected, 'counts': counts, 'roles': dict(roles), 'rejected': rejected,
        'maximum_target_tokens': max_tokens,
        'target_token_p95': sorted(token_lengths)[int(.95 * (len(token_lengths) - 1))],
        'tokenizer_sha256': sha(tokenizer_file), 'tokenizer_source': str(tokenizer_file.relative_to(ROOT)),
        'required_max_response_tokens': max_tokens + 8,
        'request_image_decode_roles_checked': sorted(roles_checked),
        'exact_image_overlap_between_splits': len(image_hashes['train'] & image_hashes['validation']),
        'train_recordings': sorted(splits['train']), 'validation_recordings': sorted(splits['validation']),
        'native_success_verified': False, 'scope': 'integrity, timing, provenance, grammar and request construction; no game replay'}
    (root / 'preflight.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    if rejected:
        raise ValueError('mined dataset preflight failed')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root', nargs='?', type=Path, default=ROOT / 'human_play/sft/mined-learning-v2')
    check(parser.parse_args().root)
