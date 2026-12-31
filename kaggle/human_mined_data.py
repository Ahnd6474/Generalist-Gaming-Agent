"""Explicit loading of mined human actions and separate OCR pseudo-labels."""
import json
from pathlib import Path

from human_sft_data import inside, sha, lines, load_human


def load_mined(root, *, split='train', allow_human_observed_inputs=False, allow_ocr_supervision=False, expected_manifest_sha=None):
    root = Path(root)
    if split not in {'train', 'validation'}:
        raise ValueError('unknown split')
    manifest_path = inside(root, 'manifest.json')
    if expected_manifest_sha and sha(manifest_path) != expected_manifest_sha:
        raise ValueError('mined manifest changed')
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    if manifest['schema'] == 'gga-human-observed-sft-v1':
        train, _ = load_human(root, allow_human_observed_inputs=allow_human_observed_inputs)
        rows = train if split == 'train' else lines(inside(root, 'validation.jsonl'))
    elif manifest['schema'] == 'gga-human-screen-aux-sft-v1':
        if not allow_ocr_supervision:
            raise ValueError('explicit OCR pseudo-label authorization required')
        for name, digest in manifest['files_sha256'].items():
            if sha(inside(root, name)) != digest:
                raise ValueError('auxiliary file changed: ' + name)
        rows = lines(inside(root, split + '.jsonl'))
        for row in rows:
            if (row.get('ocr_supervision') is not True or row.get('human_observed_input') is not False
                    or row['supervision']['future_results_in_prompt'] is not False):
                raise ValueError('OCR source must remain explicit and past-only')
    else:
        raise ValueError('unsupported mined dataset')
    expected = manifest['rows'] if split == 'train' else manifest['validation_rows']
    if len(rows) != expected:
        raise ValueError('split count differs')
    for row in rows:
        if row['split'] != split or row.get('native_event_verified') is not False or row.get('ppo_eligible') is not False:
            raise ValueError('split/provenance changed')
        if row['supervision']['future_results_in_prompt'] is not False:
            raise ValueError('future result in mined prompt')
        for message in row['messages']:
            for part in message['content']:
                if part['type'] == 'image' and part['path'] not in manifest['files_sha256']:
                    raise ValueError('unpinned image')
    return rows, manifest
