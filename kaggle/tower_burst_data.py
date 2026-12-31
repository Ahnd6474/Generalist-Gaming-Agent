"""Load the separately versioned Tower burst replacement with explicit weights."""
from pathlib import Path
import json

from human_mined_data import load_mined


def load_tower_bursts(root, *, allow_human_observed_inputs=False, expected_manifest_sha=None):
    root = Path(root)
    records = {}; spec = None
    for split in ['train', 'validation']:
        rows, spec = load_mined(root, split=split, allow_human_observed_inputs=allow_human_observed_inputs,
            expected_manifest_sha=expected_manifest_sha)
        for row in rows:
            steps = row['target']['args']['steps']
            if row['target']['name'] != 'sequence' or not steps:
                raise ValueError('observed sequence required')
            if steps[-1]['keys'] or steps[-1]['buttons']:
                raise ValueError('observed gesture must have its actual terminal release')
            state = json.loads(row['messages'][0]['content'][0]['text'])
            proof = row['supervision']
            if proof['prompt_capture_completed_s'] > proof['observed_start_s']:
                raise ValueError('prompt sees future input')
            if row['kind'] == 'tower_observed_idle_prefix':
                if any(state['held'].get(k) for k in ['keys', 'buttons']) or any(s['keys'] or s['buttons'] for s in steps):
                    raise ValueError('idle target must not invent a release or an input')
                weight = .25
            elif row['kind'] == 'tower_complete_observed_gesture':
                if not any(s['keys'] or s['buttons'] for s in steps):
                    raise ValueError('independent release-only actor label')
                weight = 1.
            else:
                raise ValueError('unrecognized Tower label kind')
            if row.get('sft_weight') != weight:
                raise ValueError('unexpected Tower objective weight')
            row['source_weight'] = weight
        records[split] = rows
    groups = {split: {r['split_group'] for r in rows} for split, rows in records.items()}
    if groups['train'] & groups['validation']:
        raise ValueError('recording split leakage')
    return records, spec
