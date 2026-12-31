"""Explicit weighted loading of per-game, screen-supported human replacements."""
import json
from pathlib import Path

from human_mined_data import load_mined


def load_game_units(root, *, allow_human_observed_inputs=False, expected_manifest_sha=None, require_games=None):
    root=Path(root);records={};spec=None
    for split in ['train','validation']:
        rows,spec=load_mined(root,split=split,allow_human_observed_inputs=allow_human_observed_inputs,
            expected_manifest_sha=expected_manifest_sha)
        for row in rows:
            target=row['target'];proof=row['supervision']
            if target.get('op')!='tool' or target.get('name')!='sequence':raise ValueError('only actual recorded input programs')
            steps=target['args']['steps']
            if not steps:raise ValueError('empty sequence')
            persists=bool(steps[-1]['keys'] or steps[-1]['buttons'])
            if persists!=proof.get('terminal_state_persists',False):raise ValueError('held endpoint provenance mismatch')
            start=proof['observed_start_s']
            if proof['prompt_capture_completed_s']>start:raise ValueError('future screenshot in prompt')
            state=json.loads(row['messages'][0]['content'][0]['text'])
            for earlier in state.get('recent_requests_not_confirmed_execution',[]):
                if earlier['observed_end_s']>state['elapsed_s']:raise ValueError('future input history')
            for card in state.get('memory',{}).get('cards',{}).values():
                if card['last_seen_s']>state['elapsed_s'] or card['last_seen_frame']>state['frame']:raise ValueError('future Memory card')
            if not any(s['keys'] or s['buttons'] or 'x' in s for s in steps) and row['kind']!='tower_observed_idle_prefix':
                raise ValueError('independent release-only label')
            weight=row.get('sft_weight',1.)
            if weight not in {1.,.5,.25}:raise ValueError('unexpected observation weight')
            row['source_weight']=weight
        records[split]=rows
    if {r['split_group'] for r in records['train']}&{r['split_group'] for r in records['validation']}:
        raise ValueError('outcome/episode split leakage')
    if require_games:
        for split,rows in records.items():
            if set(require_games)-{r['game'] for r in rows}:raise ValueError('missing per-game '+split+' labels')
    return records,spec
