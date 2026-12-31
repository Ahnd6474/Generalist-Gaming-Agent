"""Unpaused full-round corrections, original37-game retention and MSE placements."""
import json
from pathlib import Path


def load_records(cfg):
    from goal_chain_data import load_records as base
    records,validation,plan=base(cfg)
    for row,_,origin,*_ in records+validation:
        if origin!='goal-chain-correction':continue
        if row.get('realtime_unpaused') is not True:raise ValueError('new correction is not unpaused')
        if row['game']=='general_target_v1':
            v=row['verification']
            if not v.get('full_target_round') or v['round_duration_s']<28.5 or v['final']['state']!='terminal':raise ValueError('Target full30-second native round required')
            if row['kind']=='tracked_target_proposal' and row['target'].get('name')=='click':
                p=row.get('deferred_execution_proof',{})
                if p.get('physical_tool')!='click' or p['native_after']['details']['hits']<=p['native_before']['details']['hits']:raise ValueError('unverified deferred target shot')
    root=Path(cfg['outcome_input'])/'head-data'
    head={s:[json.loads(l) for l in (root/(s+'.jsonl')).read_text().splitlines()] for s in ['train','validation']}
    if len(head['train'])<32 or len(head['validation'])<12:raise ValueError('MSE placement coverage missing')
    def image_paths(row):return [part['path'] for m in row['messages'] if isinstance(m['content'],list) for part in m['content'] if part['type']=='image']
    if {p for r in head['train'] for p in image_paths(r)} & {p for r in head['validation'] for p in image_paths(r)}:raise ValueError('MSE image split overlap')
    if any(r.get('head_placement_verified') is not True for rows in head.values() for r in rows):raise ValueError('unverified MSE labels')
    motion=Path(cfg['outcome_input'])/'motion-data'
    motion_spec=json.loads((motion/'manifest.json').read_text())
    if motion_spec['rows']<128 or motion_spec['validation_rows']<32:raise ValueError('native target MSE truth missing')
    plan.update(head_training_rows=len(head['train']),head_validation_rows=len(head['validation']),
        coordinate_head_restored=True,coordinate_objective='continuous normalized MSE',
        common_before_after_harness='tap-and-public-uncertainty-v1',target_full_rounds=True,
        native_target_mse_rows=motion_spec['rows'],native_target_mse_validation_rows=motion_spec['validation_rows'])
    return records,validation,plan
