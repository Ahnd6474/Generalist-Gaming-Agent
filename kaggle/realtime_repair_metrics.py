"""Report normalized taps, uncertainty recovery and real head applications."""
from pathlib import Path
from goal_chain_metrics import export as goals
from human_sft_data import lines
from pipeline_common import dump


def export(out,sets):
    goals(out,sets);out=Path(out);cases=[]
    for arm,episodes in sets.items():
        for ep in episodes:
            if ep['game'] not in {'general_tower_v2','general_target_v1'}:continue
            rows=lines(out/f'{arm}-{ep["game"]}-{ep["seed"]}'/'transitions.jsonl')
            metas=[r['action']['meta'] for r in rows]
            cases.append({'arm':arm,'game':ep['game'],'seed':ep['seed'],
                'tap_normalizations':sum('tap_release_normalization' in m for m in metas),
                'uncertainty_handoffs':sum(m.get('source')=='public_uncertainty_handoff' for m in metas),
                'head_proposals':sum('coordinate_head' in m for m in metas),
                'head_accepted':sum(m.get('coordinate_head',{}).get('accepted',False) for m in metas),
                'motion_head_accepted':sum(m.get('target_motion_head',{}).get('accepted',False) for m in metas),
                'held_keyboard_observations':sum(bool(r['observation']['held']['keys']) for r in rows)})
    dump(out/'repair-control-analysis.json',{'cases':cases,'native_state_in_controller':False,'PPO_enabled':False})
