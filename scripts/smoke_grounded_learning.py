"""Actual browser public-teacher/timed replay checks; not Qwen evaluation."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'kaggle'), str(ROOT)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', type=Path, default=ROOT/'.tools/grounded-v2-smoke')
    p.add_argument('--seconds', type=int, default=45)
    p.add_argument('--games', nargs='+', default=['general_memory_v1','general_target_v1','general_maze_v1'])
    args = p.parse_args()
    import training  # noqa: F401 -- Registers the official protocol import path.
    from training.registry import get_game
    from grounded_teacher import PublicTeacher
    from branch_rollout import collect_factual, fork, choice
    from offline_ocr import OCRProcess
    from pipeline_common import dump
    cfg = {'branch': {'train_seconds': args.seconds, 'step_frames': 4, 'horizon_steps': 100,
            'horizon_seconds': 15, 'call_frames': 20, 'discount_per_second': .99, 'cost_cap': .001},
           'rollout': {'runtime': {'max_calls': 4, 'max_depth': 3, 'max_tokens': 192,
                'max_time_s': 30, 'max_frame_actions': 8}, 'call_cost': 1e-5}}
    results = []
    with OCRProcess(ROOT/'.tools/perception/venv/Scripts/python.exe', ROOT/'.tools/perception/bundle') as ocr:
        for name in args.games:
            teacher = PublicTeacher(1971001, ocr)
            game = get_game(name, store=ROOT/'.tools/tool-learning-v1/runtime/data/games')
            factual = collect_factual(teacher, game, 1971001, 1973001, cfg, ocr)
            row = {'game': name, 'calls': len(factual['calls']), 'outcome': factual['outcome'],
                   'reading': factual['final_reading'], 'roles': sorted({r['role'] for r in teacher.records}),
                   'choices': [r['target'] for r in teacher.records], 'source': factual['source']}
            # Replay a real recorded prefix into another public teacher. This
            # verifies deterministic time charging, held inputs and tool clocks.
            index = min(2, len(factual['calls'])-1)
            try:
                row['replay'] = fork(teacher, game, factual, index, choice(factual['calls'][index]['response']),
                    1974001, cfg, ocr, continuation=PublicTeacher(1974001, ocr))
            except BaseException as error:
                row['replay_error'] = repr(error)
            results.append(row)
            dump(args.out/'results.json', {'scope': 'public scripted teacher and real browser; no Qwen or optimizer', 'episodes': results})
            print('GROUNDED_SMOKE', json.dumps({k:v for k,v in row.items() if k not in {'choices','replay'}}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
