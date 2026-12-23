"""Create new-seed native teacher episodes reserved for loss validation only."""
from __future__ import annotations

import json
import os
import sys
import traceback
from functools import partial
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / '.tools/game-pipeline-v1/runtime'


def generate(out, seed=1892001, only=None):
    sys.path[:0] = [str(ROOT), str(ROOT / 'kaggle'), str(RUNTIME / 'generalist-gaming-agent')]
    os.environ['GGA_HARNESS_ROOT'] = str(RUNTIME / 'generalist-gaming-agent')
    if not hasattr(os, 'getloadavg'):
        os.getloadavg = lambda: (0., 0., 0.)
    from training import success_demonstrations as demos
    from training.registry import get_game
    from training.tower_hold_data import tower, asteroid
    demos.get_game = partial(get_game, store=RUNTIME / 'data/games')
    original = demos.Planner

    class PartialInvaders(original):
        def success(self, state):
            if self.game == 'general_invaders_v1':
                return state['score'] >= 200 and state['lives'] > 0
            return super().success(state)

    # Planner names its game attribute game; checked by a native trial below.
    demos.Planner = PartialInvaders
    demos.GOALS['general_invaders_v1'] = 'At least200 points while alive; partial-wave validation demonstration'
    out.mkdir(parents=True, exist_ok=True)
    games = ['general_tower_v2', 'general_memory_v1', 'general_mines_v1',
        'general_laser_v1', 'general_target_v1', 'general_dive_v1', 'general_invaders_v1',
        'general_gravity_v1', 'general_maze_v1', 'general_breakout_v1',
        'general_pong_v1', 'external_2048_v2', 'asteroid_capitalist']
    if only:
        games = [game for game in games if game in only]
    results = []
    for game in games:
        folder = out / 'episodes' / f'{game}-{seed}'
        if (folder / 'summary.json').exists():
            result = json.loads((folder / 'summary.json').read_text())
        else:
            try:
                if game == 'general_tower_v2':
                    result = tower(seed, (800,900), out, split='validation')
                elif game == 'asteroid_capitalist':
                    result = asteroid(seed, out, split='validation')
                else:
                    result = demos.collect(game, seed, 'validation', out, max_steps=1600 if game=='general_pong_v1' else 800)
            except Exception:
                result = {'game':game, 'seed':seed, 'success':False, 'error':traceback.format_exc()}
                folder.mkdir(parents=True, exist_ok=True)
                (folder / 'summary.json').write_text(json.dumps(result, indent=2)+'\n')
        results.append(result)
        (out / 'generation-summary.json').write_text(json.dumps(results, indent=2)+'\n')
        print('LOSS_VALIDATION_EPISODE',game,seed,result.get('success'),result.get('rows',0),flush=True)
    return results


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=ROOT / '.tools/loss-validation-v1/native')
    parser.add_argument('--seed', type=int, default=1892001)
    parser.add_argument('--games', nargs='+')
    args = parser.parse_args()
    generate(args.out.resolve(), args.seed, args.games)
