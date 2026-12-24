"""Real Chromium replay smoke; scripted backend, NOT learned game performance."""
import argparse
import copy
import json
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'kaggle'), str(ROOT)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=ROOT/'.tools/branch-replay-smoke')
    parser.add_argument('--full-node', action='store_true')
    args = parser.parse_args()
    import training  # noqa: F401 -- Registers the official protocol import path.
    import torch
    from training.registry import get_game
    from branch_rollout import collect_factual, collect_nodes, fork, response_for, choice, ReplayMismatch
    from branch_credit import _instantiate
    from structured_actions import validate_target
    from pipeline_common import dump
    import random

    class Scripted:
        version = 944
        temperature = .6
        supports_tool_ppo = True
        def __init__(self):
            self.torch = torch
            self.samples, self.calls = [], []
            self.next_id = 0
        def complete(self, req):
            value = {'op': 'tool', 'name': 'skip', 'args': {}}
            try:
                validate_target(value, req['response_schema'])
            except ValueError:
                for i in range(100):
                    value = _instantiate(req['response_schema'], random.Random(i))
                    try:
                        validate_target(value, req['response_schema'])
                        break
                    except ValueError:
                        pass
                else:
                    raise ValueError('no scripted valid choice')
            self.next_id += 1
            response = response_for(value, self.next_id)
            self.samples.append(SimpleNamespace(id=self.next_id, role=req['metadata']['agent_role'], version=944,
                tokens=torch.tensor([1]), old_logps=torch.tensor([0.]), inputs={'input_ids': torch.tensor([[1]])}))
            self.calls.append({'request': copy.deepcopy(req), 'response': response,
                               'sample_id': self.next_id, 'role': req['metadata']['agent_role']})
            return response

    cfg = {'branch': {'train_seconds': 3, 'step_frames': 10, 'horizon_steps': 4, 'cost_cap': .01},
           'rollout': {'runtime': {'max_calls': 4, 'max_depth': 3, 'max_tokens': 192,
                                 'max_time_s': 30, 'max_frame_actions': 8}, 'call_cost': 1e-5}}
    policy = Scripted()
    results = []
    for name in ['general_memory_v1', 'general_target_v1', 'general_maze_v1']:
        game = get_game(name, store=ROOT/'.tools/tool-learning-v1/runtime/data/games')
        factual = collect_factual(policy, game, 1961001, 1963001, cfg, None)
        print('SMOKE_INITIAL', name, json.dumps(factual['initial']['reading']), flush=True)
        for target in sorted({0, min(2, len(factual['calls'])-1)}):
            try:
                result = fork(policy, game, factual, target, choice(factual['calls'][target]['response']), 1964001, cfg, None)
                results.append({'game': name, 'target': target, **result})
            except ReplayMismatch as error:
                results.append({'game': name, 'target': target, 'replay_verified': False, 'error': str(error)})
        dump(args.out/'results.json', {'scope': 'scripted CPU actual browser replay only; not Qwen performance', 'results': results})
        if args.full_node and name == 'general_target_v1':
            cfg['branch'].update(nodes_per_episode=1, candidates=4, policy_draws=2, suffix_repeats=1, min_margin=1e-4)
            cfg['sampling_seed'] = 1963000
            _, corrections, nodes = collect_nodes(policy, game, factual, cfg, None)
            dump(args.out/'full-node.json', {'scope': 'scripted CPU plumbing only; not training or Qwen score',
                'nodes': nodes, 'correction_count': len(corrections)})
            if not nodes or any(not n.get('credit', {}).get('accepted') for n in nodes):
                raise RuntimeError('full actual browser node failed: '+str(nodes))
    print(json.dumps(results, ensure_ascii=False, indent=2))
    if any(not r['replay_verified'] for r in results):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
