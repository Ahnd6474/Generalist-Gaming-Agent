"""Native-verified correction rows, exact context deduplication and data gates."""
import copy
import hashlib
import json
from collections import Counter, defaultdict


def context_key(request):
    from agent_runtime import payloads
    state, images, _ = payloads(request['messages'])
    # Role, memory, tool results, controls, actual pixels and input state remain.
    # Incidental counter IDs/timing alone cannot manufacture unique examples.
    for key in ['frame', 'elapsed_s', 'frame_id', 'parent_frame_id']:
        state.pop(key, None)
    value = {'state': state, 'images': images, 'role': request.get('metadata', {}).get('agent_role')}
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def teacher_winner(candidates, outcomes, margin):
    original = candidates[0]
    base = outcomes.get(original.key, [])
    if len(base) < 2 or any(not x.get('valid') or not x.get('replay_verified') for x in base):
        return None
    winners = []
    for candidate in candidates:
        rows = outcomes.get(candidate.key, [])
        if candidate.source != 'forced' or len(rows) != len(base):
            continue
        if all(r.get('valid') and r.get('replay_verified') and r['task_return']-b['task_return'] > margin
               for r, b in zip(rows, base)):
            winners.append(candidate)
    return max(winners, key=lambda c: sum(r['task_return'] for r in outcomes[c.key])/len(base), default=None)


def correction_row(request, value, game, seed, *, kind, evidence):
    from structured_actions import order_required, validate_target
    value = order_required(copy.deepcopy(value), request['response_schema'])
    validate_target(value, request['response_schema'])
    return {'id': context_key(request), 'request': copy.deepcopy(request), 'target': value,
            'game': game, 'seed': seed, 'role': request['metadata']['agent_role'],
            'origin': 'forced-counterfactual', 'ppo_eligible': False,
            'supervision_kind': kind, 'native_verified': True, 'evidence': evidence}


def deduplicate(rows):
    unique = {}
    for row in rows:
        key = (row['game'], row['id'])
        if key not in unique or (row['supervision_kind'] == 'root-correction' and unique[key]['supervision_kind'] != 'root-correction'):
            unique[key] = row
    return list(unique.values())


def data_gate(rows, games, cfg):
    rows = deduplicate(rows)
    by_game = Counter(r['game'] for r in rows)
    seeds = defaultdict(set)
    for row in rows:
        if not row.get('native_verified') or row.get('ppo_eligible') is not False:
            raise ValueError('unverified or PPO-eligible teacher row')
        seeds[row['game']].add(row['seed'])
    roots = sum(r['supervision_kind'] == 'root-correction' for r in rows)
    roles = Counter(r['role'] for r in rows)
    gaps = []
    if len(rows) < cfg['min_rows']:
        gaps.append('unique_rows')
    if roots < cfg['min_root_corrections']:
        gaps.append('root_corrections')
    for game in games:
        if by_game[game] < cfg['min_rows_per_game']:
            gaps.append('rows:'+game)
        if len(seeds[game]) < cfg['min_seeds_per_game']:
            gaps.append('seeds:'+game)
    if sum(n for r, n in roles.items() if r != 'main') < cfg.get('min_subagent_rows', 0):
        gaps.append('subagent_rows')
    return {'passed': not gaps, 'gaps': gaps, 'unique_rows': len(rows),
            'root_corrections': roots, 'games': dict(by_game), 'roles': dict(roles),
            'seeds': {g: sorted(s) for g, s in seeds.items()}}
