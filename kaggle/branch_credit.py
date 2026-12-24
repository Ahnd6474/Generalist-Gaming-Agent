"""LOLS-style one-deviation comparisons and Vine-style Monte Carlo credit.

Forced/schema-stratified proposals are NEVER policy-distributed value samples
or PPO experience. Repeated policy draws retain their multiplicity for V(s).
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from dataclasses import dataclass, field


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def action_key(value):
    # Memory is part of the decision: two equal inputs with different memories
    # can produce different subsequent policies and cannot be merged.
    normalized = copy.deepcopy(value)
    if normalized.get('op') == 'tool':
        args = normalized.setdefault('args', {})
        if normalized.get('name') == 'click':
            args.setdefault('button', 'left')
        if normalized.get('name') == 'object_action':
            args.setdefault('mode', 'click')
    return hashlib.sha256(canonical(normalized).encode()).hexdigest()


def family(value):
    return value.get('op', ''), value.get('name', value.get('agent', ''))


@dataclass
class Candidate:
    value: dict
    source: str
    policy_draws: list = field(default_factory=list)
    key: str = ''
    evidence: dict = field(default_factory=dict)

    def __post_init__(self):
        self.key = action_key(self.value)


def _instantiate(schema, rng, hint=None):
    """Propose schema-valid alternatives, without reading native game state."""
    if 'oneOf' in schema or 'anyOf' in schema:
        choices = schema.get('oneOf', schema.get('anyOf'))
        return _instantiate(rng.choice(choices), rng, hint)
    if 'enum' in schema:
        return copy.deepcopy(rng.choice(schema['enum']))
    kind = schema.get('type')
    if kind == 'object':
        return {key: _instantiate(schema.get('properties', {}).get(key, {}), rng,
                                 hint.get(key) if isinstance(hint, dict) else None)
                for key in schema.get('required', [])}
    if kind == 'array':
        count = schema.get('minItems', 0)
        if not count and schema.get('maxItems', 1):
            count = rng.randrange(2)
        return [_instantiate(schema.get('items', {}), rng) for _ in range(count)]
    if kind in {'integer', 'number'}:
        lo, hi = schema.get('minimum', 0), schema.get('maximum', 1)
        if isinstance(hint, (int, float)) and not isinstance(hint, bool):
            span = max(1, (hi-lo)*.05)
            val = max(lo, min(hi, hint+rng.choice([-1, 1])*span))
        else:
            val = rng.choice([lo, (lo+hi)/2, hi])
        return int(round(val)) if kind == 'integer' else val
    if kind == 'boolean':
        return bool(rng.randrange(2))
    if kind == 'null':
        return None
    if kind == 'string':
        val = hint if isinstance(hint, str) and hint else 'Use visible evidence to choose and execute the next useful action.'
        return val[:schema.get('maxLength', len(val))]
    return {}


def make_candidates(request, original, policy_draws, *, count=4, seed=0, ocr=None):
    """Keep 4..6 distinct decisions; raw MC draws are separately mapped to keys.

    Sampling duplicates are not discarded from the value estimator. A node with
    fewer than four available valid decisions is rejected, never padded.
    """
    from structured_actions import validate_target
    if type(count) is not int or not 4 <= count <= 6:
        raise ValueError('candidate count must be 4..6')
    schema = request['response_schema']
    validate_target(original, schema)
    candidates = [Candidate(copy.deepcopy(original), 'factual')]
    by_key = {candidates[0].key: candidates[0]}
    for index, draw in enumerate(policy_draws):
        validate_target(draw, schema)
        key = action_key(draw)
        if key not in by_key:
            if len(candidates) >= count:
                raise ValueError('policy draws exceed the candidate budget')
            by_key[key] = Candidate(copy.deepcopy(draw), 'policy')
            candidates.append(by_key[key])
        by_key[key].policy_draws.append(index)
    from grounded_candidates import grounded_pool
    pool, public = grounded_pool(request, seed=seed, ocr=ocr)
    # No random-schema fallback. If the public evidence cannot support four
    # distinct decisions, defer this node instead of padding with meaningless UI.
    while len(candidates) < count:
        available = [p for p in pool if action_key(p['value']) not in by_key]
        if not available:
            raise ValueError('insufficient distinct publicly grounded candidates; node deferred')
        proposal = available[0]
        candidate = Candidate(proposal['value'], 'forced', evidence={**public,
            'reason': proposal['reason'], 'category': proposal['category']})
        candidates.append(candidate)
        by_key[candidate.key] = candidate
    return candidates


def monte_carlo_credit(candidates, outcomes, *, min_margin=1e-4):
    """Q(original)-V(policy), using only independent policy root draws for V.

    outcomes[key] = [{task_return, cost, valid, replay_verified}, ...]. Task
    differences must exist before costs can affect learning; no cost-only reward.
    Values are finite-horizon returns, not unbiased full-episode Q estimates.
    """
    means, task_means = {}, {}
    for c in candidates:
        rows = outcomes.get(c.key, [])
        if not rows or any(not r.get('valid') or not r.get('replay_verified') for r in rows):
            return {'accepted': False, 'reason': 'missing/invalid/unverified branch'}
        if any(not math.isfinite(r['task_return']) or not math.isfinite(r['cost'])
               or r['cost'] < 0 for r in rows):
            raise ValueError('nonfinite or negative branch return/cost')
        task_means[c.key] = sum(r['task_return'] for r in rows)/len(rows)
    task_spread = max(task_means.values())-min(task_means.values())
    informative = task_spread > min_margin
    for c in candidates:
        rows = outcomes[c.key]
        means[c.key] = sum(r['task_return']-(r['cost'] if informative else 0)
                           for r in rows)/len(rows)
    policy_values = [means[c.key] for c in candidates for _ in c.policy_draws]
    if len(policy_values) < 2:
        return {'accepted': False, 'reason': 'requires two independent policy root draws'}
    value = sum(policy_values)/len(policy_values)
    original = candidates[0]
    advantage = means[original.key]-value
    # In particular, forced candidates cannot manufacture a PPO advantage when
    # the actual policy's own alternatives all have equal native outcomes.
    policy_task = [task_means[c.key] for c in candidates if c.policy_draws]
    on_policy_informative = max([task_means[original.key], *policy_task])-min(
        [task_means[original.key], *policy_task]) > min_margin
    if not on_policy_informative:
        advantage = 0.0
    forced = [c for c in candidates if c.source == 'forced'
              and task_means[c.key]-task_means[original.key] > min_margin
              and means[c.key]-means[original.key] > min_margin
              and len(outcomes[c.key]) == len(outcomes[original.key])
              and all(left['task_return']-right['task_return'] > min_margin
                      for left, right in zip(outcomes[c.key], outcomes[original.key]))]
    best = max(forced, key=lambda c: means[c.key], default=None)
    return {'accepted': True, 'advantage': advantage, 'q_original': means[original.key],
            'v_policy_mc': value, 'policy_draw_count': len(policy_values),
            'native_spread': task_spread, 'on_policy_informative': on_policy_informative,
            'correction_key': best.key if best else None,
            'candidate_values': means, 'native_values': task_means,
            'estimator': 'finite-horizon Q(factual)-V(independent policy root draws)',
            'forced_candidates_in_value_baseline': False}


def ppo_record(sample, game, advantage, *, origin, root_verified=False):
    if origin not in {'factual', 'policy-root'} or getattr(sample, 'collection_origin', None) in {'forced', 'auxiliary', 'counterfactual-continuation'}:
        raise ValueError('only actual factual decisions may enter PPO')
    if origin == 'policy-root' and (not root_verified or getattr(sample, 'collection_origin', None) != 'policy-root'):
        raise ValueError('policy root needs captured sampling and verified execution at a factual state')
    if getattr(sample, 'old_logps', None) is None:
        raise ValueError('PPO needs actual captured behavior probabilities')
    return {'sample': sample, 'game': game, 'weight': 1., 'advantage': float(advantage),
            'experience_origin': origin, 'credit_method': 'vine-mc' if origin == 'factual' else 'policy-root-mc-loo'}


def root_advantages(candidates, outcomes, draws, *, margin=1e-4):
    """LOO baseline for actually sampled policy roots at factual visited states.

    Forced candidates and counterfactual CONTINUATION tokens remain ineligible.
    Duplicate root draws retain multiplicity; each excludes its own draw from
    the baseline. This is a sampled-root extension, not original VinePPO.
    """
    import statistics
    keys = [candidates[0].key]+[action_key(v) for v in draws]
    if len(keys) < 3:
        raise ValueError('need factual action and two independent policy root draws')
    native = [sum(r['task_return'] for r in outcomes[k])/len(outcomes[k]) for k in keys]
    if max(native)-min(native) <= margin:
        return [0.]*len(keys)
    q = [sum(r['task_return']-r['cost'] for r in outcomes[k])/len(outcomes[k]) for k in keys]
    scale = max(.02, statistics.pstdev(q))
    return [max(-5., min(5., (value-(sum(q)-value)/(len(q)-1))/scale)) for value in q]
