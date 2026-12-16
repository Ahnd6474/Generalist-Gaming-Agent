"""Bound auxiliary supervision by actual target tokens while retaining each source."""

from __future__ import annotations

import collections
import random


def choose(kinds, sources, costs, fraction=0.10, seed=20261210):
    core = {"jat", "procgen", "smallworlds", "coinrun", "gui"}
    keep = {i for i, k in enumerate(kinds) if k in core}
    core_tokens = sum(costs[i] for i in keep)
    budget = int(core_tokens * fraction / (1 - fraction))
    groups = collections.defaultdict(list)
    for i, k in enumerate(kinds):
        if k not in core:
            groups[(k, sources[i])].append(i)
    mandatory = set()
    for indices in groups.values():
        mandatory.add(min(indices, key=lambda i: (costs[i], i)))
    keep |= mandatory
    spent = sum(costs[i] for i in mandatory)
    remaining = max(0, budget - spent)
    bykind = collections.defaultdict(list)
    for indices in groups.values():
        for i in indices:
            if i not in mandatory:
                bykind[kinds[i]].append(i)
    rng = random.Random(seed)
    for indices in bykind.values():
        rng.shuffle(indices)
    allowance = {k: remaining // max(1, len(bykind)) for k in bykind}
    selected_per_kind = collections.Counter()
    for kind, indices in sorted(bykind.items()):
        for i in indices:
            if selected_per_kind[kind] + costs[i] <= allowance[kind]:
                keep.add(i)
                selected_per_kind[kind] += costs[i]
    aux_tokens = sum(costs[i] for i in keep if kinds[i] not in core)
    return sorted(keep), {
        "core_target_tokens": core_tokens,
        "auxiliary_token_budget": budget,
        "auxiliary_target_tokens": aux_tokens,
        "auxiliary_fraction": aux_tokens / max(1, core_tokens + aux_tokens),
        "auxiliary_sources_retained": len(groups),
        "mandatory_exceeds_budget": spent > budget,
    }
