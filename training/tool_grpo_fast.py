"""Balance same-host two-GPU GRPO work, retaining the audited PPO updater."""

from __future__ import annotations

import socket
from contextlib import contextmanager

from .tool_grpo_update import update_group_policy


def balanced_indices(costs, world_size):
    """Deterministic longest-first assignment with equally bounded sample counts."""
    if type(world_size) is not int or world_size < 1:
        raise ValueError("positive world size required")
    if any(type(c) is not int or c < 1 for c in costs):
        raise ValueError("positive integer costs required")
    cap = (len(costs) + world_size - 1) // world_size
    bins, loads = [[] for _ in range(world_size)], [0] * world_size
    for i in sorted(range(len(costs)), key=lambda i: (-costs[i], i)):
        rank = min(
            (r for r in range(world_size) if len(bins[r]) < cap),
            key=lambda r: (loads[r], len(bins[r]), r),
        )
        bins[rank].append(i)
        loads[rank] += costs[i]
    return [sorted(v) for v in bins], loads


def rebalance(samples, returns, weights, mask, ctx, *, max_exchange_mib=1024):
    def check():
        if (
            len(samples) != len(returns)
            or len(samples) != len(weights)
            or len(samples) != len(mask)
        ):
            raise ValueError("sample/return/weight/mask length mismatch")
        if type(max_exchange_mib) is not int or not 1 <= max_exchange_mib <= 4096:
            raise ValueError("invalid exchange budget")
        total = 0
        for s in samples:
            for t in [*s.inputs.values(), s.tokens, s.old_logps]:
                if t is not None:
                    if t.device.type != "cpu":
                        raise ValueError("balance only serialized CPU rollout tensors")
                    total += t.numel() * t.element_size()
        return {"bytes": total, "host": socket.gethostname(), "count": len(samples)}

    local, _ = ctx.stage("GRPO-balance-validate", check)
    infos = ctx.gather(local)
    if (
        len({x["host"] for x in infos}) != 1
        or max(x["bytes"] for x in infos) > max_exchange_mib * 1024**2
    ):
        return (
            samples,
            returns,
            weights,
            mask,
            {"balanced": False, "reason": "host or exchange budget", "inputs": infos},
        )
    payload = list(zip(samples, returns, weights, mask))
    gathered = ctx.gather(payload)
    records = [
        (source, index, *row)
        for source, part in enumerate(gathered)
        for index, row in enumerate(part)
    ]
    costs = [
        s.inputs["input_ids"].shape[-1] + s.tokens.numel() + 512
        for _, _, s, _, _, _ in records
    ]
    assignments, loads = balanced_indices(costs, ctx.world_size)
    chosen = [records[i] for i in assignments[ctx.rank]]
    before = [
        sum(costs[i] for i, row in enumerate(records) if row[0] == r)
        for r in range(ctx.world_size)
    ]
    summary = {
        "balanced": True,
        "source_counts": [len(x) for x in gathered],
        "assigned_counts": [len(x) for x in assignments],
        "source_estimated_work": before,
        "assigned_estimated_work": loads,
        "cost": "prompt+response tokens +512 call overhead",
        "assignment": [
            [
                {
                    "source_rank": records[i][0],
                    "source_index": records[i][1],
                    "sample_id": records[i][2].id,
                }
                for i in ids
            ]
            for ids in assignments
        ],
        "scope": "same input multiset and trajectory weights; minibatch ordering changes",
    }
    ctx.same("GRPO-balanced-manifest", summary)
    return (
        [x[2] for x in chosen],
        [x[3] for x in chosen],
        [x[4] for x in chosen],
        [x[5] for x in chosen],
        summary,
    )


@contextmanager
def update_execution(
    policy, *, cache_memory_mib=2048, checkpointing=True, **unsupported
):
    """Retain original model kernels/checkpointing; only enlarge exact host cache."""
    if unsupported or checkpointing is not True:
        raise ValueError("experimental kernel/checkpoint changes are not enabled")
    if type(cache_memory_mib) is not int or not 1 <= cache_memory_mib <= 4096:
        raise ValueError("invalid host cache budget")
    yield {"cache_memory_mib": cache_memory_mib}
    policy.grpo_execution_stats = {"checkpointing": "unchanged", "kernels": "unchanged"}


def update_group_policy_fast(
    policy, samples, returns, ctx, *, execution=None, **kwargs
):
    execution = dict(execution or {})
    balance = execution.pop("balance", True)
    exchange = execution.pop("max_exchange_mib", 1024)
    if type(balance) is not bool:
        raise ValueError("balance must be bool")
    weights = kwargs.pop("sample_weights")
    mask = kwargs.pop("teacher_mask", None)
    mask = list(mask) if mask is not None else [True] * len(samples)
    summary = {"balanced": False, "reason": "disabled"}
    if balance:
        samples, returns, weights, mask, summary = rebalance(
            samples, returns, weights, mask, ctx, max_exchange_mib=exchange
        )
    cfg = dict(kwargs.pop("cfg"))
    with update_execution(policy, **execution) as override:
        cfg.update(override)
        result = update_group_policy(
            policy,
            samples,
            returns,
            ctx,
            cfg=cfg,
            sample_weights=weights,
            teacher_mask=mask,
            **kwargs,
        )
    return {
        **result,
        "execution": {
            "cache_memory_mib": cfg["cache_memory_mib"],
            **summary,
            "kernels": "unchanged",
            "checkpointing": "unchanged",
        },
    }
