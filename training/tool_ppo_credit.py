"""Execution-boundary credit ledger and trajectory-relative GRPO advantages."""

from __future__ import annotations

import copy
import hashlib
import math
from itertools import pairwise

from .joint_policy import discounted_returns


def initial_fingerprint(obs):
    import io

    from PIL import Image

    image = Image.open(io.BytesIO(obs.image)).convert("RGB")
    return {
        "pixels_sha256": hashlib.sha256(image.tobytes()).hexdigest(),
        "size": list(image.size),
        "frame": obs.frame,
        "elapsed_s": obs.elapsed_s,
        "controls": obs.info.get("controls"),
    }


def group_advantages(outcomes, utilities, epsilon=1e-8):
    if len(outcomes) < 2 or len(outcomes) != len(utilities):
        raise ValueError("group needs at least two measured trajectories")
    if any(not math.isfinite(x) for x in [*outcomes, *utilities]):
        raise ValueError("nonfinite group reward")
    # Cost-only differences must not teach idle/zero-score candidates to do less.
    informative = max(outcomes) - min(outcomes) > epsilon
    raw_utilities = list(utilities)
    distinct = sorted(set(outcomes))
    min_gap = min((b - a for a, b in pairwise(distinct)), default=0.0)
    cost_cap = 0.1 * min_gap
    if informative:
        utilities = [
            outcome - min(cost_cap, max(0.0, outcome - utility))
            for outcome, utility in zip(outcomes, utilities)
        ]
    mean = sum(utilities) / len(utilities)
    std = math.sqrt(sum((x - mean) ** 2 for x in utilities) / len(utilities))
    return {
        "advantages": [(x - mean) / max(std, epsilon) for x in utilities]
        if informative
        else [0.0] * len(utilities),
        "informative": informative,
        "mean": mean,
        "std": std,
        "outcomes": outcomes,
        "raw_utilities": raw_utilities,
        "cost_cap": cost_cap,
        "utilities": utilities,
        "scope": "same initial game/seed, complete interactive trajectories",
        "cost_only_ties_skipped": not informative,
    }


def call_credit(transitions, cfg):
    from .option_credit import option_metadata
    rows = copy.deepcopy(transitions)
    known={sid for row in rows for sid in row['sample_ids']}
    active, deferred = [], []
    progress = [
        r.get("score_delta") if r.get("game_reward_valid") else None for r in rows
    ]
    returns = discounted_returns(
        progress, [r["duration_s"] for r in rows], cfg["gamma_per_second"]
    )
    calls = []
    total_cost = 0.0
    delayed_penalties = {}
    for index, row in enumerate(rows):
        ids = row["sample_ids"]
        source = row["action"].get("meta", {}).get("source", "")
        execution = row.get("execution", {})
        executed = bool(execution.get("ok"))
        error = str(execution.get("error", ""))
        attempted = executed or bool(error and not error.startswith("episode-ended"))
        option=option_metadata(row,known)
        if executed and option:
            origin=option['origin']
            if option['phase']=='start':
                if origin not in ids:raise ValueError('option start does not match its sampled caller')
                active=[];deferred=list(ids)
            elif option['phase']=='act':
                active=deferred if origin in deferred else [origin]
                deferred=[]
            elif option['phase']=='finish':
                had_control=origin in active
                deferred=[]
                if not had_control:active=[]
                if option['status']=='failed' or option['status']=='uncertain' and not had_control:
                    delayed_penalties.setdefault(origin,cfg['invalid_cost'])
        elif executed:
            if ids and source in {
                "planning_yield",
                "host_tool_object_yield",
                "host_tool_track_yield",
                "host_tool_maze_yield",
            }:
                deferred = list(ids)
            elif not ids and source in {
                "late_grounded_skill",
                "host_tool_object_action",
                "host_tool_paddle_track",
                "host_tool_maze_nav",
            }:
                if deferred:
                    active, deferred = deferred, []
            elif (
                ids
                and row["action"]["tool"] != "skip"
                and source != "delegating_fallback"
            ):
                active, deferred = list(ids), []
        if source in {
            "host_tool_object_lost",
            "host_tool_object_not_actionable",
            "host_tool_maze_lost",
        }:
            if deferred:
                sid = deferred[-1]
                delayed_penalties[sid] = (
                    delayed_penalties.get(sid, 0.0) + cfg["invalid_cost"]
                )
            deferred = []
        # An interval is owned by the last EXECUTED control, including the next
        # model's inference. Read calls/yields do not acquire old control credit.
        row["effect_owner_sample_ids"] = list(active)
        row["deferred_owner_sample_ids"] = list(deferred)
        row["effect_credit_observed"] = bool(active) and row.get(
            "game_reward_valid", False
        )
        events = {
            e.get("sample_id"): e
            for e in row["trace"].get("events", [])
            if e.get("sample_id") is not None
        }
        for call in row["calls"]:
            sid = call["sample_id"]
            event = events.get(sid, {})
            result = event.get("tool_result", {})
            invalid = event.get("operation") == "invalid" or result.get("status") in {
                "tool_error",
                "object_not_actionable",
                "object_not_found",
                "no_visible_paddle_capability",
                "maze_not_confidently_visible",
            }
            if (
                ids
                and sid == ids[-1]
                and (
                    row["trace"].get("status") == "fallback"
                    or (attempted and not executed)
                )
            ):
                invalid = True
            cost = (
                (
                    cfg["call_cost"]
                    + cfg["token_cost"] * len(call["generated_token_ids"])
                    + cfg["time_cost"] * call["latency_s"]
                    + cfg["invalid_cost"] * int(invalid)
                )
                if attempted
                else 0.0
            )
            total_cost += cost
            calls.append(
                {
                    "sample_id": sid,
                    "role": call["role"],
                    "step": row["step"],
                    "operation": event.get("operation"),
                    "tool": event.get("tool_call", {}).get("name"),
                    "executed_decision": executed,
                    "eligible_for_update": attempted,
                    "invalid_decision": invalid,
                    "reward_start_s": row["elapsed_s"],
                    "observed_progress_return": returns[index] if executed else None,
                    "own_cost": cost,
                    "return_after_own_cost": returns[index] - cost
                    if executed and returns[index] is not None
                    else None,
                    "credit_scope": "future return after execution boundary; internal call chain shares outcome",
                }
            )
    by_id = {c["sample_id"]: c for c in calls}
    for sid, penalty in delayed_penalties.items():
        if sid not in by_id:
            raise ValueError("delayed rejection has no originating call")
        if by_id[sid]['invalid_decision']:continue
        by_id[sid]["own_cost"] += penalty
        by_id[sid]["delayed_rejection_cost"] = penalty
        if by_id[sid]["return_after_own_cost"] is not None:
            by_id[sid]["return_after_own_cost"] -= penalty
        total_cost += penalty
    assert len({c["sample_id"] for c in calls}) == len(calls)
    return {
        "calls": calls,
        "intervals": rows,
        "total_call_cost": total_cost,
        "progress_sum": sum(x for x in progress if x is not None),
        "note": "No synthetic host-step samples. Group objective uses final task outcome minus these per-call costs once; outcome GRPO, not per-tool causal marginal estimation.",
    }
