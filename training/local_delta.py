"""Owned-interval advantages, in calibrated units, with conserved reward mass.

This is an explicitly biased local policy-gradient auxiliary signal, not GAE.
Native whole-episode leave-one-out outcomes remain a separate PPO term.
"""

import math

from . import action_delta as legacy
from .action_delta import RewardIntegrityError

DEFAULTS = {"local_weight": 0.5, "global_std_floor": 0.02, "trajectory_budget": 64.0}
SCORE_UNITS = {
    "asteroid_capitalist": 0.02,
    "general_breakout_v1": 0.05,
    "general_pong_v1": 0.1,
    "general_tower_v2": 0.02,
}


def options(value):
    if not isinstance(value, dict) or set(value) - set(DEFAULTS):
        raise ValueError("unknown owned-local option")
    out = {**DEFAULTS, **value}
    if any(not legacy.numeric(v) or v <= 0 for v in out.values()):
        raise ValueError("local options must be positive finite numbers")
    if out["local_weight"] > 1 or out["trajectory_budget"] > 128:
        raise ValueError("excessive local shaping")
    return out


def events(game, rows, scoring, config):
    result = legacy.events(game, rows, scoring, config)
    cfg = legacy.options(config)
    for t, event in zip(rows, result):
        if not event["valid"]:
            continue
        a, b = t["reading_before"], t["reading_after"]
        da, db = a["details"], b["details"]
        parts = event["components"]
        # Charge every real loss, even after the old per-episode cap is exhausted.
        key = "opponent" if game == "general_pong_v1" else "lives"
        if game in SCORE_UNITS and a["state"] == "playing":
            change = db[key] - da[key] if key == "opponent" else da[key] - db[key]
            parts["damage"] = -change * cfg["damage_penalty"]
        if game == "general_maze_v1":
            ca = da["private_delta"].get("wall_collisions")
            cb = db["private_delta"].get("wall_collisions")
            if type(ca) is not int or type(cb) is not int or cb < ca:
                raise RewardIntegrityError("missing/reset Maze collision counter")
            parts["wall"] = -(cb - ca) * cfg["wall_penalty"]
        if game == "general_tower_v2":
            pa, pb = da["private_delta"]["paused"], db["private_delta"]["paused"]
            parts["pause"] = -cfg["pause_penalty"] if pb and not pa else 0.0
        event["reward"] = sum(parts.values())
        # Completion is represented by the native global outcome, not a second
        # local binary reward. Signed distance deltas telescope around loops.
        event["local_units"] = (
            parts["maze"] / cfg["wall_penalty"] + parts["wall"] / cfg["wall_penalty"]
            if game == "general_maze_v1"
            else parts["score"] / SCORE_UNITS.get(game, 0.05)
        ) + 3 * (parts["damage"] + parts["pause"]) / cfg["damage_penalty"]
    return result


def credit(rows, event_rows, calls_ledger, config, local_config=None):
    cfg = options(local_config or {})
    ledger = legacy.credit(rows, event_rows, calls_ledger, config)
    samples = ledger["samples"]
    invalid = {
        str(c["sample_id"])
        for c in calls_ledger["calls"]
        if c.get("invalid_decision") or c.get("delayed_rejection_cost")
    }
    for sid, sample in samples.items():
        sample["invalid_decision"] = sid in invalid
    # One symmetric scale for the entire trajectory: splitting a positive leg
    # into calls and merging its negative return leg cannot manufacture reward.
    mass = sum(abs(e.get("local_units", 0.0)) for e in event_rows if e["valid"])
    scale = min(1.0, cfg["trajectory_budget"] / mass) if mass else 1.0
    for value in samples.values():
        value["partial_return"] = 0.0
    owned_total = 0.0
    fallback_control = False
    for row, interval, event in zip(rows, ledger["intervals"], event_rows):
        if row.get("execution", {}).get("ok") and row["action"]["tool"] != "skip":
            fallback_control = (
                row["action"].get("meta", {}).get("source") == "delegating_fallback"
            )
        owners = (
            []
            if fallback_control
            else [
                sid
                for sid in interval["effect_owner_sample_ids"]
                if str(sid) not in invalid
            ]
        )
        interval["effect_owner_sample_ids"] = owners
        units = event.get("local_units", 0.0) * scale
        interval["local_units"] = units
        if event["valid"] and owners:
            owned_total += units
            for sid in owners:
                samples[str(sid)]["partial_return"] += units / len(owners)
    ledger.update(
        estimator="owned intervals only; conserved parent-child split; no future foreign rewards; no value head",
        local_unit_abs_mass=mass,
        local_unit_scale=scale,
        owned_local_total=owned_total,
        unowned_event_count=sum(
            bool(e.get("local_units")) and not interval["effect_owner_sample_ids"]
            for interval, e in zip(ledger["intervals"], event_rows)
            if e["valid"]
        ),
        nonzero_returns=sum(abs(v["partial_return"]) > 1e-8 for v in samples.values()),
    )
    if not math.isclose(
        sum(v["partial_return"] for v in samples.values()), owned_total, abs_tol=1e-8
    ):
        raise RewardIntegrityError("owned reward mass not conserved")
    return ledger


def targets(ledger, outcomes, candidate, config, local_config=None):
    cfg = options(local_config or {})
    if (
        len(outcomes) != 4
        or candidate not in range(4)
        or any(not legacy.numeric(v) for v in outcomes)
    ):
        raise RewardIntegrityError("four finite outcomes required")
    mean = sum(outcomes) / 4
    std = math.sqrt(sum((v - mean) ** 2 for v in outcomes) / 4)
    loo = (
        outcomes[candidate]
        - sum(v for i, v in enumerate(outcomes) if i != candidate) / 3
    )
    global_adv = max(-1.0, min(1.0, loo / max(std, cfg["global_std_floor"])))
    out = {}
    for sid, sample in ledger["samples"].items():
        value, cost = sample["partial_return"], sample["own_cost"]
        if (
            not legacy.numeric(value)
            or abs(value) > cfg["trajectory_budget"] + 1e-6
            or not legacy.numeric(cost)
            or not 0 <= cost <= legacy.options(config)["cost_cap"]
        ):
            raise RewardIntegrityError("invalid owned reward")
        out[sid] = (
            (0 if sample.get("invalid_decision") else global_adv)
            + cfg["local_weight"] * value
            - cost
        )
    return out
