"""Private event rewards and execution-owned Monte Carlo PPO targets."""

from __future__ import annotations

import math
from collections import deque


class RewardIntegrityError(ValueError):
    """Quarantine a whole candidate group instead of inventing game rewards."""


DEFAULTS = {
    "global_weight": 1.0,
    "local_weight": 0.25,
    "damage_penalty": 0.025,
    "wall_penalty": 0.002,
    "maze_weight": 0.2,
    "pause_penalty": 0.025,
    "cost_cap": 0.01,
    "local_return_cap": 1.0,
    "gamma_per_second": 1.0,
}
DIRECTIONS = {
    "ArrowUp",
    "ArrowRight",
    "ArrowDown",
    "ArrowLeft",
    "w",
    "a",
    "s",
    "d",
    "W",
    "A",
    "S",
    "D",
}


def options(value):
    if not isinstance(value, dict) or set(value) - set(DEFAULTS):
        raise ValueError("unknown delta PPO option")
    result = {**DEFAULTS, **value}
    if any(
        type(v) not in {int, float} or not math.isfinite(v) or v <= 0
        for v in result.values()
    ):
        raise ValueError("delta parameters must be finite and positive")
    # Undiscounted, fixed-horizon MC; signed Maze deltas telescope, including timeout.
    if result["gamma_per_second"] != 1 or result["local_return_cap"] != 1:
        raise ValueError("v1 uses fixed-horizon undiscounted bounded MC returns")
    if result["global_weight"] != 1 or result["local_weight"] > 0.25:
        raise ValueError("global objective must dominate bounded local objective")
    if (
        max(
            result[k]
            for k in ["damage_penalty", "wall_penalty", "pause_penalty", "cost_cap"]
        )
        > 0.1
        or result["maze_weight"] > 0.25
    ):
        raise ValueError("excessive shaping budget")
    return result


def measured(r):
    return isinstance(r, dict) and (
        (r.get("metric_valid") is True and r.get("state") in {"playing", "terminal"})
        or (r.get("state") == "menu" and r.get("value") == 0)
    )


def numeric(v):
    return type(v) in {int, float} and math.isfinite(v)


def distance(maze):
    """BFS over (cell, key acquired), not a single preferred path."""
    try:
        grid, pos, goal, key = (maze[k] for k in ["grid", "player", "exit", "key"])
        n = len(grid)
        if not 1 <= n <= 64 or any(len(row) != n for row in grid):
            raise ValueError("grid shape")
        if any(type(w) is not int or not 0 <= w <= 15 for row in grid for w in row):
            raise ValueError("wall mask")
        for p in [pos, goal] + ([key] if key is not None else []):
            if len(p) != 2 or any(type(x) is not int or not 0 <= x < n for x in p):
                raise ValueError("cell")
        start = (*pos, key is None or pos == key)
        queue, seen = deque([(start, 0)]), {start}
        while queue:
            (x, y, acquired), d = queue.popleft()
            if [x, y] == goal and acquired:
                return d, 2 * n * n
            for dx, dy, wall, opposite in [
                (0, -1, 1, 4),
                (1, 0, 2, 8),
                (0, 1, 4, 1),
                (-1, 0, 8, 2),
            ]:
                nx, ny = x + dx, y + dy
                if not (0 <= nx < n and 0 <= ny < n) or grid[y][x] & wall:
                    continue
                if grid[ny][nx] & opposite:
                    raise ValueError("inconsistent shared walls")
                state = (nx, ny, acquired or [nx, ny] == key)
                if state not in seen:
                    seen.add(state)
                    queue.append((state, d + 1))
        raise ValueError("unreachable objective")
    except (KeyError, TypeError, ValueError) as exc:
        raise RewardIntegrityError("invalid private Maze state: " + str(exc)) from exc


def events(game, rows, scoring, config):
    """Each row already spans execution through the NEXT inference, before input."""
    cfg = options(config)
    reference = scoring["reference"]
    floor = scoring.get("floor", 0) or 0
    if not numeric(reference) or not numeric(floor) or reference <= floor:
        raise RewardIntegrityError("invalid score reference")
    out, terminal, previous, damage_used, wall_used, pause_used = (
        [],
        False,
        None,
        0.0,
        0.0,
        0.0,
    )
    for index, t in enumerate(rows):
        execution = t.get("execution", {})
        if not execution.get("ok") and str(execution.get("error", "")).startswith(
            "episode-ended"
        ):
            if index != len(rows) - 1:
                raise RewardIntegrityError("unexecuted hole in episode")
            out.append({"valid": False, "reward": None, "components": {}})
            continue
        a, b = t.get("reading_before"), t.get("reading_after")
        if not (measured(a) and measured(b)):
            raise RewardIntegrityError("missing event interval")
        if terminal or a["state"] == "terminal":
            raise RewardIntegrityError("post-terminal play/restart")
        if a["state"] == "playing" and b["state"] == "menu":
            raise RewardIntegrityError("reset to menu")
        # Reward-only snapshots must join exactly, never bridge gaps.
        if previous is not None and (
            a.get("value") != previous.get("value")
            or a.get("details") != previous.get("details")
            or a["state"] != previous["state"]
        ):
            raise RewardIntegrityError("discontinuous event boundaries")
        previous = b
        terminal = b["state"] == "terminal"
        parts = {"score": 0.0, "damage": 0.0, "maze": 0.0, "wall": 0.0, "pause": 0.0}
        if not (numeric(a.get("value")) and numeric(b.get("value"))):
            raise RewardIntegrityError("invalid native metric")
        if b["value"] < a["value"]:
            raise RewardIntegrityError("score reset/decrease")
        # Difference of bounded current score; never award a score twice on restart.
        norm = lambda v: min(1.0, max(0.0, (v - floor) / (reference - floor)))
        parts["score"] = norm(b["value"]) - norm(a["value"])
        da, db = a.get("details", {}), b.get("details", {})
        if (
            game
            in {
                "asteroid_capitalist",
                "general_breakout_v1",
                "general_invaders_v1",
                "general_tower_v2",
                "general_pong_v1",
            }
            and a["state"] == "playing"
        ):
            key = "opponent" if game == "general_pong_v1" else "lives"
            va, vb = da.get(key), db.get(key)
            if not (numeric(va) and numeric(vb)) or min(va, vb) < 0:
                raise RewardIntegrityError("missing damage metric: " + key)
            change = vb - va if key == "opponent" else va - vb
            if change < 0:
                raise RewardIntegrityError("lives restored/opponent score reset")
            penalty = min(0.2 - damage_used, change * cfg["damage_penalty"])
            damage_used += penalty
            parts["damage"] = -penalty
        if game == "general_tower_v2":
            pa, pb = (
                da.get("private_delta", {}).get("paused"),
                db.get("private_delta", {}).get("paused"),
            )
            if type(pa) is not bool or type(pb) is not bool:
                raise RewardIntegrityError("missing pause telemetry")
            penalty = min(
                0.1 - pause_used, cfg["pause_penalty"] if pb and not pa else 0
            )
            pause_used += penalty
            parts["pause"] = -penalty
            # Use kills only: purchases and starting a wave are not progress.
            ka, kb = da.get("kill_points"), db.get("kill_points")
            if not (numeric(ka) and numeric(kb)) or kb < ka:
                raise RewardIntegrityError("missing/reset kill metric")
            parts["score"] = norm(kb) - norm(ka)
        if game == "general_maze_v1":
            ma, mb = da.get("private_delta"), db.get("private_delta")
            if (
                not (isinstance(ma, dict) and isinstance(mb, dict))
                or ma.get("grid") != mb.get("grid")
                or ma.get("exit") != mb.get("exit")
            ):
                raise RewardIntegrityError("missing or reset Maze")
            if ma.get("key") is None and mb.get("key") is not None:
                raise RewardIntegrityError("Maze key restored")
            if (
                not (type(da.get("moves")) is int and type(db.get("moves")) is int)
                or db["moves"] < da["moves"]
            ):
                raise RewardIntegrityError("Maze counter reset/missing")
            before, scale = distance(ma)
            after, scale_b = distance(mb)
            if scale != scale_b:
                raise RewardIntegrityError("Maze dimensions changed")
            parts["maze"] = cfg["maze_weight"] * (before - after) / scale
            action = t.get("action", {})
            directional = (
                action.get("tool") == "press_key"
                and action.get("params", {}).get("key") in DIRECTIONS
            )
            if (
                execution.get("ok")
                and directional
                and ma["player"] == mb["player"]
                and not db.get("won")
            ):
                penalty = min(0.1 - wall_used, cfg["wall_penalty"])
                wall_used += penalty
                parts["wall"] = -penalty
        out.append({"valid": True, "reward": sum(parts.values()), "components": parts})
    return out


def credit(rows, event_rows, calls_ledger, config):
    """Read/delegate requests wait for new control; old holds keep prior effects."""
    cfg = options(config)
    if len(rows) != len(event_rows):
        raise RewardIntegrityError("event alignment mismatch")
    eligible = {
        c["sample_id"]: c for c in calls_ledger["calls"] if c["eligible_for_update"]
    }
    from .option_credit import option_metadata
    known={c['sample_id'] for c in calls_ledger['calls']}
    if any(not numeric(c["own_cost"]) or c["own_cost"] < 0 for c in eligible.values()):
        raise RewardIntegrityError("invalid call cost")
    if any(e["valid"] and not numeric(e["reward"]) for e in event_rows):
        raise RewardIntegrityError("invalid event reward")
    active, pending, anchors, intervals, parents, callers = [], [], {}, [], {}, {}
    for i, (t, event) in enumerate(zip(rows, event_rows)):
        ids = [sid for sid in t["sample_ids"] if sid in eligible]
        for e in t.get("trace", {}).get("events", []):
            frame, parent = e.get("frame_id"), e.get("parent_id")
            if frame is not None:
                parents[frame] = parent
            if e.get("operation") == "call" and e.get("sample_id") in eligible:
                callers[e.get("child_id")] = e["sample_id"]
        a = t["action"]
        source = a.get("meta", {}).get("source", "")
        executed = t.get("execution", {}).get("ok") is True
        option=option_metadata(t,known)
        if executed and option and option['phase']=='start':
            if option['origin'] not in ids:raise RewardIntegrityError('option caller is not eligible at its start')
            active=[];pending=list(ids)
        if executed and option and option['phase']=='finish':
            if option['origin'] not in anchors:active=[]
            pending=[]
        if source in {
            "host_tool_object_lost",
            "host_tool_object_not_actionable",
            "host_tool_maze_lost",
        }:
            pending = []  # Abandoned requests cannot claim a later unrelated click.
        if (
            executed
            and source != "delegating_fallback"
            and t.get("trace", {}).get("status") != "fallback"
        ):
            pending = list(dict.fromkeys(pending + ids))
        deferred = source in {
            "host_tool_object_action",
            "host_tool_paddle_track",
            "host_tool_maze_nav",
            "late_grounded_skill",
        }
        if option and option['phase']=='act':
            deferred=True
            if option['origin'] not in pending:pending.append(option['origin'])
        if (
            executed
            and a["tool"] != "skip"
            and source != "delegating_fallback"
            and (ids or deferred)
            and not (option and option['phase'] in {'start','finish'})
        ):
            chain, frame, seen = [], t.get("trace", {}).get("control_owner"), set()
            while frame is not None and frame not in seen:
                seen.add(frame)
                if frame in callers:
                    chain.append(callers[frame])
                frame = parents.get(frame)
            active = list(dict.fromkeys(chain + pending))
            pending = []
            for sid in active:
                anchors.setdefault(sid, i)
        intervals.append(
            {"step": t["step"], "effect_owner_sample_ids": list(active), **event}
        )
    # Complete finite rollout, no invented critic/GAE or timeout bootstrap.
    future, returns = 0.0, [None] * len(rows)
    for i in reversed(range(len(rows))):
        e = event_rows[i]
        if not e["valid"]:
            continue  # Only an explicitly unexecuted tail is allowed by events().
        future += e["reward"]
        returns[i] = future
    values = {}
    total_cost = sum(c["own_cost"] for c in eligible.values())
    # Bound the TOTAL cost once per trajectory, preserving individual cost ratios.
    cost_scale = min(1.0, cfg["cost_cap"] / total_cost) if total_cost else 0.0
    for sid, call in eligible.items():
        anchor = anchors.get(sid)
        local = returns[anchor] if anchor is not None else 0.0
        values[str(sid)] = {
            "anchor": anchor,
            "partial_return": max(-1.0, min(1.0, local)),
            "own_cost": call["own_cost"] * cost_scale,
        }
    return {
        "intervals": intervals,
        "samples": values,
        "nonzero_events": sum(bool(e["reward"]) for e in event_rows if e["valid"]),
        "nonzero_returns": sum(
            abs(s["partial_return"]) > 1e-8 for s in values.values()
        ),
        "event_total": sum(e["reward"] for e in event_rows if e["valid"]),
        "unowned_event_count": sum(
            bool(r["reward"]) and not r["effect_owner_sample_ids"]
            for r in intervals
            if r["valid"]
        ),
        "estimator": "execution-anchored finite-horizon MC; gamma=1; no learned value head",
    }


def targets(ledger, outcomes, candidate, config):
    cfg = options(config)
    if (
        len(outcomes) != 4
        or candidate not in range(4)
        or any(not numeric(v) for v in outcomes)
    ):
        raise RewardIntegrityError("four finite candidate outcomes required")
    other_mean = sum(v for i, v in enumerate(outcomes) if i != candidate) / 3
    global_adv = outcomes[candidate] - other_mean
    if any(
        not numeric(s["partial_return"])
        or abs(s["partial_return"]) > 1
        or not numeric(s["own_cost"])
        or not 0 <= s["own_cost"] <= cfg["cost_cap"]
        for s in ledger["samples"].values()
    ):
        raise RewardIntegrityError("invalid sample reward components")
    return {
        sid: cfg["global_weight"] * global_adv
        + cfg["local_weight"] * s["partial_return"]
        - s["own_cost"]
        for sid, s in ledger["samples"].items()
    }
