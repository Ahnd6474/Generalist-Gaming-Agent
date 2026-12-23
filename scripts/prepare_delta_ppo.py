"""Generate an isolated hybrid PPO pilot; never stop or mutate a live run."""

from __future__ import annotations

import argparse
import json

from training import ROOT
from training.action_delta import DEFAULTS


def configuration(parent="runs/tool-grpo-v2/final", parent_version=1179):
    cfg = json.loads((ROOT / "config/tool_grpo_fast_v1.json").read_text())
    games = [
        "asteroid_capitalist",
        "general_maze_v1",
        "general_breakout_v1",
        "general_pong_v1",
        "general_tower_v2",
    ]
    cfg.update(
        schema="hybrid-action-delta-PPO-v1",
        parent=parent,
        parent_policy_version=parent_version,
        delta_ppo=dict(DEFAULTS),
        groups=[{"game": g, "seed": 1601000 + i} for i, g in enumerate(games)],
        train_games=games,
        train_seeds=list(range(1601000, 1601000 + len(games))),
        eval_games=games,
        heldout_games=games,
        eval_seeds=[1605001, 1605002],
        eval_seconds={
            g: 120 if g in {"general_maze_v1", "general_pong_v1"} else 60 for g in games
        },
        train_seconds_by_game={"general_maze_v1": 120, "general_pong_v1": 120},
        sampling_seed=1603000,
        gamma_per_second=1.0,
        reward_metrics={"general_tower_v2": "kill_points"},
        reward_references={"general_tower_v2": 2000},
        budget_seconds=8 * 3600,
    )
    return cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parent", default="runs/tool-grpo-v2/final")
    ap.add_argument("--parent-policy-version", type=int, default=1179)
    ap.add_argument("--out", default="config/tool_delta_ppo_v1.json")
    args = ap.parse_args()
    path = (ROOT / args.out).resolve()
    if not path.is_relative_to(ROOT) or path.exists():
        raise ValueError("new config inside this repository required")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(configuration(args.parent, args.parent_policy_version), indent=2)
        + "\n"
    )
    print(
        json.dumps({"status": "config_written", "path": str(path), "launched": False})
    )


if __name__ == "__main__":
    main()
