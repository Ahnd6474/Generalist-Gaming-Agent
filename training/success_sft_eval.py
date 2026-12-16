"""Matched real-time before/after evaluation on original registered game assets."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from gga.game import Game as NativeGame
from gga.spec import load_games

from . import ROOT, aligned_rollout
from .general_games import GAMES
from .graph_workflow import dump
from .joint_policy import parameter_digest


class RegisteredGameShell(NativeGame):
    def __init__(self, game_id):
        # aligned_rollout immediately replaces spec, reader and browser before initialize.
        super().__init__(game_id if game_id in load_games() else "off_line")


def parallel_after(args):
    """Use both now-free GPUs for independent matched episodes, never two workers on one episode."""
    import subprocess

    before = json.loads((args.out / "before/results.json").read_text())
    if before["status"] != "complete" or len(before["episodes"]) != 32:
        raise ValueError(
            "parallel after evaluation requires completed before evaluation"
        )
    root = args.out / "after"
    root.mkdir(parents=True, exist_ok=False)
    processes = []
    handles = []
    try:
        for shard in range(2):
            log = (args.out / ("after-gpu" + str(shard) + ".log")).open("w")
            handles.append(log)
            cmd = [
                sys.executable,
                "-m",
                "training.success_sft_eval",
                "--label",
                "after",
                "--checkpoint",
                str(args.checkpoint),
                "--gpu",
                str(shard),
                "--out",
                str(args.out),
                "--shard-index",
                str(shard),
                "--shards",
                "2",
            ]
            processes.append(
                subprocess.Popen(
                    cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
                )
            )
        dump(
            root / "workers.json",
            {
                "pids": [p.pid for p in processes],
                "physical_gpus": [0, 1],
                "assignment": "episode index modulo 2",
                "checkpoint": str(args.checkpoint),
                "same_native_protocol": True,
            },
        )
        while any(p.poll() is None for p in processes):
            if any(p.poll() not in (None, 0) for p in processes):
                raise RuntimeError("after-evaluation worker failed")
            completed = []
            for shard in range(2):
                path = root / ("results-shard" + str(shard) + ".json")
                if path.exists():
                    completed += json.loads(path.read_text())["episodes"]
            dump(
                root / "results.json",
                {
                    "status": "running",
                    "mode": "real-time original-assets model-only",
                    "checkpoint": str(args.checkpoint),
                    "episodes": completed,
                    "parallel_gpus": [0, 1],
                },
            )
            time.sleep(5)
        if any(p.returncode != 0 for p in processes):
            raise RuntimeError("after-evaluation worker nonzero exit")
        completed = []
        for shard in range(2):
            result = json.loads(
                (root / ("results-shard" + str(shard) + ".json")).read_text()
            )
            if result["status"] != "complete" or not result["weights_unchanged"]:
                raise ValueError("incomplete evaluation shard")
            completed += result["episodes"]
        keys = [(r["game"], r["seed"]) for r in completed]
        if len(keys) != 32 or len(set(keys)) != 32:
            raise ValueError("duplicate/missing parallel episodes")
        dump(
            root / "results.json",
            {
                "status": "complete",
                "mode": "real-time original-assets model-only",
                "checkpoint": str(args.checkpoint),
                "episodes": sorted(completed, key=lambda r: (r["game"], r["seed"])),
                "weights_unchanged": True,
                "parallel_gpus": [0, 1],
            },
        )
    except BaseException:
        for p in processes:
            if p.poll() is None:
                p.terminate()
        raise
    finally:
        for log in handles:
            log.close()
    print("REALTIME_EVALUATION_COMPLETE", "after", 32, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--label", choices=["before", "after"], required=True)
    ap.add_argument("--gpu", type=int, required=True)
    ap.add_argument("--out", type=Path, default=ROOT / "runs/general-success-sft-v1")
    ap.add_argument(
        "--single", action="store_true", help="evaluate after on only --gpu"
    )
    ap.add_argument("--no-head", action="store_true")
    ap.add_argument(
        "--games", help="comma-separated subset; requires --single or a shard"
    )
    ap.add_argument("--shard-index", type=int)
    ap.add_argument("--shards", type=int, default=1)
    args = ap.parse_args()
    if (args.games or args.no_head) and not (
        args.single or args.shard_index is not None
    ):
        raise ValueError("subset/ablation requires explicit single/shard mode")
    if args.label == "after" and args.shard_index is None and not args.single:
        parallel_after(args)
        return
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    os.environ.setdefault("PLAYWRIGHT_BROWSERS_PATH", str(ROOT / ".tools/playwright"))
    import torch

    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(0.5)
    from .frozen_grounding_policy import FrozenGroundingPolicy
    from .grounded_policy import GroundedQwenPolicy

    cls = FrozenGroundingPolicy if args.label == "before" else GroundedQwenPolicy
    p = cls(
        ROOT / ".tools/models/Qwen3.5-4B",
        temperature=0.6,
        max_pixels=65536,
        point_pixels=262144,
        rank=8,
    )
    p.restore(args.checkpoint)
    if args.label == "before":
        binding = json.loads((args.checkpoint / "frozen_grounding.json").read_text())
        p.configure_grounding(binding["checkpoint"])
    else:
        p.load_head(args.checkpoint)
        p.point_enabled = not args.no_head
    aligned_rollout.Game = RegisteredGameShell
    cfg = json.loads((ROOT / "config/general_training_v1.json").read_text())
    games = list(GAMES) + [
        "external_2048_v2",
        "off_line",
        "asteroid_capitalist",
        "blarglike",
        "cavebots",
    ]
    if args.games:
        selected = args.games.split(",")
        if len(set(selected)) != len(selected) or not set(selected).issubset(games):
            raise ValueError("unknown/duplicate evaluation subset")
        games = selected
    cfg.update(
        train_games=[],
        heldout_games=games,
        train_seeds=[],
        eval_seeds=[994001, 994002, 995001, 995002],
        save_rollout_tensors=False,
        call_cost=0.00001,
        token_cost=0.0000001,
        time_cost=0.000001,
        invalid_cost=0.001,
        reward_balance={
            "progress_scale": 1,
            "progress_cap": 0.2,
            "stagnation_penalty": 0,
            "stagnation_image_threshold": 0.006,
        },
    )
    cfg["runtime"].update(max_calls=4, max_depth=3, max_tokens=128, max_time_s=30)
    root = args.out / args.label
    root.mkdir(parents=True, exist_ok=args.shard_index is not None)
    proof = parameter_digest(p.model)
    rows = []
    episode_index = -1
    result_path = root / (
        "results.json"
        if args.shard_index is None
        else "results-shard" + str(args.shard_index) + ".json"
    )
    for game in games:
        cfg["seconds"] = 120 if game in ["general_maze_v1", "blarglike"] else 60
        seeds = (
            [994001, 994002]
            if game in list(GAMES) + ["external_2048_v2"]
            else [995001, 995002]
        )
        for seed in seeds:
            episode_index += 1
            if (
                args.shard_index is not None
                and episode_index % args.shards != args.shard_index
            ):
                continue
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            row, _, _ = aligned_rollout.play_aligned_episode(
                p,
                root,
                cfg,
                game_id=game,
                seed=seed,
                label=game + "-" + str(seed),
                learn=False,
            )
            if row["status"] != "complete":
                raise RuntimeError(str(row))
            rows.append(row)
            p.samples.clear()
            p.calls = []
            if parameter_digest(p.model) != proof:
                raise ValueError("evaluation changed weights")
            dump(
                result_path,
                {
                    "status": "running",
                    "mode": "real-time original-assets model-only",
                    "checkpoint": str(args.checkpoint),
                    "episodes": rows,
                },
            )
    dump(
        result_path,
        {
            "status": "complete",
            "mode": "real-time original-assets model-only",
            "checkpoint": str(args.checkpoint),
            "episodes": rows,
            "weights_unchanged": True,
            "coordinate_head_enabled": bool(p.point_enabled),
        },
    )
    print("REALTIME_EVALUATION_COMPLETE", args.label, len(rows), flush=True)


if __name__ == "__main__":
    main()
