"""Paired, frozen-weight real-time benchmark of optional public-observation tools."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

from . import ROOT
from .graph_workflow import dump

GAMES = [
    "general_pong_v1",
    "general_breakout_v1",
    "general_memory_v1",
    "general_target_v1",
    "general_maze_v1",
    "general_tower_v2",
    "asteroid_capitalist",
    "cavebots",
]
SEEDS = [1195001, 1195002]
SOURCE = [
    "training/tool_sft_eval.py",
    "training/tool_sft_train.py",
    "training/tool_sft_data.py",
    "training/tool_frozen_policy.py",
    "training/frozen_grounding_policy.py",
    "training/grounded_policy.py",
    "training/joint_kl.py",
    "training/tool_agent.py",
    "submission/public_tools.py",
    "training/runtime_rollout.py",
    "training/motor_agent.py",
    "training/fast_grounded_policy.py",
    "training/point_head.py",
    "submission/visual_motor.py",
    "submission/delegation.py",
    "submission/delegation_prompts.py",
    "submission/llm_interface.py",
    "training/behavior_feedback.py",
    "training/success_sft_eval.py",
    "training/env.py",
    "training/registry.py",
]


def pins():
    return {n: hashlib.sha256((ROOT / n).read_bytes()).hexdigest() for n in SOURCE}


def config(games, seeds):
    cfg = json.loads((ROOT / "config/general_training_v1.json").read_text())
    cfg.update(
        train_games=[],
        heldout_games=games,
        train_seeds=[],
        eval_seeds=seeds,
        save_rollout_tensors=False,
        max_decisions=512,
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
    return cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["control", "after"], required=True)
    ap.add_argument("--gpu", type=int, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--shard-index", type=int, choices=[0, 1])
    args = ap.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    import torch

    from . import runtime_rollout
    from .joint_policy import parameter_digest
    from .point_head import state_digest
    from .success_sft_eval import RegisteredGameShell
    from .tool_agent import ToolDelegatingAgent
    from .tool_frozen_policy import FastFrozenToolPolicy

    run = args.out
    protocol = json.loads((run / "protocol.json").read_text())
    if pins() != protocol["source_sha256"]:
        raise ValueError("tool experiment source differs from registered protocol")
    checkpoint = (
        ROOT
        / protocol[
            "parent_checkpoint" if args.arm == "control" else "candidate_checkpoint"
        ]
    )
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(0.48)
    p = FastFrozenToolPolicy(
        ROOT / ".tools/models/Qwen3.5-4B",
        temperature=0.6,
        rank=8,
        max_pixels=65536,
        point_pixels=262144,
    )
    p.restore(checkpoint)
    p.configure_grounding(ROOT / protocol["grounding_checkpoint"])
    p.point_enabled = True
    p.optimizer = None
    runtime_rollout.Game = RegisteredGameShell
    runtime_rollout.MotorDelegatingAgent = ToolDelegatingAgent
    games = (
        ["general_target_v1", "general_memory_v1"] if args.smoke else protocol["games"]
    )
    seeds = [1164999] if args.smoke else protocol["seeds"]
    cfg = config(games, seeds)
    folder = run / (args.arm + ("-smoke" if args.smoke else ""))
    folder.mkdir(parents=True, exist_ok=args.shard_index is not None)
    result_path = folder / (
        "results.json"
        if args.shard_index is None
        else "shard" + str(args.shard_index) + ".json"
    )
    state_path = folder / (
        "state.json"
        if args.shard_index is None
        else "state" + str(args.shard_index) + ".json"
    )
    proof, headproof = parameter_digest(p.model), state_digest(p.point_head)
    rows = []
    dump(
        state_path,
        {"status": "loading_complete", "pid": os.getpid(), "gpu": args.gpu},
    )
    case_index = -1
    for game in games:
        cfg["seconds"] = (
            15 if args.smoke else (120 if game == "general_maze_v1" else 60)
        )
        for seed in seeds:
            case_index += 1
            if args.shard_index is not None and case_index % 2 != args.shard_index:
                continue
            if pins() != protocol["source_sha256"]:
                raise ValueError("source changed during tool evaluation")
            p.verify_grounding()
            for key in ["pointer_request", "pointer_call", "pointer_value"]:
                p.__dict__.pop(key, None)
            dump(
                state_path,
                {
                    "status": "running",
                    "pid": os.getpid(),
                    "gpu": args.gpu,
                    "game": game,
                    "seed": seed,
                    "complete_cases": len(rows),
                    "time_unix": time.time(),
                },
            )
            row, _, _ = runtime_rollout.play_aligned_episode(
                p,
                folder,
                cfg,
                game_id=game,
                seed=seed,
                label=game + "-" + str(seed),
                learn=False,
            )
            if (
                row["status"] != "complete"
                or parameter_digest(p.model) != proof
                or state_digest(p.point_head) != headproof
            ):
                raise ValueError("failed case or changed policy/head")
            rows.append(row)
            p.samples.clear()
            p.calls = []
            dump(
                result_path,
                {"status": "running", "episodes": rows, "weights_unchanged": True},
            )
    dump(
        result_path,
        {
            "status": "complete",
            "episodes": rows,
            "weights_unchanged": True,
            "checkpoint": str(checkpoint),
            "language_sha256": proof,
            "head_sha256": headproof,
            "source_sha256": pins(),
            "optional_host_tools": True,
            "grounding_verified": p.verify_grounding(),
        },
    )
    dump(
        state_path,
        {
            "status": "complete",
            "pid": os.getpid(),
            "gpu": args.gpu,
            "complete_cases": len(rows),
            "time_unix": time.time(),
        },
    )
    print("TOOL_EVAL_COMPLETE", args.arm, len(rows), flush=True)


if __name__ == "__main__":
    main()
