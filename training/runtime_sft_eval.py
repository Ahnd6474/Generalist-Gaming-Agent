"""Fixed-runtime control and SFT comparison on the original real-time games."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

from . import ROOT
from .graph_workflow import dump


def parallel(args):
    import subprocess

    control = json.loads((args.out / "control/results.json").read_text())
    if control["status"] != "complete" or len(control["episodes"]) != 32:
        raise ValueError("fixed-runtime control is incomplete")
    folder = args.out / "after"
    folder.mkdir(parents=True, exist_ok=False)
    processes, logs = [], []
    try:
        for gpu in [0, 1]:
            log = (args.out / ("after-gpu" + str(gpu) + ".log")).open("w")
            logs.append(log)
            cmd = [
                sys.executable,
                "-m",
                "training.runtime_sft_eval",
                "--checkpoint",
                str(args.checkpoint),
                "--label",
                "after",
                "--gpu",
                str(gpu),
                "--out",
                str(args.out),
                "--shard-index",
                str(gpu),
            ]
            processes.append(
                subprocess.Popen(
                    cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
                )
            )
        dump(
            folder / "workers.json",
            {"pids": [p.pid for p in processes], "physical_gpus": [0, 1]},
        )
        while any(p.poll() is None for p in processes):
            if any(p.poll() not in (None, 0) for p in processes):
                raise RuntimeError("optimized evaluation worker failed")
            rows = []
            for gpu in [0, 1]:
                path = folder / ("shard" + str(gpu) + ".json")
                if path.exists():
                    rows += json.loads(path.read_text())["episodes"]
            dump(folder / "results.json", {"status": "running", "episodes": rows})
            time.sleep(5)
        if any(p.returncode != 0 for p in processes):
            raise RuntimeError("optimized evaluation nonzero exit")
        rows = []
        for gpu in [0, 1]:
            value = json.loads((folder / ("shard" + str(gpu) + ".json")).read_text())
            if value["status"] != "complete" or not value["weights_unchanged"]:
                raise ValueError("incomplete optimized shard")
            rows += value["episodes"]
        if len(rows) != 32 or len({(r["game"], r["seed"]) for r in rows}) != 32:
            raise ValueError("optimized case coverage mismatch")
        dump(
            folder / "results.json",
            {
                "status": "complete",
                "episodes": sorted(rows, key=lambda r: (r["game"], r["seed"])),
                "weights_unchanged": True,
                "checkpoint": str(args.checkpoint),
                "mode": "real-time original-assets; bounded public-pixel skills; normal-observation deferred pointer",
            },
        )
    except BaseException:
        for p in processes:
            if p.poll() is None:
                p.terminate()
        raise
    finally:
        for log in logs:
            log.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--label", choices=["control", "after", "smoke"], required=True)
    ap.add_argument("--gpu", type=int, required=True)
    ap.add_argument("--out", type=Path, default=ROOT / "runs/runtime-sft-v2")
    ap.add_argument("--shard-index", type=int)
    ap.add_argument("--games")
    ap.add_argument("--seconds", type=int)
    args = ap.parse_args()
    if args.label == "after" and args.shard_index is None:
        parallel(args)
        return
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    os.environ.setdefault("PLAYWRIGHT_BROWSERS_PATH", str(ROOT / ".tools/playwright"))
    import torch

    from . import runtime_rollout
    from .fast_grounded_policy import FastGroundedPolicy
    from .general_games import GAMES
    from .joint_policy import parameter_digest
    from .point_head import state_digest
    from .success_sft_eval import RegisteredGameShell

    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(0.48)
    p = FastGroundedPolicy(
        ROOT / ".tools/models/Qwen3.5-4B",
        temperature=0.6,
        rank=8,
        max_pixels=65536,
        point_pixels=262144,
    )
    p.restore(args.checkpoint)
    p.load_head(args.checkpoint)
    p.point_enabled = True
    # No optimizer or GPU behavior-distribution tensors are needed for evaluation.
    p.optimizer = None
    runtime_rollout.Game = RegisteredGameShell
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
        if not set(selected).issubset(games):
            raise ValueError("unknown game in diagnostic subset")
        games = selected
    seeds = [994001, 994002, 995001, 995002] if args.label != "smoke" else [1122001]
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
    folder = args.out / args.label
    folder.mkdir(parents=True, exist_ok=args.shard_index is not None)
    result_path = folder / (
        "results.json"
        if args.shard_index is None
        else "shard" + str(args.shard_index) + ".json"
    )
    source_names = [
        "training/runtime_sft_eval.py",
        "training/runtime_rollout.py",
        "training/fast_grounded_policy.py",
        "training/motor_agent.py",
        "submission/visual_motor.py",
        "training/point_head.py",
    ]
    source_pins = {
        n: hashlib.sha256((ROOT / n).read_bytes()).hexdigest() for n in source_names
    }
    dump(
        folder
        / (
            "runtime-protocol.json"
            if args.shard_index is None
            else "runtime-protocol-shard" + str(args.shard_index) + ".json"
        ),
        {
            "source_sha256": source_pins,
            "max_decisions": 512,
            "main_refresh_lease_ms": 3000,
            "observation_contract": "main pointer -> skip -> next ordinary observation -> physical pointer",
            "no_native_state_or_DOM": True,
            "behavior_scores_materialized": False,
        },
    )
    control_protocol = args.out / "control/runtime-protocol.json"
    if (
        args.label == "after"
        and control_protocol.exists()
        and json.loads(control_protocol.read_text())["source_sha256"] != source_pins
    ):
        raise ValueError("fixed runtime differs between control and after")
    proof, head_proof = parameter_digest(p.model), state_digest(p.point_head)
    rows = []
    case_index = -1
    for game in games:
        cfg["seconds"] = args.seconds or (
            120 if game in ["general_maze_v1", "blarglike"] else 60
        )
        chosen = (
            [1122001]
            if args.label == "smoke"
            else (
                [994001, 994002]
                if game in list(GAMES) + ["external_2048_v2"]
                else [995001, 995002]
            )
        )
        for seed in chosen:
            case_index += 1
            if args.shard_index is not None and case_index % 2 != args.shard_index:
                continue
            if any(
                hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != pin
                for name, pin in source_pins.items()
            ):
                raise ValueError("runtime source changed during evaluation")
            for key in ["pointer_request", "pointer_call", "pointer_value"]:
                p.__dict__.pop(key, None)
            row, _, _ = runtime_rollout.play_aligned_episode(
                p,
                folder,
                cfg,
                game_id=game,
                seed=seed,
                label=game + "-" + str(seed),
                learn=False,
            )
            if row["status"] != "complete":
                raise RuntimeError(str(row))
            if (
                parameter_digest(p.model) != proof
                or state_digest(p.point_head) != head_proof
            ):
                raise ValueError("evaluation changed model/head weights")
            rows.append(row)
            p.samples.clear()
            p.calls = []
            dump(
                result_path,
                {
                    "status": "running",
                    "episodes": rows,
                    "checkpoint": str(args.checkpoint),
                },
            )
    dump(
        result_path,
        {
            "status": "complete",
            "episodes": rows,
            "checkpoint": str(args.checkpoint),
            "weights_unchanged": True,
            "coordinate_head_guard": {
                "max_click_shift_px": 8,
                "max_move_shift_px": 16,
                "confidence_min": 0.55,
            },
            "mode": "real-time original-assets; bounded public-pixel skills; normal-observation deferred pointer",
        },
    )
    print("RUNTIME_EVAL_COMPLETE", args.label, len(rows), flush=True)


if __name__ == "__main__":
    main()
