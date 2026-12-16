"""Three-arm unpaused game comparison with a shared candidate case queue."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import time
from pathlib import Path

from . import ROOT
from .tool_sft_eval import SOURCE as OLD_SOURCE
from .tool_sft_eval import config

SOURCE = sorted(
    set(
        OLD_SOURCE
        + [
            "submission/grounded_tools.py",
            "training/grounded_tool_agent.py",
            "training/tool_namespace.py",
            "training/augment_object_ids.py",
            "training/object_tracking_data.py",
            "training/object_tracking_train.py",
            "training/object_tracking_eval.py",
            "training/object_tracking_owner.py",
            "training/collect_tracking_demos.py",
        ]
    )
)
ARMS = ["parent_old", "parent_corrected", "sft_corrected"]
SEEDS = [1265001, 1265002]


def pins():
    return {n: hashlib.sha256((ROOT / n).read_bytes()).hexdigest() for n in SOURCE}


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + "." + str(os.getpid()) + ".tmp")
    tmp.write_text(json.dumps(value, indent=2))
    tmp.replace(path)


def claim(run):
    with (run / "candidate.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        path = run / "candidate-queue.json"
        queue = json.loads(path.read_text())
        item = next((r for r in queue if r["status"] == "pending"), None)
        if item is None:
            return None
        item.update(status="claimed", pid=os.getpid(), claimed_unix=time.time())
        save(path, queue)
        return dict(item)


def finish(run, task, result):
    with (run / "candidate.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        path = run / "candidate-queue.json"
        queue = json.loads(path.read_text())
        item = next(
            r for r in queue if r["game"] == task["game"] and r["seed"] == task["seed"]
        )
        assert item["pid"] == os.getpid() and item["status"] == "claimed"
        item.update(status="complete", result=result, completed_unix=time.time())
        save(path, queue)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["parent", "candidate"], required=True)
    ap.add_argument("--gpu", type=int, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    import torch

    from . import runtime_rollout
    from .grounded_tool_agent import GroundedToolAgent
    from .joint_policy import parameter_digest
    from .point_head import state_digest
    from .success_sft_eval import RegisteredGameShell
    from .tool_frozen_policy import FastFrozenToolPolicy
    from .tool_namespace import NamespaceToolAgent

    run = args.out
    protocol = json.loads((run / "protocol.json").read_text())
    if pins() != protocol["source_sha256"]:
        raise ValueError("registered source changed")
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(0.48)
    checkpoint = (
        ROOT
        / protocol[
            "parent_checkpoint" if args.phase == "parent" else "candidate_checkpoint"
        ]
    )
    p = FastFrozenToolPolicy(
        ROOT / ".tools/models/Qwen3.5-4B",
        temperature=0.6,
        rank=8,
        max_pixels=65536,
        point_pixels=262144,
    )
    p.restore(checkpoint)
    p.configure_grounding(ROOT / protocol["grounding_checkpoint"])
    p.point_enabled, p.optimizer = True, None
    proof, headproof = parameter_digest(p.model), state_digest(p.point_head)
    runtime_rollout.Game = RegisteredGameShell
    cfg = config(protocol["games"], protocol["seeds"])
    state_path = run / ("eval-" + args.phase + "-gpu" + str(args.gpu) + ".json")
    count = 0

    def play(arm, game, seed):
        nonlocal count
        if pins() != protocol["source_sha256"]:
            raise ValueError("source changed during evaluation")
        p.verify_grounding()
        for key in ["pointer_request", "pointer_call", "pointer_value"]:
            p.__dict__.pop(key, None)
        runtime_rollout.MotorDelegatingAgent = (
            NamespaceToolAgent if arm == "parent_old" else GroundedToolAgent
        )
        cfg["seconds"] = protocol["seconds"][game]
        save(
            state_path,
            {
                "status": "running",
                "pid": os.getpid(),
                "gpu": args.gpu,
                "arm": arm,
                "game": game,
                "seed": seed,
                "complete_cases": count,
                "heartbeat_unix": time.time(),
            },
        )
        folder = run / arm
        folder.mkdir(parents=True, exist_ok=True)
        label = game + "-" + str(seed)
        row, _, _ = runtime_rollout.play_aligned_episode(
            p,
            folder,
            cfg,
            game_id=game,
            seed=seed,
            label=label,
            learn=False,
        )
        if (
            row["status"] != "complete"
            or parameter_digest(p.model) != proof
            or state_digest(p.point_head) != headproof
        ):
            raise ValueError("failed game or changed weights")
        result = {
            "status": "complete",
            "episode": row,
            "arm": arm,
            "checkpoint": str(checkpoint),
            "language_sha256": proof,
            "head_sha256": headproof,
            "weights_unchanged": True,
            "grounding_verified": p.verify_grounding(),
            "source_sha256": pins(),
        }
        relative = str(Path(arm) / (label + ".result.json"))
        save(run / relative, result)
        p.samples.clear()
        p.calls = []
        count += 1
        return relative

    try:
        if args.phase == "parent":
            for game in protocol["games"]:
                for seed in protocol["seeds"]:
                    # Order alternates by seed, reducing systematic order effects.
                    arms = ARMS[:2] if seed % 2 else list(reversed(ARMS[:2]))
                    for arm in arms:
                        play(arm, game, seed)
        else:
            while (task := claim(run)) is not None:
                result = play("sft_corrected", task["game"], task["seed"])
                finish(run, task, result)
        save(
            state_path,
            {
                "status": "complete",
                "pid": os.getpid(),
                "gpu": args.gpu,
                "complete_cases": count,
                "heartbeat_unix": time.time(),
            },
        )
    except BaseException as exc:
        save(
            state_path,
            {
                "status": "failed",
                "pid": os.getpid(),
                "gpu": args.gpu,
                "complete_cases": count,
                "error": repr(exc),
                "heartbeat_unix": time.time(),
            },
        )
        raise


if __name__ == "__main__":
    main()
