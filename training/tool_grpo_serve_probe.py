"""Post-hoc new-seed Breakout serve diagnostic; frozen before/after policies."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

from . import ROOT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, required=True)
    ap.add_argument("--arm", choices=["before", "after"], required=True)
    ap.add_argument("--run", type=Path, default=ROOT / "runs/tool-grpo-v2")
    args = ap.parse_args()
    run = args.run.resolve()
    if json.loads((run / "owner-state.json").read_text())["status"] != "complete":
        raise ValueError("finish primary evaluation before diagnostic GPU work")
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    import torch

    from . import tool_ppo_rollout
    from .graph_workflow import dump
    from .joint_kl import FrozenReference
    from .joint_policy import parameter_digest
    from .success_sft_eval import RegisteredGameShell
    from .tool_ppo_policy import PPOToolPolicy

    cfg = json.loads((run / "config.json").read_text())
    protocol = json.loads((run / "protocol.json").read_text())
    checkpoint = (
        ROOT
        / protocol[
            "parent_checkpoint" if args.arm == "before" else "candidate_checkpoint"
        ]
    )
    core = {
        n: hashlib.sha256((ROOT / n).read_bytes()).hexdigest()
        for n in protocol["source_sha256"]
    }
    if core != protocol["source_sha256"]:
        raise ValueError("changed primary runtime")
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(0.48)
    p = PPOToolPolicy(
        ROOT / ".tools/models/Qwen3.5-4B",
        temperature=0.6,
        rank=8,
        max_pixels=65536,
        point_pixels=262144,
    )
    p.restore(checkpoint)
    p.configure_grounding(ROOT / protocol["grounding_checkpoint"])
    p.reference = FrozenReference(
        p, ROOT / cfg["kl"]["reference_checkpoint"], cfg["kl"]
    )
    proof = parameter_digest(p.model)
    tool_ppo_rollout.Game = RegisteredGameShell
    folder = run / ("serve-probe-" + args.arm)
    folder.mkdir(exist_ok=False)
    values = []
    seeds = [1376001, 1376002, 1376003, 1376004]
    ecfg = {
        **cfg,
        "train_games": [],
        "train_seeds": [],
        "heldout_games": ["general_breakout_v1"],
        "eval_seeds": seeds,
        "seconds": 30,
    }
    for seed in seeds:
        dump(
            folder / "state.json",
            {
                "status": "running",
                "pid": os.getpid(),
                "gpu": args.gpu,
                "seed": seed,
                "complete": len(values),
            },
        )
        ecfg["sampling_seed"] = seed + 100000
        label = "general_breakout_v1-" + str(seed)
        row, _, _ = tool_ppo_rollout.play_aligned_episode(
            p,
            folder,
            ecfg,
            game_id="general_breakout_v1",
            seed=seed,
            label=label,
            learn=False,
        )
        if row["status"] != "complete":
            raise ValueError("diagnostic game failed")
        transitions = [
            json.loads(x)
            for x in (folder / label / "transitions.jsonl").read_text().splitlines()
        ]
        readings = [
            r.get(k, {})
            for r in transitions
            for k in ["reading_before", "reading_after"]
        ]
        live = any(r.get("details", {}).get("phase") == "play" for r in readings)
        positive = any(
            isinstance(r.get("value"), (int, float)) and r["value"] > 0
            for r in readings
        )
        positive = positive or row["score"] > 0
        values.append(
            {
                **row,
                "serve_observed": live or positive,
                "live_phase_observed": live,
                "positive_score_observed": positive,
            }
        )
        p.samples.clear()
        p.calls = []
        if parameter_digest(p.model) != proof:
            raise ValueError("diagnostic altered weights")
        p.verify_grounding()
        p.reference.verify()
    result = {
        "status": "complete",
        "arm": args.arm,
        "pid": os.getpid(),
        "checkpoint": str(checkpoint),
        "policy_version": p.version,
        "weights_unchanged": True,
        "language_sha256": proof,
        "served": sum(r["serve_observed"] for r in values),
        "cases": 4,
        "seconds": 30,
        "episodes": values,
        "primary_source_sha256": core,
        "probe_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "scope": "new-seed post-hoc serve diagnostic after observing primary Breakout regression; not part of primary macro",
    }
    dump(folder / "results.json", result)
    dump(
        folder / "state.json",
        {
            "status": "complete",
            "pid": os.getpid(),
            "gpu": args.gpu,
            "complete": len(values),
        },
    )


if __name__ == "__main__":
    main()
