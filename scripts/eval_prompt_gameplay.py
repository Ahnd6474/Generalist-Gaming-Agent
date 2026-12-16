"""Frozen-policy, paired real-time gameplay comparison of old/new prompts."""

from __future__ import annotations

import argparse
import datetime
import hashlib
import importlib.util
import json
import os
import statistics
import sys
from collections import Counter
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "generalist-gaming-agent")]
from submission.delegation import DelegatingAgent as NewAgent
from submission.delegation import DelegationConfig
from submission.delegation_prompts import PROMPT_VERSION
from submission.llm_interface import LLMConfig
from training.env import BrowserEnv
from training.graph_workflow import dump
from training.joint_online import fingerprint, play_episode
from training.joint_policy import JointQwenPolicy, parameter_digest


def digest(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def legacy_agent(path):
    expected = json.loads(
        (ROOT / "runs/joint-official-main-v1/manifest.json").read_text()
    )["source_sha256"]["submission/delegation.py"]
    if digest(path) != expected:
        raise ValueError("legacy agent does not match original full-run source")
    spec = importlib.util.spec_from_file_location(
        "submission._prompt_score_legacy", path
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.DelegatingAgent


def schedule(games, seeds):
    for gi, game in enumerate(games):
        for si, seed in enumerate(seeds):
            variants = (
                ["original", "modified"]
                if (gi + si) % 2 == 0
                else ["modified", "original"]
            )
            for variant in variants:
                yield game, seed, variant


def summarize_episode(folder, row, variant, physical_gpu):
    counts = Counter()
    errors = Counter()
    ops = Counter()
    latencies = []
    for line in (folder / "transitions.jsonl").read_text().splitlines():
        t = json.loads(line)
        counts["decisions"] += 1
        counts["invalid_or_rejected"] += int(t["invalid"])
        counts["protocol_fallbacks"] += int(t["trace"]["status"] != "complete")
        counts["rejected_actions"] += int(not t["execution"].get("ok"))
        if t["trace"].get("error"):
            errors[t["trace"]["error"]] += 1
        for e in t["trace"]["events"]:
            ops[f"{e['agent']}:{e.get('operation')}"] += 1
        latencies.append(t["inference_s"])
    row.update(
        variant=variant,
        physical_gpu=physical_gpu,
        split="official-public-prompt-comparison",
        previously_rl_training_game=row["game"] != "cavebots",
        started=sum(
            (row.get("render_stats") or {}).get("state_s", {}).get(k, 0)
            for k in ["playing", "terminal"]
        )
        > 0,
        comparison_metrics={
            **dict(counts),
            "errors": dict(errors),
            "operations": dict(ops),
            "main_return_errors": errors.get("main cannot return", 0),
            "mean_inference_s": statistics.mean(latencies) if latencies else None,
            "p95_inference_s": sorted(latencies)[
                min(len(latencies) - 1, int(0.95 * len(latencies)))
            ]
            if latencies
            else None,
        },
    )
    dump(folder / "episode.json", row)
    return row


def warmup(policy, agent_type, game_id, seed, runtime):
    cfg = DelegationConfig(**runtime)
    # Fixed-step renderer: no measured episode clock or score is consumed.
    from dataclasses import replace

    cfg = replace(cfg, max_calls=1, max_time_s=120)
    agent = agent_type(
        policy, LLMConfig(model="Qwen/Qwen3.5-4B", max_images=1, timeout_s=30), cfg
    )
    with BrowserEnv(game_id, seed=seed, max_seconds=1, step_frames=1) as env:
        obs = env.reset().observation
        agent.step(obs, env.tools())
    policy.samples.clear()
    policy.calls = []


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--games", required=True)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--seconds", type=int, default=120)
    parser.add_argument("--seeds", default="5101,5102")
    parser.add_argument(
        "--legacy",
        type=Path,
        default=ROOT / ".tools/prompt-return-v2/delegation_before.py",
    )
    parser.add_argument("--plan", action="store_true")
    args = parser.parse_args()
    games = args.games.split(",")
    seeds = list(map(int, args.seeds.split(",")))
    old = legacy_agent(args.legacy)
    jobs = list(schedule(games, seeds))
    if args.plan:
        print(json.dumps(jobs))
        return
    if str(args.gpu) != os.environ.get("CUDA_VISIBLE_DEVICES"):
        raise ValueError("GPU visibility must be set before importing torch")
    args.out.mkdir(parents=True, exist_ok=False)
    state = {
        "status": "initializing",
        "pid": os.getpid(),
        "physical_gpu": args.gpu,
        "episodes_target": len(jobs),
        "episodes_completed": 0,
        "started_at_utc": datetime.datetime.now(datetime.UTC).isoformat(),
    }
    dump(args.out / "status.json", state)
    import torch

    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(0.94, 21 * 1024**3 / total))
    base = ROOT / ".tools/models/Qwen3.5-4B"
    checkpoint = ROOT / "runs/joint-official-main-v1/final"
    cfg = json.loads((ROOT / "config/joint_official_main_v1.json").read_text())
    cfg.update(
        heldout_games=games,
        eval_seeds=seeds,
        train_games=[],
        train_seeds=[],
        seconds=args.seconds,
        diagnostic_delegate_first=False,
    )
    policy = JointQwenPolicy(base, temperature=0.6, max_pixels=65536, rank=8)
    policy.restore(checkpoint)
    frozen = parameter_digest(policy.model)
    tracked = [
        "submission/delegation.py",
        "submission/delegation_prompts.py",
        "training/joint_online.py",
        "training/joint_policy.py",
        "scripts/eval_prompt_gameplay.py",
    ]
    source_hashes = {f: digest(ROOT / f) for f in tracked}
    dump(
        args.out / "manifest.json",
        {
            "mode": "frozen-real-time-prompt-ab",
            "games": games,
            "seeds": seeds,
            "seconds_per_episode": args.seconds,
            "schedule": jobs,
            "physical_gpu": args.gpu,
            "gpu_name": torch.cuda.get_device_name(0),
            "checkpoint": str(checkpoint),
            "policy_version": policy.version,
            "trainable_sha256": frozen,
            "adapter_file_sha256": digest(
                checkpoint / "adapter/adapter_model.safetensors"
            ),
            "original_prompt_source_sha256": digest(args.legacy),
            "modified_prompt_version": PROMPT_VERSION,
            "source_sha256": source_hashes,
            "harness_sha256": fingerprint(),
            "runtime": cfg["runtime"],
            "temperature": 0.6,
            "max_pixels": 65536,
            "max_tokens": 96,
            "diagnostic_delegate_first": False,
            "limitations": "Public development games, two seeds, real-time rendering and sampling. Not hidden Kaggle test.",
        },
    )
    # Both variants are warmed outside score clocks on each game's renderer.
    types = {"original": old, "modified": NewAgent}
    rows = []
    try:
        for game in games:
            for agent_type in types.values():
                warmup(policy, agent_type, game, seeds[0], cfg["runtime"])
        for index, (game, seed, variant) in enumerate(jobs):
            if any(digest(ROOT / f) != sha for f, sha in source_hashes.items()):
                raise ValueError("evaluation source changed mid-run")
            state.update(
                status="running",
                active={"game": game, "seed": seed, "variant": variant},
                episodes_completed=len(rows),
            )
            dump(args.out / "status.json", state)
            label = f"{variant}-{game}-{seed}"
            # Only this isolated evaluation process sees the temporary class.
            # The shared rollout loop, driver, reward reader and guards are identical.
            with patch("submission.delegation.DelegatingAgent", types[variant]):
                row, _, _ = play_episode(
                    policy,
                    args.out,
                    cfg,
                    game_id=game,
                    seed=seed,
                    label=label,
                    learn=False,
                    diagnostic=False,
                )
            row = summarize_episode(args.out / label, row, variant, args.gpu)
            if row["status"] != "complete":
                raise RuntimeError(
                    "browser/driver failure; do not compare a failed episode"
                )
            rows.append(row)
            policy.samples.clear()
            policy.calls = []
            if policy.version != 26 or parameter_digest(policy.model) != frozen:
                raise ValueError("evaluation modified policy weights")
            dump(args.out / "progress.json", {"episodes": rows})
            print("SCORE_EPISODE", json.dumps(row), flush=True)
        dump(
            args.out / "result.json",
            {
                "episodes": rows,
                "weights_unchanged": True,
                "policy_version": 26,
                "trainable_sha256": frozen,
            },
        )
        state.update(
            status="complete",
            active=None,
            episodes_completed=len(rows),
            finished_at_utc=datetime.datetime.now(datetime.UTC).isoformat(),
        )
        dump(args.out / "status.json", state)
        print("SCORE_WORKER_COMPLETE", len(rows), flush=True)
    except BaseException as exc:
        state.update(status="failed", error=repr(exc), episodes_completed=len(rows))
        dump(args.out / "status.json", state)
        raise


if __name__ == "__main__":
    main()
