"""Real-time official public games -> main/sub-agent joint policy gradients."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import time
from dataclasses import asdict, replace
from pathlib import Path

from . import HARNESS
from .graph_workflow import append, dump, public_obs, sft_request
from .joint_policy import REVISION, JointQwenPolicy, discounted_returns, update_policy
from .registry import get_game
from .startup_reward import StartupReward, validate_startup

PUBLIC_GAMES = {"off_line", "asteroid_capitalist", "blarglike", "cavebots"}


def validate_config(cfg):
    train, heldout = cfg["train_games"], cfg["heldout_games"]
    if not train or not heldout or set(train) & set(heldout):
        raise ValueError("nonempty disjoint train/heldout games required")
    if len(set(train)) != len(train) or len(set(heldout)) != len(heldout):
        raise ValueError("duplicate game IDs")
    if not set(train + heldout) <= PUBLIC_GAMES:
        raise ValueError("official public games only")
    if set(cfg["train_seeds"]) & set(cfg["eval_seeds"]):
        raise ValueError("disjoint train/evaluation seeds required")
    if not cfg["train_seeds"] or not cfg["eval_seeds"]:
        raise ValueError("nonempty seed sets required")
    for key in [
        "seconds",
        "gamma_per_second",
        "lr",
        "call_cost",
        "token_cost",
        "time_cost",
        "invalid_cost",
    ]:
        if not math.isfinite(cfg[key]) or cfg[key] < 0:
            raise ValueError("invalid " + key)
    if (
        not 0 < cfg["seconds"] <= 600
        or not 0 < cfg["gamma_per_second"] <= 1
        or not 0 < cfg["lr"] <= 0.001
    ):
        raise ValueError("invalid time/discount/learning rate")
    if cfg.get("startup_reward"):
        validate_startup(cfg["startup_reward"])
    if type(cfg["episodes"]) is not int or cfg["episodes"] < 1:
        raise ValueError("positive episode count required")
    return cfg


class BestScoreReward:
    """Potential differences in episode-best normalized score; resets can't farm it."""

    def __init__(self, scoring):
        self.scoring = scoring
        self.best = None
        self.previous = None

    def update(self, reading):
        from gga.scoring import floor_of, normalize

        if (
            not reading.get("metric_valid")
            or not isinstance(reading.get("value"), (int, float))
            or not math.isfinite(reading["value"])
        ):
            self.previous = None
            return None
        s = self.scoring
        # Prefer the reader's animation-frame best: peaks can occur and reset
        # while inference runs, between two observation snapshots.
        raw = reading.get("best_value")
        if not isinstance(raw, (int, float)) or not math.isfinite(raw):
            raw = reading["value"]
        current = normalize(
            raw,
            s["reference"],
            s.get("direction", "maximize"),
            floor_of(s),
        )
        self.best = current if self.best is None else max(self.best, current)
        reward = None if self.previous is None else self.best - self.previous
        self.previous = self.best
        return reward


def finalize_interval(pending, obs, reading, tracker, cfg, *, final=False):
    measured = tracker.update(reading)
    elapsed = max(0.0, obs.elapsed_s - pending["elapsed_s"])
    cost = (
        cfg["call_cost"] * len(pending["sample_ids"])
        + cfg["token_cost"] * pending["tokens"]
        + cfg["time_cost"] * pending["inference_s"]
        + cfg["invalid_cost"] * int(pending["invalid"])
    )
    startup_value, startup_events = None, []
    if hasattr(tracker, "startup"):
        startup_value, startup_events = tracker.startup.transition(
            pending["reading_before"], reading, elapsed, obs.elapsed_s, final=final
        )
    valid = measured is not None or startup_value is not None
    combined = (measured if measured is not None else 0.0) + (startup_value or 0.0)
    pending.update(
        duration_s=elapsed,
        reading_after=reading,
        score_delta=measured,
        inference_cost=cost,
        startup_reward=startup_value,
        startup_events=startup_events,
        game_reward_valid=measured is not None,
        reward_source="game+startup"
        if measured is not None and startup_value is not None
        else "game"
        if measured is not None
        else "startup"
        if startup_value is not None
        else "missing",
        reward=combined - cost if valid else None,
    )
    return pending


def play_episode(policy, out, cfg, *, game_id, seed, label, learn, diagnostic=False):
    if cfg.get("aligned_rollout"):
        from .aligned_rollout import play_aligned_episode

        return play_aligned_episode(
            policy,
            out,
            cfg,
            game_id=game_id,
            seed=seed,
            label=label,
            learn=learn,
            diagnostic=diagnostic,
        )
    from gga.game import Game
    from gga.protocol import EpisodeEnded

    from submission.delegation import DelegatingAgent, DelegationConfig
    from submission.llm_interface import LLMConfig

    from .env import TrainingBrowser

    allowed = cfg["train_games"] if learn else cfg["heldout_games"]
    seeds = cfg["train_seeds"] if learn else cfg["eval_seeds"]
    if game_id not in allowed or seed not in seeds:
        raise ValueError("game/seed outside isolated experiment split")
    if not learn:
        # Paired common-random-number evaluation; game seeds are also identical
        # before/after. Still only a public development comparison.
        policy.torch.manual_seed(seed + 100000)
        policy.torch.cuda.manual_seed_all(seed + 100000)
    game = get_game(game_id)
    if game.split != "sample":
        raise ValueError("official sample asset required")
    folder = out / label
    folder.mkdir(parents=True, exist_ok=False)
    os.environ["GGA_SEED"] = str(seed)
    agent_cfg = DelegationConfig(**cfg.get("runtime", {}))
    agent_cfg = replace(agent_cfg, diagnostic_delegate_first=diagnostic)
    agent = DelegatingAgent(
        backend=policy,
        config=LLMConfig(
            model="Qwen/Qwen3.5-4B",
            max_images=1,
            max_tokens=agent_cfg.max_tokens,
            timeout_s=30,
        ),
        delegation_config=agent_cfg,
    )
    # Do not put the diagnostic sub-agent call in an unscored title/loading
    # interval: that interval must stay excluded, including its sampled calls.
    agent.diagnostic_decision_id = None
    g = Game(game_id)
    g.spec, g.reader = game.spec, game.reader
    g._browser = TrainingBrowser(game, seed)
    tracker = BestScoreReward(game.spec.scoring)
    if learn and cfg.get("startup_reward"):
        tracker.startup = StartupReward(cfg["startup_reward"])
    transitions, pending = [], None
    start_index = len(policy.samples)
    version = policy.version
    last_obs = None
    complete = False
    row = {
        "game": game_id,
        "seed": seed,
        "learn": learn,
        "split": "official-public-train"
        if learn
        else "official-public-development-holdout",
        "diagnostic_protocol_probe": diagnostic,
        "policy_version": version,
        "mode": "realtime-unpaused-inference",
        "seconds": cfg["seconds"],
    }
    dump(folder / "episode.json", {**row, "status": "running"})
    try:
        g.initialize(
            {"minutes": cfg["seconds"] / 60, "wall_s": max(180, cfg["seconds"] + 120)}
        )
        tools = g.tools()
        for step in range(cfg.get("max_decisions", 128)):
            if g.is_terminal():
                break
            obs = g.get_observation()
            last_obs = obs
            g.get_score()
            reading = dict(g.reading or {})
            if pending is not None:
                record = finalize_interval(pending, obs, reading, tracker, cfg)
                transitions.append(record)
                append(folder / "transitions.jsonl", record)
                pending = None
            else:
                tracker.update(reading)
                if hasattr(tracker, "startup"):
                    tracker.startup.initialize(reading)
            if obs.info.get("remaining_s") == 0:
                break
            if (
                diagnostic
                and agent.diagnostic_decision_id is None
                and tracker.previous is not None
            ):
                agent.diagnostic_decision_id = agent.decision_id + 1
            policy.calls = []
            started = time.monotonic()
            action = agent.step(obs, tools)
            latency = time.monotonic() - started
            # A game can terminate during inference. Preserve that sampled suffix
            # and the final score even if the harness rejects the late input.
            try:
                execution = g.handle_tool(action.tool, action.params)
            except EpisodeEnded:
                execution = {"ok": False, "error": "episode-ended-during-inference"}
            calls = [
                {
                    **{k: v for k, v in c.items() if k != "request"},
                    **sft_request(folder, c["request"]),
                }
                for c in policy.calls
            ]
            pending = {
                "step": step,
                "elapsed_s": obs.elapsed_s,
                "observation": public_obs(folder, obs),
                "reading_before": reading,
                "action": asdict(action),
                "execution": execution,
                "trace": agent.last_trace,
                "calls": calls,
                "sample_ids": [c["sample_id"] for c in calls],
                "tokens": sum(
                    c["response"]["usage"]["completion_tokens"] for c in calls
                ),
                "inference_s": latency,
                "invalid": agent.last_trace.get("status") != "complete"
                or not execution.get("ok"),
            }
            print(
                "JOINT_PLAY",
                label,
                step,
                action.tool,
                [c["role"] for c in calls],
                round(latency, 3),
                flush=True,
            )
        complete = True
    except EpisodeEnded:
        complete = True
    finally:
        if pending is not None and last_obs is not None:
            try:
                last_obs = g.get_observation()
            except EpisodeEnded:
                pass
            g.get_score()
            # elapsed must cover the final real inference interval, even when
            # no post-terminal screenshot can be captured.
            end_obs = replace(
                last_obs,
                elapsed_s=max(
                    last_obs.elapsed_s, pending["elapsed_s"] + pending["inference_s"]
                ),
            )
            record = finalize_interval(
                pending, end_obs, dict(g.reading or {}), tracker, cfg, final=True
            )
            transitions.append(record)
            append(folder / "transitions.jsonl", record)
        g.stop()
        samples = policy.samples[start_index:]
        row.update(
            status="complete" if complete and not g.driver_error else "failed",
            score=g.get_score(),
            raw_best=g.best_value,
            steps=len(transitions),
            driver_error=g.driver_error,
            render_stats=g.render_stats,
            roles={
                r: sum(s.role == r for s in samples)
                for r in sorted({s.role for s in samples})
            },
            model_calls=len(samples),
            tokens=sum(int(s.tokens.numel()) for s in samples),
        )
        if hasattr(tracker, "startup"):
            row["startup"] = tracker.startup.summary()
        dump(folder / "episode.json", row)
    if policy.version != version:
        raise ValueError("weights changed during episode")
    if learn and cfg.get("save_rollout_tensors", True):
        policy.torch.save(
            {
                "policy_version": version,
                "samples": [
                    {
                        "id": s.id,
                        "role": s.role,
                        "inputs": s.inputs,
                        "tokens": s.tokens,
                        "behavior_logps": s.old_logps,
                    }
                    for s in samples
                ],
            },
            folder / "rollout.pt",
        )
    rewards = [t["reward"] for t in transitions]
    returns = discounted_returns(
        rewards, [t["duration_s"] for t in transitions], cfg["gamma_per_second"]
    )
    by_id = {
        sid: value for t, value in zip(transitions, returns) for sid in t["sample_ids"]
    }
    # Failed driver episodes are never used to update the model.
    sample_returns = [
        by_id.get(s.id) if row["status"] == "complete" else None for s in samples
    ]
    if len(by_id) != len(samples) or set(by_id) != {s.id for s in samples}:
        raise ValueError("every actual sampled call must map to exactly one transition")
    dump(
        folder / "credit.json",
        {
            "policy_version": version,
            "transition_returns": returns,
            "samples": [
                {"sample_id": s.id, "role": s.role, "return": v}
                for s, v in zip(samples, sample_returns)
            ],
        },
    )
    return row, samples, sample_returns


def fingerprint():
    h = hashlib.sha256()
    for p in sorted(HARNESS.rglob("*")):
        if p.is_file() and not any(
            part in {".git", "__pycache__", "node_modules"} for part in p.parts
        ):
            h.update(str(p.relative_to(HARNESS)).encode())
            h.update(hashlib.sha256(p.read_bytes()).digest())
    return h.hexdigest()


def warmup_policy(policy, out, cfg):
    """Compile kernels before scored real-time episodes; exclude from learning."""
    from submission.delegation import DelegatingAgent, DelegationConfig
    from submission.llm_interface import LLMConfig

    from .env import BrowserEnv

    folder = out / "warmup"
    folder.mkdir()
    agent = DelegatingAgent(
        policy,
        LLMConfig(model="Qwen/Qwen3.5-4B", max_images=1, timeout_s=30),
        DelegationConfig(max_calls=1, max_tokens=96, max_time_s=120),
    )
    started = time.monotonic()
    with BrowserEnv(
        cfg["heldout_games"][0], seed=cfg["eval_seeds"][0], max_seconds=1, step_frames=1
    ) as env:
        observation = env.reset().observation
        agent.step(observation, env.tools())
    dump(
        folder / "warmup.json",
        {
            "excluded_from_learning_and_scores": True,
            "seconds": time.monotonic() - started,
            "calls": [
                {
                    **sft_request(folder, c["request"]),
                    "response": c["response"],
                    "latency_s": c["latency_s"],
                }
                for c in policy.calls
            ],
        },
    )
    policy.samples.clear()
    policy.calls = []


def run(args):
    import torch

    cfg = validate_config(json.loads(Path(args.config).read_text()))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    random.seed(cfg.get("seed", 123))
    torch.manual_seed(cfg.get("seed", 123))
    torch.cuda.manual_seed_all(cfg.get("seed", 123))
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(0.94, 21 * 1024**3 / total))
    dump(
        out / "manifest.json",
        {
            "config": cfg,
            "model": "Qwen/Qwen3.5-4B",
            "revision": REVISION if not args.model else None,
            "local_model_override": args.model,
            "resume": args.resume,
            "harness_sha256": fingerprint(),
            "source_sha256": {
                f: hashlib.sha256(
                    (Path(__file__).resolve().parents[1] / f).read_bytes()
                ).hexdigest()
                for f in [
                    "submission/delegation.py",
                    "submission/delegation_prompts.py",
                    "training/joint_policy.py",
                    "training/joint_online.py",
                ]
            },
            "packages": {
                name: __import__("importlib.metadata", fromlist=["version"]).version(
                    name
                )
                for name in [
                    "torch",
                    "transformers",
                    "peft",
                    "bitsandbytes",
                    "playwright",
                ]
            },
            "method": "shared-language-LoRA-on-policy-REINFORCE",
            "scope": "User-authorized isolated official-public experiment; registry splits unchanged.",
            "evaluation_limit": "Public development holdout, NOT hidden Kaggle test or unseen benchmark proof.",
        },
    )
    model_path = args.model
    if not model_path:
        from huggingface_hub import snapshot_download

        model_path = snapshot_download(
            "Qwen/Qwen3.5-4B",
            revision=REVISION,
            allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja"],
        )
    policy = JointQwenPolicy(
        model_path,
        temperature=cfg.get("temperature", 0.8),
        max_pixels=cfg.get("max_pixels", 65536),
        lr=cfg["lr"],
        rank=cfg.get("rank", 8),
    )
    if args.resume:
        policy.restore(args.resume)
    policy.save(out / "initial")
    warmup_policy(policy, out, cfg)
    rows, updates = [], []
    for game in cfg["heldout_games"]:
        for seed in cfg["eval_seeds"]:
            row, _, _ = play_episode(
                policy,
                out,
                cfg,
                game_id=game,
                seed=seed,
                label=f"before-{game}-{seed}",
                learn=False,
            )
            rows.append(row)
            policy.samples.clear()
    for i in range(cfg["episodes"]):
        game = cfg["train_games"][i % len(cfg["train_games"])]
        seed = cfg["train_seeds"][i % len(cfg["train_seeds"])]
        row, samples, returns = play_episode(
            policy,
            out,
            cfg,
            game_id=game,
            seed=seed,
            label=f"train-{i:05d}-{game}-{seed}",
            learn=True,
            diagnostic=bool(cfg.get("diagnostic_delegate_first", False)),
        )
        rows.append(row)
        update = update_policy(policy, samples, returns)
        updates.append(update)
        append(out / "learning.jsonl", {"episode": i, **update})
        policy.save(out / "latest", {"episode": i})
        policy.samples.clear()
        dump(out / "progress.json", {"episodes": rows, "updates": updates})
        print("JOINT_UPDATE", json.dumps(update), flush=True)
    for game in cfg["heldout_games"]:
        for seed in cfg["eval_seeds"]:
            row, _, _ = play_episode(
                policy,
                out,
                cfg,
                game_id=game,
                seed=seed,
                label=f"after-{game}-{seed}",
                learn=False,
            )
            rows.append(row)
            policy.samples.clear()
    policy.save(out / "final")
    learned_roles = sorted(
        {
            r
            for u in updates
            if u.get("updated")
            for r, norms in u.get("per_call_gradient_norms", {}).items()
            if any(n > 0 for n in norms)
        }
    )
    summary = {
        "episodes": rows,
        "metrics": {
            "train_score_mean": sum(r["score"] for r in rows if r["learn"])
            / max(1, sum(r["learn"] for r in rows)),
            "invalid_decisions": sum(
                int(t["invalid"])
                for f in out.glob("*/transitions.jsonl")
                for t in [json.loads(line) for line in f.read_text().splitlines()]
            ),
        },
        "updates": updates,
        "learned_roles": learned_roles,
        "joint_gradient_verified": "main" in learned_roles
        and any(r != "main" for r in learned_roles),
        "all_updates_changed_weights": bool(learned_roles)
        and all(u.get("weights_changed") for u in updates if u.get("updated")),
        "note": "Functional small-run validation; score gains require larger multi-seed evaluation.",
    }
    dump(out / "summary.json", summary)
    print("JOINT_COMPLETE", json.dumps(summary), flush=True)
    if (
        cfg.get("require_joint_gradient", False)
        and not summary["joint_gradient_verified"]
    ):
        raise RuntimeError("no actual main+sub-agent joint gradient; see traces")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="config/joint_official_rl.json")
    p.add_argument("--out", required=True)
    p.add_argument(
        "--resume",
        help="Checkpoint directory with adapter/, learner.pt and policy.json",
    )
    p.add_argument(
        "--model", help="Pinned local Qwen3.5-4B snapshot, otherwise pinned HF download"
    )
    run(p.parse_args())


if __name__ == "__main__":
    main()
