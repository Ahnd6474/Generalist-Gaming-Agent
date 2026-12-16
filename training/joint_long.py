"""Wall-time-bounded shared main/sub-agent RL with periodic public evaluation."""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import shutil
import signal
import time
from collections import Counter
from pathlib import Path

from submission.delegation_prompts import PROMPT_VERSION

from . import ROOT
from .graph_workflow import append, dump
from .joint_kl import FrozenReference, guarded_policy_update, validate_kl
from .joint_online import fingerprint, play_episode, validate_config, warmup_policy
from .joint_policy import JointQwenPolicy, parameter_digest, update_policy
from .long_state import CheckpointSlots, continuation_info, fresh_label, scheduled_lr
from .startup_curriculum import run_correction


def sha(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def run(args):
    import torch

    cfg = validate_config(json.loads(Path(args.config).read_text()))
    if cfg.get("prompt_version") != PROMPT_VERSION or cfg["eval_every"] < 1:
        raise ValueError("long-run prompt/evaluation configuration mismatch")
    for key in ["budget_hours", "lr_final", "final_reserve_s", "minimum_free_gib"]:
        if not math.isfinite(cfg[key]) or cfg[key] <= 0:
            raise ValueError("invalid long-run parameter: " + key)
    scheduled_lr(cfg["lr"], cfg["lr_final"], 0, cfg["budget_hours"] * 3600)
    if cfg["final_reserve_s"] >= cfg["budget_hours"] * 3600:
        raise ValueError("final reserve exceeds wall budget")
    if args.deadline_unix <= time.time():
        raise ValueError("run deadline has expired")
    if cfg.get("kl"):
        validate_kl(cfg["kl"])
    start_seed = cfg["train_seed_start"]
    if (
        type(start_seed) is not int
        or start_seed < 0
        or start_seed + cfg["episodes"] >= 2**32
    ):
        raise ValueError("invalid seed stream")
    if any(start_seed <= s < start_seed + cfg["episodes"] for s in cfg["eval_seeds"]):
        raise ValueError("generated training seed stream overlaps evaluation")
    out = Path(args.out)
    resumed = out.exists()
    if resumed and not args.resume_run:
        raise FileExistsError(out)
    out.mkdir(parents=True, exist_ok=True)
    store = CheckpointSlots(out)
    committed = store.load() if resumed else None
    carry = (
        continuation_info(args.continue_from_run, cfg, time.time())
        if args.continue_from_run
        else None
    )
    if carry and (
        abs(args.started_unix - carry["meta"]["started_unix"]) > 1
        or abs(args.deadline_unix - carry["meta"]["deadline_unix"]) > 1
    ):
        raise ValueError("continuation must preserve original budget timestamps")
    if carry and (resumed or Path(args.resume).resolve() != carry["checkpoint"]):
        raise ValueError(
            "continuation must restore the exact published parent checkpoint"
        )
    meta_path = out / "long-run.json"
    tracked = [
        "submission/delegation.py",
        "submission/delegation_prompts.py",
        "training/joint_online.py",
        "training/joint_policy.py",
        "training/long_state.py",
        "training/joint_long.py",
        "training/joint_kl.py",
        "training/startup_reward.py",
        "training/startup_curriculum.py",
        "training/startup_data.py",
    ]
    source = {p: sha(ROOT / p) for p in tracked}
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        if meta["config"] != cfg or meta["source_sha256"] != source:
            raise ValueError(
                "resume requires the same frozen configuration and sources"
            )
        if abs(meta["deadline_unix"] - args.deadline_unix) > 1:
            raise ValueError("resume cannot silently reset the original deadline")
    else:
        meta = {
            "config": cfg,
            "started_unix": args.started_unix,
            "deadline_unix": args.deadline_unix,
            "initial_checkpoint": str(args.resume),
            "continued_from_run": str(carry["root"]) if carry else None,
            "continuation_parent": {
                "checkpoint": str(carry["checkpoint"]),
                "policy_version": carry["pointer"]["policy_version"],
                "trainable_sha256": carry["pointer"]["trainable_sha256"],
                "next_episode": carry["state"]["next_episode"],
                "old_source_sha256": carry["meta"]["source_sha256"],
            }
            if carry
            else None,
            "source_sha256": source,
            "harness_sha256": fingerprint(),
            "prompt_version": PROMPT_VERSION,
            "scope": "Official public development games; not hidden Kaggle test.",
        }
        dump(meta_path, meta)
    flags = {"stop": False}

    def stop(sig, frame):
        flags["stop"] = True

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    state = {
        "next_episode": 0,
        "updates_completed": 0,
        "evaluation_rounds": 0,
        "evaluation_episodes_completed": 0,
        "last_eval_episode": 0,
        "no_update_streak": 0,
        "driver_failure_streak": 0,
        "trained_role_calls": {},
        "started_unix": meta["started_unix"],
        "deadline_unix": meta["deadline_unix"],
        "initial_policy_version": 71,
    }
    if carry:
        state.update(carry["state"])
        prior_files = [
            carry["root"] / "baseline.json",
            carry["root"] / "best.json",
            *carry["root"].glob("startup-*.json"),
        ]
        for path in prior_files:
            if path.is_file():
                dump(out / path.name, json.loads(path.read_text()))
    if committed:
        state.update(committed["long_state"])
    state.pop("stop_reason", None)
    state.pop("finished_at_utc", None)
    state.setdefault("kl_updates_completed", 0)
    state.setdefault("sft_updates_completed", 0)
    state.setdefault("startup_last_replay_episode", -1)
    state["startup_reward_config"] = cfg.get("startup_reward")
    state["kl_control"] = cfg.get("kl")
    state["reference_policy_version"] = 71 if cfg.get("kl") else None

    policy = None

    def progress(phase, **extra):
        dump(
            out / "progress.json",
            {
                **state,
                "phase": phase,
                "active_episode": None,
                "latest_policy_version": getattr(policy, "version", None),
                "latest_checkpoint": str(committed["checkpoint"])
                if committed
                else None,
                "heartbeat_utc": datetime.datetime.now(datetime.UTC).isoformat(),
                **extra,
            },
        )

    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(0.94, 21 * 1024**3 / total))
    policy = JointQwenPolicy(
        args.model,
        temperature=cfg["temperature"],
        max_pixels=cfg["max_pixels"],
        lr=cfg["lr"],
        rank=cfg["rank"],
    )
    parent = committed["checkpoint"] if committed else Path(args.resume)
    policy.restore(parent)
    if not committed and not carry:
        state["initial_policy_version"] = policy.version
    if cfg.get("kl"):
        policy.reference = FrozenReference(
            policy, ROOT / cfg["kl"]["reference_checkpoint"], cfg["kl"]
        )
        policy.stats["kl_control"] = cfg["kl"]
    if carry:
        policy.save(
            out / "initial",
            {
                "segment_initial_policy_version": policy.version,
                "continued_from_run": str(carry["root"]),
            },
        )
        committed_path = store.commit(policy, state)
        committed = store.load()
        dump(
            out / "migration.json",
            {
                "parent_run": str(carry["root"]),
                "parent_checkpoint": str(carry["checkpoint"]),
                "policy_version": policy.version,
                "trainable_sha256": parameter_digest(policy.model),
                "next_episode": state["next_episode"],
                "parent_status": json.loads(
                    (carry["root"] / "run-state.json").read_text()
                )["status"],
                "startup_reward": cfg.get("startup_reward"),
                "startup_sft": cfg.get("startup_sft"),
                "started_unix": meta["started_unix"],
                "deadline_unix": meta["deadline_unix"],
                "kl": cfg["kl"],
                "checkpoint": str(committed_path),
            },
        )

    def save_commit():
        nonlocal committed
        for p in policy.model.parameters():
            if p.requires_grad and not torch.isfinite(p).all():
                raise ValueError("nonfinite learned weights")
        checkpoint = store.commit(policy, state)
        committed = store.load()
        progress(
            "checkpoint_saved",
            latest_policy_version=policy.version,
            latest_checkpoint=str(checkpoint),
        )

    def evaluate(label, snapshot):
        frozen = parameter_digest(policy.model)
        rows = []
        for seed in cfg["eval_seeds"]:
            if flags["stop"]:
                return None
            base = f"{label}-cavebots-{seed}"
            existing = None
            for p in sorted(out.glob(base + "*/episode.json")):
                row = json.loads(p.read_text())
                if (
                    row.get("status") == "complete"
                    and row.get("evaluated_sha256") == frozen
                ):
                    existing = row
                    break
            if existing is not None:
                rows.append(existing)
                continue
            name = fresh_label(out, base)
            progress(
                "evaluation",
                active_episode={
                    "game": "cavebots",
                    "seed": seed,
                    "learn": False,
                    "label": name,
                },
                latest_policy_version=policy.version,
            )
            row, _, _ = play_episode(
                policy,
                out,
                cfg,
                game_id="cavebots",
                seed=seed,
                label=name,
                learn=False,
                diagnostic=False,
            )
            policy.samples.clear()
            policy.calls = []
            row["evaluated_sha256"] = frozen
            dump(out / name / "episode.json", row)
            if row["status"] != "complete":
                raise RuntimeError(
                    "failed evaluation driver; incomplete groups cannot select best policy"
                )
            rows.append(row)
        if parameter_digest(policy.model) != frozen:
            raise ValueError("evaluation changed policy weights")
        result = {
            "label": label,
            "episode": state["next_episode"],
            "policy_version": policy.version,
            "trainable_sha256": frozen,
            "checkpoint": str(snapshot),
            "mean_score": sum(r["score"] for r in rows) / len(rows),
            "episodes": rows,
            "scope": "Fixed public development seeds; selection is not proof of generalization.",
        }
        dump(out / f"{label}.json", result)
        append(out / "evaluation.jsonl", result)
        state["evaluation_rounds"] += 1
        state["evaluation_episodes_completed"] += len(rows)
        best_path = out / "best.json"
        best = json.loads(best_path.read_text()) if best_path.exists() else None
        if best is None or result["mean_score"] > best["mean_score"]:
            dump(best_path, result)
        print("LONG_EVALUATION", json.dumps(result), flush=True)
        return result

    try:
        progress("warmup", latest_policy_version=policy.version)
        if not (out / "warmup/warmup.json").exists():
            if (out / "warmup").exists():
                (out / "warmup").rename(out / fresh_label(out, "warmup-incomplete"))
            warmup_rng = (torch.get_rng_state(), torch.cuda.get_rng_state_all())
            warmup_policy(policy, out, cfg)
            if committed or carry:
                torch.set_rng_state(warmup_rng[0])
                torch.cuda.set_rng_state_all(warmup_rng[1])
        if cfg.get("startup_sft") and not state.get("startup_sft_initial_done"):
            run_correction(
                policy, out, cfg, state, save_commit, progress, lambda: flags["stop"]
            )
        if "baseline_mean_score" not in state:
            initial = out / "initial"
            if not (initial / "policy.json").exists():
                policy.save(initial, {"initial_policy_version": policy.version})
            result = evaluate("baseline", initial)
            if result is not None:
                state["baseline_mean_score"] = result["mean_score"]
                save_commit()
        stop_reason = "user_stop" if flags["stop"] else "episode_cap"
        while state["next_episode"] < cfg["episodes"]:
            now = time.time()
            if flags["stop"]:
                stop_reason = "user_stop"
                break
            if now >= meta["deadline_unix"] - cfg["final_reserve_s"]:
                stop_reason = "wall_budget"
                break
            if shutil.disk_usage(out).free < cfg["minimum_free_gib"] * 1024**3:
                stop_reason = "disk_guard"
                break
            if any(sha(ROOT / p) != value for p, value in source.items()):
                stop_reason = "source_changed"
                break
            if (
                state["next_episode"]
                and state["next_episode"] % cfg["eval_every"] == 0
                and state["last_eval_episode"] < state["next_episode"]
            ):
                snapshot = (
                    out
                    / "evaluated"
                    / f"episode-{state['next_episode']:05d}-policy-{policy.version}"
                )
                if not (snapshot / "policy.json").exists():
                    policy.save(snapshot, {"long_state": state})
                result = evaluate(f"evaluation-{state['next_episode']:05d}", snapshot)
                if result is None:
                    stop_reason = "user_stop"
                    break
                state["last_eval_episode"] = state["next_episode"]
                save_commit()
                continue
            if (
                cfg.get("startup_sft")
                and state["next_episode"] > 0
                and state["next_episode"] % cfg["startup_sft"]["replay_every"] == 0
                and state["startup_last_replay_episode"] < state["next_episode"]
            ):
                run_correction(
                    policy,
                    out,
                    cfg,
                    state,
                    save_commit,
                    progress,
                    lambda: flags["stop"],
                    replay=True,
                )
                state["startup_last_replay_episode"] = state["next_episode"]
                save_commit()
                if flags["stop"]:
                    stop_reason = "user_stop"
                    break
            i = state["next_episode"]
            game = cfg["train_games"][i % len(cfg["train_games"])]
            seed = start_seed + i
            episode_cfg = {**cfg, "train_seeds": [seed]}
            name = fresh_label(out, f"train-{i:05d}-{game}-{seed}")
            lr = scheduled_lr(
                cfg["lr"],
                cfg["lr_final"],
                now - meta["started_unix"],
                meta["deadline_unix"] - meta["started_unix"],
            )
            progress(
                "gameplay",
                active_episode={
                    "game": game,
                    "seed": seed,
                    "learn": True,
                    "label": name,
                },
                latest_policy_version=policy.version,
                learning_rate=lr,
            )
            row, samples, returns = play_episode(
                policy,
                out,
                episode_cfg,
                game_id=game,
                seed=seed,
                label=name,
                learn=True,
                diagnostic=False,
            )
            progress(
                "policy_update", latest_policy_version=policy.version, learning_rate=lr
            )
            update = (
                guarded_policy_update(policy, samples, returns, lr=lr, cfg=cfg["kl"])
                if cfg.get("kl")
                else update_policy(policy, samples, returns, lr=lr)
            )
            state["driver_failure_streak"] = (
                state["driver_failure_streak"] + 1 if row["status"] != "complete" else 0
            )
            state["no_update_streak"] = (
                0 if update.get("updated") else state["no_update_streak"] + 1
            )
            if update.get("updated"):
                state["updates_completed"] += 1
                if cfg.get("kl"):
                    state["kl_updates_completed"] += 1
                counts = Counter(state["trained_role_calls"])
                counts.update(update["roles"])
                state["trained_role_calls"] = dict(counts)
            state["next_episode"] += 1
            state["last_update"] = {
                k: update.get(k)
                for k in [
                    "updated",
                    "reason",
                    "policy_version",
                    "samples",
                    "response_tokens",
                    "roles",
                    "loss",
                    "grad_norm",
                    "weights_before",
                    "weights_after",
                    "weights_changed",
                    "kl_before",
                    "kl_after",
                    "kl_beta",
                    "target_kl",
                    "backtracks",
                    "reference_unchanged",
                    "rollback_verified",
                    "learning_rate",
                ]
            }
            save_commit()
            append(
                out / "learning.jsonl",
                {"episode": i, "episode_folder": name, "learning_rate": lr, **update},
            )
            policy.samples.clear()
            policy.calls = []
            print("LONG_UPDATE", i, json.dumps(state["last_update"]), flush=True)
            if state["driver_failure_streak"] >= cfg["max_driver_failures"]:
                stop_reason = "driver_failure_guard"
                break
            if state["no_update_streak"] >= cfg["max_no_update_streak"]:
                stop_reason = "no_update_guard"
                break
        if not flags["stop"] and stop_reason in {"wall_budget", "episode_cap"}:
            snapshot = out / "evaluated" / f"final-policy-{policy.version}"
            policy.save(snapshot, {"long_state": state})
            final_result = evaluate("final-evaluation", snapshot)
            state["final_evaluation_complete"] = final_result is not None
            if flags["stop"]:
                stop_reason = "user_stop"
            save_commit()
        state["stop_reason"] = stop_reason
        state["finished_at_utc"] = datetime.datetime.now(datetime.UTC).isoformat()
        save_commit()
        progress(
            "finished",
            latest_policy_version=policy.version,
            stop_reason=stop_reason,
            finished_at_utc=state["finished_at_utc"],
        )
        dump(
            out / "summary.json",
            {
                **state,
                "latest_checkpoint": str(committed["checkpoint"]),
                "best": json.loads((out / "best.json").read_text())
                if (out / "best.json").exists()
                else None,
            },
        )
    except BaseException:
        progress("failed", latest_policy_version=policy.version)
        raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--resume", required=True, type=Path)
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--started-unix", required=True, type=float)
    p.add_argument("--deadline-unix", required=True, type=float)
    p.add_argument("--resume-run", action="store_true")
    p.add_argument("--continue-from-run", type=Path)
    run(p.parse_args())


if __name__ == "__main__":
    main()
