"""Two-GPU synchronous main/sub-agent RL with a single committed policy lineage."""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import shutil
import signal
import time
from collections import Counter
from pathlib import Path

from submission.delegation_prompts import PROMPT_VERSION

from . import ROOT
from .distributed_context import DistributedContext, optimizer_digest
from .graph_workflow import append, dump
from .joint_distributed import update_distributed
from .joint_kl import FrozenReference
from .joint_online import fingerprint, play_episode, validate_config, warmup_policy
from .joint_policy import JointQwenPolicy, parameter_digest
from .joint_ppo import update_ppo, validate_ppo
from .long_state import CheckpointSlots, continuation_info, fresh_label, scheduled_lr
from .startup_curriculum import StartupDataset


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def run(args):
    import torch

    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(0)  # Each worker sees exactly its assigned physical GPU.
    cfg = validate_config(json.loads(args.config.read_text()))
    if world != 2 or cfg["distributed"]["world_size"] != 2:
        raise ValueError("this runner requires two synchronous workers")
    if cfg["prompt_version"] != PROMPT_VERSION or not cfg.get("kl"):
        raise ValueError("pinned prompt and fixed-reference KL required")
    if cfg.get("ppo"):
        validate_ppo(cfg["ppo"])
    ctx = DistributedContext(
        rank,
        world,
        gradient_backend="nccl",
        timeout_s=cfg["distributed"]["collective_timeout_s"],
    )
    flags = {"stop": False}

    def stop(sig, frame):
        flags["stop"] = True

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    out = args.out.resolve()
    rank_dir = out / f"rank-{rank}"
    tracked = [
        "submission/delegation.py",
        "submission/delegation_prompts.py",
        "training/joint_policy.py",
        "training/joint_online.py",
        "training/joint_kl.py",
        "training/startup_reward.py",
        "training/startup_data.py",
        "training/startup_curriculum.py",
        "training/long_state.py",
        "training/distributed_context.py",
        "training/joint_distributed.py",
        "training/joint_parallel.py",
        "training/joint_ppo.py",
        "scripts/run_joint_parallel.py",
    ]
    source = {n: sha(ROOT / n) for n in tracked}
    ctx.same("frozen-sources", source)
    ctx.same("frozen-config", cfg)
    carry = None
    if args.continue_from_run:
        carry, _ = ctx.stage(
            "continuation-validation",
            lambda: continuation_info(args.continue_from_run, cfg, time.time()),
        )
        if (
            abs(args.started_unix - carry["meta"]["started_unix"]) > 1
            or abs(args.deadline_unix - carry["meta"]["deadline_unix"]) > 1
        ):
            raise ValueError("continuation cannot reset the original budget")

    def initialize_output():
        if rank != 0:
            return None
        if out.exists() and not args.resume_run:
            raise FileExistsError(out)
        out.mkdir(parents=True, exist_ok=True)
        meta_path = out / "long-run.json"
        if args.resume_run:
            meta = json.loads(meta_path.read_text())
            if (
                meta["config"] != cfg
                or meta["source_sha256"] != source
                or abs(meta["deadline_unix"] - args.deadline_unix) > 1
            ):
                raise ValueError(
                    "resume requires frozen config, sources and original deadline"
                )
        else:
            meta = {
                "config": cfg,
                "source_sha256": source,
                "harness_sha256": fingerprint(),
                "started_unix": args.started_unix,
                "deadline_unix": args.deadline_unix,
                "initial_checkpoint": str(args.resume),
                "world_size": world,
                "continued_from_run": str(args.continue_from_run)
                if args.continue_from_run
                else None,
                "scope": "Official public development only; not hidden Kaggle test.",
                "prompt_version": PROMPT_VERSION,
            }
            if carry:
                meta["continuation_parent"] = {
                    "checkpoint": str(carry["checkpoint"]),
                    "policy_version": carry["pointer"]["policy_version"],
                    "trainable_sha256": carry["pointer"]["trainable_sha256"],
                    "next_episode": carry["state"]["next_episode"],
                    "old_source_sha256": carry["meta"]["source_sha256"],
                }
                for p in [
                    carry["root"] / "baseline.json",
                    carry["root"] / "best.json",
                    *carry["root"].glob("startup-*.json"),
                ]:
                    if p.is_file():
                        dump(out / p.name, json.loads(p.read_text()))
            dump(meta_path, meta)
        return meta

    meta, _ = ctx.stage("initialize-output", initialize_output)
    meta = ctx.broadcast(meta)
    rank_dir.mkdir(exist_ok=True)
    store = CheckpointSlots(out)
    committed = store.load() if args.resume_run else None
    state = {
        "next_episode": 0,
        "updates_completed": 0,
        "kl_updates_completed": 0,
        "sft_updates_completed": 0,
        "distributed_updates_completed": 0,
        "evaluation_rounds": 0,
        "evaluation_episodes_completed": 0,
        "last_eval_episode": 0,
        "driver_failure_streak": 0,
        "no_update_streak": 0,
        "trained_role_calls": {},
        "started_unix": meta["started_unix"],
        "deadline_unix": meta["deadline_unix"],
        "startup_last_replay_episode": -1,
        "startup_sft_initial_done": not cfg.get("startup_sft"),
    }
    if carry:
        state.update(carry["state"])
    if committed:
        state.update(committed["long_state"])
    state.setdefault("ppo_updates_completed", 0)
    state.setdefault("ppo_optimizer_steps_completed", 0)
    state.setdefault("auxiliary_optimizer_steps_completed", 0)
    state["algorithm"] = "PPO-Clip" if cfg.get("ppo") else "REINFORCE"
    state["ppo_control"] = cfg.get("ppo")
    state.pop("stop_reason", None)
    state.pop("finished_at_utc", None)
    state.setdefault("distributed_updates_completed", 0)
    state["world_size"] = world
    state["gpu_indices"] = cfg["distributed"]["gpus"]
    state["kl_control"] = cfg["kl"]
    state["reference_policy_version"] = 71
    state["startup_reward_config"] = cfg.get("startup_reward")
    if cfg.get("startup_sft") and not state.get("startup_sft_initial_done"):
        raise ValueError(
            "finish the initial correction stage before parallel continuation"
        )
    policy = None

    def status(phase, active=None, **extra):
        value = {
            "rank": rank,
            "pid": os.getpid(),
            "physical_gpu": int(os.environ["GGA_PHYSICAL_GPU"]),
            "phase": phase,
            "active_episode": active,
            "heartbeat_utc": datetime.datetime.now(datetime.UTC).isoformat(),
            "policy_version": getattr(policy, "version", None),
            **extra,
        }
        dump(rank_dir / "status.json", value)

    def progress(phase, **extra):
        status(phase, **extra)
        if rank == 0:
            dump(
                out / "progress.json",
                {
                    **state,
                    "phase": phase,
                    "latest_policy_version": getattr(policy, "version", None),
                    "latest_checkpoint": str(committed["checkpoint"])
                    if committed
                    else None,
                    "active_episode": extra.get("active_episode"),
                    "heartbeat_utc": datetime.datetime.now(datetime.UTC).isoformat(),
                    **extra,
                },
            )

    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(0.94, 21 * 1024**3 / total))

    def load_policy():
        p = JointQwenPolicy(
            args.model,
            temperature=cfg["temperature"],
            max_pixels=cfg["max_pixels"],
            lr=cfg["lr"],
            rank=cfg["rank"],
        )
        parent = (
            committed["checkpoint"]
            if committed
            else carry["checkpoint"]
            if carry
            else args.resume
        )
        p.restore(parent)
        p.reference = FrozenReference(
            p, ROOT / cfg["kl"]["reference_checkpoint"], cfg["kl"]
        )
        p.stats["kl_control"] = cfg["kl"]
        p.stats["distributed"] = {
            "world_size": world,
            "gradient_reduction": "SUM",
            "global_token_normalization": True,
            "rank_role_KL_cap": not bool(cfg.get("ppo")),
        }
        p.stats["algorithm"] = "PPO-Clip" if cfg.get("ppo") else "REINFORCE"
        p.stats["ppo_control"] = cfg.get("ppo")
        return p

    progress("initialization")
    policy, _ = ctx.stage("load-shared-policy-and-reference", load_policy)
    ctx.same(
        "restored-policy",
        {
            "version": policy.version,
            "weights": parameter_digest(policy.model),
            "optimizer": optimizer_digest(policy.optimizer),
            "baselines": policy.baselines,
        },
    )
    if not carry and not committed:
        state["initial_policy_version"] = policy.version

    def initialize_rng():
        saved = getattr(policy, "restored_distributed_rng", None)
        if saved:
            if set(saved) != {str(i) for i in range(world)}:
                raise ValueError("distributed RNG world-size mismatch")
            torch.set_rng_state(saved[str(rank)]["torch_rng"])
            torch.cuda.set_rng_state_all(saved[str(rank)]["cuda_rng"])
            return "restored_per_rank"
        if rank:
            seed = int(
                hashlib.sha256(
                    f"{parameter_digest(policy.model)}:{state['next_episode']}:{rank}:{cfg.get('seed', 123)}".encode()
                ).hexdigest()[:8],
                16,
            )
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            return f"derived_rank_seed:{seed}"
        return "single_parent_rng_preserved"

    rng_mode, _ = ctx.stage("rank-RNG-initialization", initialize_rng)
    properties = torch.cuda.get_device_properties(0)
    layout = ctx.gather(
        {
            "rank": rank,
            "pid": os.getpid(),
            "physical_gpu": int(os.environ["GGA_PHYSICAL_GPU"]),
            "uuid": str(properties.uuid),
            "name": properties.name,
            "rng_mode": rng_mode,
            "initial_policy_version": policy.version,
            "trainable_sha256": parameter_digest(policy.model),
        }
    )
    state["rank_layout"] = layout

    def collect_rng():
        states = ctx.gather(
            {
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all(),
            }
        )
        policy.distributed_rng_states = {str(i): x for i, x in enumerate(states)}

    def validate_replicas():
        weights = ctx.same("checkpoint-weights", parameter_digest(policy.model))
        optimizer = ctx.same("checkpoint-optimizer", optimizer_digest(policy.optimizer))
        ctx.same(
            "checkpoint-version-and-baseline",
            {"version": policy.version, "baselines": policy.baselines},
        )
        return weights, optimizer

    def save_commit():
        nonlocal committed
        weights, optimizer = validate_replicas()
        collect_rng()
        state["replica_weights_sha256"] = weights
        state["replica_optimizer_sha256"] = optimizer

        def save():
            if rank != 0:
                return None
            for p in policy.model.parameters():
                if p.requires_grad and not torch.isfinite(p).all():
                    raise ValueError("nonfinite learned weights")
            state["replica_weights_sha256"] = weights
            state["replica_optimizer_sha256"] = optimizer
            path = store.commit(policy, state)
            return str(path)

        path, _ = ctx.stage("publish-checkpoint", save)
        path = ctx.broadcast(path)
        committed = store.load()
        progress("checkpoint_saved", latest_checkpoint=path)

    def immutable(path):
        validate_replicas()
        collect_rng()

        def save():
            if rank == 0:
                if (path / "policy.json").exists():
                    old = json.loads((path / "policy.json").read_text())
                    if old["trainable_sha256"] != parameter_digest(policy.model):
                        raise ValueError("immutable snapshot mismatch")
                else:
                    policy.save(path, {"long_state": state})

        ctx.stage("save-immutable-evaluation-policy", save)

    def evaluate(label, snapshot):
        frozen = ctx.same("evaluation-frozen-weights", parameter_digest(policy.model))

        def local_evaluation():
            rows = []
            for seed in cfg["eval_seeds"][rank::world]:
                if flags["stop"]:
                    break
                name = fresh_label(out, f"{label}-cavebots-{seed}")
                status(
                    "evaluation",
                    {"game": "cavebots", "seed": seed, "learn": False, "label": name},
                )
                row, _, _ = play_episode(
                    policy,
                    out,
                    cfg,
                    game_id="cavebots",
                    seed=seed,
                    label=name,
                    learn=False,
                )
                row.update(
                    evaluated_sha256=frozen,
                    rank=rank,
                    physical_gpu=int(os.environ["GGA_PHYSICAL_GPU"]),
                )
                dump(out / name / "episode.json", row)
                policy.samples.clear()
                policy.calls = []
                if row["status"] != "complete" or row.get("driver_error"):
                    raise RuntimeError("incomplete parallel evaluation")
                rows.append(row)
            return rows

        progress("evaluation")
        local, _ = ctx.stage("parallel-evaluation", local_evaluation)
        rows = [x for part in ctx.gather(local) for x in part]
        stopping = any(ctx.gather(flags["stop"]))
        ctx.same("evaluation-did-not-change-weights", parameter_digest(policy.model))
        if parameter_digest(policy.model) != frozen:
            raise ValueError("evaluation changed weights")
        if stopping:
            return None
        if len(rows) != len(cfg["eval_seeds"]):
            raise ValueError("evaluation seed group incomplete")
        rows.sort(key=lambda x: x["seed"])
        result = {
            "label": label,
            "episode": state["next_episode"],
            "policy_version": policy.version,
            "trainable_sha256": frozen,
            "checkpoint": str(snapshot),
            "mean_score": sum(x["score"] for x in rows) / len(rows),
            "episodes": rows,
            "scope": "Fixed public development seeds; not hidden Kaggle test.",
            "world_size": world,
        }

        def write():
            if rank == 0:
                dump(out / f"{label}.json", result)
                append(out / "evaluation.jsonl", result)
                best_path = out / "best.json"
                best = json.loads(best_path.read_text()) if best_path.exists() else None
                if best is None or result["mean_score"] > best["mean_score"]:
                    dump(best_path, result)

        ctx.stage("publish-evaluation", write)
        state["evaluation_rounds"] += 1
        state["evaluation_episodes_completed"] += len(rows)
        return result

    try:

        def warmup():
            rng = (torch.get_rng_state(), torch.cuda.get_rng_state_all())
            if not (rank_dir / "warmup/warmup.json").exists():
                if (rank_dir / "warmup").exists():
                    (rank_dir / "warmup").rename(
                        rank_dir / f"warmup-incomplete-{time.time_ns()}"
                    )
                warmup_policy(policy, rank_dir, cfg)
            torch.set_rng_state(rng[0])
            torch.cuda.set_rng_state_all(rng[1])

        progress("warmup")
        ctx.stage("warmup-both-GPUs", warmup)
        if not committed:
            immutable(out / "initial")
            save_commit()
            if rank == 0:
                dump(
                    out / "migration.json",
                    {
                        "parent_run": str(args.continue_from_run) if carry else None,
                        "parent_checkpoint": str(
                            carry["checkpoint"] if carry else args.resume
                        ),
                        "policy_version": policy.version,
                        "trainable_sha256": parameter_digest(policy.model),
                        "next_episode": state["next_episode"],
                        "started_unix": meta["started_unix"],
                        "deadline_unix": meta["deadline_unix"],
                        "world_size": world,
                        "rank_layout": layout,
                        "reference": policy.stats["kl_reference"],
                        "optimizer_sha256": optimizer_digest(policy.optimizer),
                    },
                )
        if "baseline_mean_score" not in state:
            result = evaluate("baseline", out / "initial")
            if result:
                state["baseline_mean_score"] = result["mean_score"]
            save_commit()
        dataset = None
        while True:
            stop_flags = ctx.gather(flags["stop"])
            plan = None
            if rank == 0:
                i = state["next_episode"]
                now = time.time()
                reason = (
                    "user_stop"
                    if any(stop_flags)
                    else "episode_cap"
                    if i >= cfg["episodes"]
                    else "wall_budget"
                    if now >= meta["deadline_unix"] - cfg["final_reserve_s"]
                    else "disk_guard"
                    if shutil.disk_usage(out).free < cfg["minimum_free_gib"] * 1024**3
                    else "source_changed"
                    if any(sha(ROOT / n) != h for n, h in source.items())
                    else None
                )
                if reason:
                    plan = {"action": "stop", "reason": reason}
                elif (
                    i and i % cfg["eval_every"] == 0 and state["last_eval_episode"] < i
                ):
                    plan = {"action": "evaluate", "episode": i}
                elif (
                    cfg.get("startup_sft")
                    and i
                    and i % cfg["startup_sft"]["replay_every"] == 0
                    and state.get("startup_last_replay_episode", -1) < i
                ):
                    plan = {"action": "correct", "episode": i}
                else:
                    n = min(
                        world,
                        cfg["episodes"] - i,
                        cfg["eval_every"] - i % cfg["eval_every"],
                    )
                    plan = {
                        "action": "train",
                        "episodes": list(range(i, i + n)),
                        "lr": scheduled_lr(
                            cfg["lr"],
                            cfg["lr_final"],
                            now - meta["started_unix"],
                            meta["deadline_unix"] - meta["started_unix"],
                        ),
                    }
            plan = ctx.broadcast(plan)
            if plan["action"] == "stop":
                state["stop_reason"] = plan["reason"]
                break
            if plan["action"] == "evaluate":
                snapshot = (
                    out
                    / "evaluated"
                    / f"episode-{state['next_episode']:05d}-policy-{policy.version}"
                )
                immutable(snapshot)
                result = evaluate(f"evaluation-{state['next_episode']:05d}", snapshot)
                if result:
                    state["last_eval_episode"] = state["next_episode"]
                save_commit()
                continue
            if plan["action"] == "correct":
                if dataset is None:
                    progress("startup_dataset")
                    dataset, _ = ctx.stage(
                        "load-startup-replay",
                        lambda: StartupDataset(
                            policy,
                            ROOT / cfg["startup_sft"]["data"],
                            ROOT / cfg["startup_sft"]["source_run"],
                        ),
                    )
                    if rank == 0:
                        dump(out / "startup-dataset-verification.json", dataset.proof)
                recipe = cfg["startup_sft"]
                for _ in range(recipe["replay_steps"]):
                    if state["sft_updates_completed"] >= recipe["max_total_updates"]:
                        break
                    step = state.get("startup_sft_attempts", 0)
                    samples, mask, ids = dataset.batch(
                        step * world + rank, recipe["asteroid_batch"]
                    )
                    progress("startup_sft")
                    if cfg.get("ppo"):
                        # Auxiliary CE is separate from on-policy PPO. Match its LR
                        # to the scheduled policy LR during the PPO continuation.
                        replay_lr = min(
                            recipe["learning_rate"],
                            scheduled_lr(
                                cfg["lr"],
                                cfg["lr_final"],
                                time.time() - meta["started_unix"],
                                meta["deadline_unix"] - meta["started_unix"],
                            ),
                        )
                        replay_lr = ctx.broadcast(replay_lr if rank == 0 else None)
                        update = update_ppo(
                            policy,
                            samples,
                            [None] * len(samples),
                            ctx,
                            lr=replay_lr,
                            cfg=cfg["kl"],
                            ppo=cfg["ppo"],
                            objective="supervised",
                            teacher_mask=mask,
                        )
                        state["auxiliary_optimizer_steps_completed"] += update.get(
                            "optimizer_steps", 0
                        )
                    else:
                        update = update_distributed(
                            policy,
                            samples,
                            [None] * len(samples),
                            ctx,
                            lr=recipe["learning_rate"],
                            cfg=cfg["kl"],
                            objective="supervised",
                            teacher_mask=mask,
                        )
                    all_ids = [v for values in ctx.gather(ids) for v in values]
                    state["startup_sft_attempts"] = step + 1
                    if update["updated"]:
                        state["sft_updates_completed"] += 1
                        state["startup_sft_used_rows"] = sorted(
                            set(state.get("startup_sft_used_rows", [])) | set(all_ids)
                        )
                    state["last_sft_update"] = {
                        k: v
                        for k, v in update.items()
                        if k
                        not in {
                            "per_call_gradient_norms",
                            "rank_probability_parity",
                            "kl_attempts",
                        }
                    }
                    if rank == 0:
                        append(
                            out / "supervised-updates.jsonl",
                            {"step": step, "row_ids": all_ids, **update},
                        )
                    save_commit()
                    if not update["updated"]:
                        break
                state["startup_last_replay_episode"] = state["next_episode"]
                save_commit()
                continue

            def play(plan=plan):
                if rank >= len(plan["episodes"]):
                    return None, [], []
                i = plan["episodes"][rank]
                game = cfg["train_games"][i % len(cfg["train_games"])]
                seed = cfg["train_seed_start"] + i
                name = fresh_label(out, f"train-{i:05d}-{game}-{seed}")
                status(
                    "gameplay",
                    {
                        "game": game,
                        "seed": seed,
                        "learn": True,
                        "label": name,
                        "episode": i,
                    },
                )
                row, samples, returns = play_episode(
                    policy,
                    out,
                    {**cfg, "train_seeds": [seed]},
                    game_id=game,
                    seed=seed,
                    label=name,
                    learn=True,
                )
                row.update(
                    global_episode=i,
                    rank=rank,
                    physical_gpu=int(os.environ["GGA_PHYSICAL_GPU"]),
                    episode_folder=name,
                )
                dump(out / name / "episode.json", row)
                if row["status"] != "complete":
                    samples, returns = [], []
                status("waiting_for_peer")
                return row, samples, returns

            progress("parallel_gameplay")
            played, _ = ctx.stage("parallel-gameplay", play)
            row, samples, returns = played
            rows = [x for x in ctx.gather(row) if x]
            progress("policy_update")
            if cfg.get("ppo"):
                update = update_ppo(
                    policy,
                    samples,
                    returns,
                    ctx,
                    lr=plan["lr"],
                    cfg=cfg["kl"],
                    ppo=cfg["ppo"],
                )
                if update["updated"]:
                    state["ppo_updates_completed"] += 1
                state["ppo_optimizer_steps_completed"] += update.get(
                    "optimizer_steps", 0
                )
            else:
                update = update_distributed(
                    policy, samples, returns, ctx, lr=plan["lr"], cfg=cfg["kl"]
                )
            state["next_episode"] += len(plan["episodes"])
            state["no_update_streak"] = (
                0 if update["updated"] else state["no_update_streak"] + 1
            )
            state["driver_failure_streak"] = (
                state["driver_failure_streak"] + 1
                if any(x["status"] != "complete" for x in rows)
                else 0
            )
            if update["updated"]:
                state["updates_completed"] += 1
                state["kl_updates_completed"] += 1
                state["distributed_updates_completed"] += 1
                counts = Counter(state["trained_role_calls"])
                counts.update(update["roles"])
                state["trained_role_calls"] = dict(counts)
            state["last_update"] = {
                k: v
                for k, v in update.items()
                if k
                not in {
                    "per_call_gradient_norms",
                    "rank_probability_parity",
                    "kl_attempts",
                }
            }
            save_commit()
            if rank == 0:
                append(
                    out / "learning.jsonl",
                    {"episodes": plan["episodes"], "episode_rows": rows, **update},
                )
            policy.samples.clear()
            policy.calls = []
            if state["driver_failure_streak"] >= cfg["max_driver_failures"]:
                state["stop_reason"] = "driver_failure_guard"
                break
            if state["no_update_streak"] >= cfg["max_no_update_streak"]:
                state["stop_reason"] = "no_update_guard"
                break
        if state["stop_reason"] in {"wall_budget", "episode_cap"} and not any(
            ctx.gather(flags["stop"])
        ):
            snapshot = out / "evaluated" / f"final-policy-{policy.version}"
            immutable(snapshot)
            result = evaluate("final-evaluation", snapshot)
            state["final_evaluation_complete"] = result is not None
            if any(ctx.gather(flags["stop"])):
                state["stop_reason"] = "user_stop"
        state["finished_at_utc"] = datetime.datetime.now(datetime.UTC).isoformat()
        save_commit()
        progress("finished")
        if rank == 0:
            dump(
                out / "summary.json",
                {
                    **state,
                    "latest_policy_version": policy.version,
                    "latest_checkpoint": str(committed["checkpoint"]),
                },
            )
    except BaseException as exc:
        status("failed", error=repr(exc))
        if rank == 0:
            progress("failed", error=repr(exc))
        raise
    finally:
        ctx.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ["config", "out", "resume", "model"]:
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--started-unix", type=float, required=True)
    p.add_argument("--deadline-unix", type=float, required=True)
    p.add_argument("--resume-run", action="store_true")
    p.add_argument("--continue-from-run", type=Path)
    run(p.parse_args())


if __name__ == "__main__":
    main()
