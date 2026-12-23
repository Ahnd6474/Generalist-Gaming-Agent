"""Two-GPU interactive outcome GRPO with a paired native-game control."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import signal
import time
from pathlib import Path

from . import ROOT


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def pins(names):
    return {n: sha(ROOT / n) for n in names}


def validate_evaluation(row, *, hybrid, supervised_only=False):
    """Keep failed policy episodes visible in SFT comparisons, with zero credit."""
    if row["status"] != "complete":
        raise ValueError("native evaluation failed")
    if hybrid and not row["delta_ppo"]["valid"]:
        if not supervised_only:
            raise ValueError(
                "delta evaluation integrity failed: " + str(row["delta_ppo"])
            )
        # A completed policy may reset its game. Retain native readings and the
        # invalid ledger for diagnosis, but never award normalized evaluation
        # credit or turn this trajectory into a training/reward sample.
        row["evaluation_integrity_failure"] = dict(row["delta_ppo"])
        row["score"] = 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--attempt", type=int, default=0)
    args = ap.parse_args()
    local = int(os.environ["LOCAL_RANK"])
    devices = os.environ.get("CUDA_VISIBLE_DEVICES", "0,1").split(",")
    if len(devices) != 2:
        raise ValueError("two physical GPUs required")
    os.environ["CUDA_VISIBLE_DEVICES"] = devices[local]
    import fcntl

    import torch

    from . import tool_ppo_rollout
    from .distributed_context import DistributedContext, optimizer_digest
    from .graph_workflow import append, dump
    from .joint_kl import FrozenReference
    from .joint_policy import parameter_digest
    from .success_sft_eval import RegisteredGameShell
    from .tool_grpo_update import update_group_policy
    from .tool_ppo_credit import group_advantages
    from .tool_ppo_policy import PPOToolPolicy

    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    if world != 2:
        raise ValueError("world_size2 required")
    run = args.out.resolve()
    protocol = json.loads((run / "protocol.json").read_text())
    cfg = json.loads((run / "config.json").read_text())
    if sha(run / "config.json") != protocol["config_sha256"]:
        raise ValueError("run config pin mismatch")
    long = cfg.get("long_run")
    hybrid = cfg.get("delta_ppo") is not None
    if hybrid:
        from .action_delta import options as delta_options
        from .action_delta import targets as delta_targets

        delta_options(cfg["delta_ppo"])
        if cfg.get("local_delta") is not None:
            from functools import partial

            from .local_delta import options as local_options
            from .local_delta import targets as local_targets

            local_options(cfg["local_delta"])
            delta_targets = partial(local_targets, local_config=cfg["local_delta"])
        if long:
            raise ValueError(
                "delta PPO requires an isolated pilot, not a live long run"
            )
    if long or hybrid:
        from . import tool_grpo_long as lifecycle

    if long:
        lifecycle.validate_long(cfg)
    progress = {
        "next_group": 0,
        "updates": 0,
        "last_eval_updates": 0,
        "consecutive_quarantines": 0,
        "reports": [],
    }
    resume_path = ROOT / cfg["parent"]
    if long and args.attempt:
        resume_path, progress = lifecycle.read_latest(run)
    attempt_dir = run / ("attempt-" + str(args.attempt)) if long else run
    attempt_dir.mkdir(exist_ok=True)
    from .tool_grpo_fast_config import execution_options

    execution = execution_options(cfg.get("execution"))
    if execution is not None:
        from functools import partial

        from .tool_grpo_fast import update_group_policy_fast

        update_group_policy = partial(update_group_policy_fast, execution=execution)
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(0.48)
    ctx = DistributedContext(rank, world, gradient_backend="nccl", timeout_s=1800)
    stop = {"requested": False}
    for sig in [signal.SIGINT, signal.SIGTERM]:
        signal.signal(sig, lambda *_: stop.update(requested=True))
    lock = None
    started = protocol["created_unix"] if long else time.time()
    state = {
        "status": "running",
        "training_active": False,
        "phase": "loading",
        "group": 0,
    }
    rankdir = attempt_dir / ("rank-" + str(rank))
    rankdir.mkdir(exist_ok=True)

    def check_source():
        if sha(run / "config.json") != protocol["config_sha256"]:
            raise ValueError("run config pin mismatch")
        if pins(protocol["source_sha256"]) != protocol["source_sha256"]:
            raise ValueError("registered source changed")
        if not long and time.time() - started > cfg["budget_seconds"]:
            raise TimeoutError("bounded pilot exceeded time budget")
        if not long and stop["requested"]:
            raise InterruptedError("stop requested")

    def status(phase, **extra):
        state.update(
            phase=phase,
            heartbeat_unix=time.time(),
            attempt=args.attempt,
            completed_groups=progress["next_group"],
            updated_groups=progress["updates"],
            target_updates=long["target_updates"] if long else None,
            **extra,
        )
        dump(
            rankdir / "state.json",
            {**state, "pid": os.getpid(), "physical_gpu": devices[local]},
        )
        if rank == 0:
            dump(run / "run-state.json", {**state, "world_size": world})

    try:

        def acquire():
            nonlocal lock
            if rank == 0:
                lock = (ROOT / ".tools/tool-grpo-v1/active.lock").open("a+")
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                (attempt_dir / "worker-started.json").open("x").write(
                    json.dumps({"pid": os.getpid(), "time_unix": time.time()})
                )
            return True

        ctx.stage("exclusive-pilot", acquire)
        ctx.stage("source-check", check_source)

        def load():
            p = PPOToolPolicy(
                ROOT / ".tools/models/Qwen3.5-4B",
                temperature=0.6,
                rank=8,
                max_pixels=65536,
                point_pixels=262144,
            )
            p.restore(resume_path)
            p.configure_grounding(ROOT / cfg["grounding"])
            if long or hybrid:
                lifecycle.restore_rank_rng(p, rank, world)
                for group in p.optimizer.param_groups:
                    group["lr"] = cfg["lr"]
                p.stats["optimizer_continuation"] = True
                if cfg.get("reset_optimizer"):
                    p.optimizer = torch.optim.AdamW(
                        [v for v in p.model.parameters() if v.requires_grad],
                        lr=cfg["lr"],
                        weight_decay=0,
                    )
                    p.stats["optimizer_continuation"] = False
                    p.stats["optimizer_reset_reason"] = (
                        "new owned-local advantage units; preserve weights and rank RNG, reset stale moments"
                    )
            else:
                p.optimizer = torch.optim.AdamW(
                    [v for v in p.model.parameters() if v.requires_grad],
                    lr=cfg["lr"],
                    weight_decay=0,
                )
                p.baselines = {}
            p.reference = FrozenReference(
                p, ROOT / cfg["kl"]["reference_checkpoint"], cfg["kl"]
            )
            p.stats.update(
                algorithm="verified-success-supervised-CE-reference71"
                if cfg.get("supervised_only")
                else (
                    "hybrid-action-delta-PPO"
                    if hybrid
                    else "interactive-outcome-GRPO-PPO-Clip"
                ),
                token_ppo_compatible=True,
            )
            return p

        p, _ = ctx.stage("load-identical-parent", load)
        initial = ctx.same("parent-digest", parameter_digest(p.model))
        ctx.same("initial-Adam", optimizer_digest(p.optimizer))
        ctx.same("fixed-grounding", p.verify_grounding())
        if long or hybrid:
            proof = {
                "checkpoint": str(resume_path),
                "policy_version": p.version,
                "optimizer_state_entries": len(p.optimizer.state),
                "optimizer_max_step": max(
                    (float(x.get("step", 0)) for x in p.optimizer.state.values()),
                    default=0,
                ),
                "optimizer_sha256": optimizer_digest(p.optimizer),
                "weights_sha256": initial,
                "rank_rng_restored": True,
                "optimizer_reset": bool(cfg.get("reset_optimizer")),
                "progress": progress,
            }
            if rank == 0:
                dump(attempt_dir / "initial-state.json", proof)
        last_saved = resume_path
        tool_ppo_rollout.Game = RegisteredGameShell

        def evaluate(label, seeds=None, sampling_seed=None):
            status(label, training_active=False)
            rows = []
            before = parameter_digest(p.model)
            for game in cfg["eval_games"]:
                ctx.stage("source-check", check_source)
                selected_seeds = cfg["eval_seeds"] if seeds is None else seeds
                for seed in selected_seeds[rank::world]:
                    ecfg = {
                        **cfg,
                        "eval_seeds": selected_seeds,
                        "seconds": cfg["eval_seconds"].get(game, 60),
                        "sampling_seed": cfg.get(
                            "eval_sampling_seed", cfg["sampling_seed"]
                        ),
                    }
                    if long:
                        ecfg["sampling_seed"] = (
                            long["eval_sampling_seed"]
                            if sampling_seed is None
                            else sampling_seed + rank
                        )

                    def play(game=game, seed=seed, ecfg=ecfg):
                        return tool_ppo_rollout.play_aligned_episode(
                            p,
                            rankdir,
                            ecfg,
                            game_id=game,
                            seed=seed,
                            label=label + "-" + game + "-" + str(seed),
                            learn=False,
                        )[0]

                    row, _ = ctx.stage(label + "-" + game, play)

                    def validate_row(row=row):
                        validate_evaluation(
                            row,
                            hybrid=hybrid,
                            supervised_only=bool(cfg.get("supervised_only")),
                        )

                    ctx.stage(label + "-" + game + "-validate", validate_row)
                    rows.append(row)
                    p.samples.clear()
                    p.calls = []
                    dump(
                        rankdir / (label + ".json"),
                        {"status": "running", "episodes": rows},
                    )
            if parameter_digest(p.model) != before:
                raise ValueError("evaluation changed weights")
            result = [r for part in ctx.gather(rows) for r in part]
            if rank == 0:
                dump(
                    run / (label + ".json"),
                    {
                        "status": "complete",
                        "episodes": result,
                        "weights_unchanged": True,
                        "language_sha256": before,
                        "grounding": p.verify_grounding(),
                        "source_sha256": protocol["source_sha256"],
                    },
                )
            dump(rankdir / (label + ".json"), {"status": "complete", "episodes": rows})
            return result

        def checkpoint(label, group_index):
            nonlocal last_saved
            p.distributed_rng_states = ctx.gather(
                {
                    "torch_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state_all(),
                }
            )

            def save():
                if rank == 0:
                    path = (
                        (attempt_dir / "checkpoints" / label) if long else run / label
                    )
                    if path.exists():
                        raise FileExistsError(path)
                    metadata = {
                        "completed_groups": group_index,
                        "parent_policy": cfg["parent_policy_version"]
                        if hybrid
                        else (1179 if long else 1176),
                        "group_size": 4,
                        "outcome_grpo": not hybrid,
                        "delta_ppo": hybrid,
                        "supervised_only": bool(cfg.get("supervised_only")),
                        "fixed_grounding": p.verify_grounding(),
                    }
                    if long or cfg.get("local_delta") is not None:
                        metadata["progress"] = dict(progress)
                        lifecycle.atomic_save(p, path, metadata)
                    else:
                        p.save(path, metadata)
                    dump(
                        path / "tool_runtime.json",
                        {
                            "policy_class": "training.tool_ppo_policy.PPOToolPolicy",
                            "agent_class": "training.grounded_tool_agent.GroundedToolAgent",
                            "grounding_checkpoint": cfg["grounding"],
                            "sampling_probabilities": "actual generation scores, temperature .6, no top-k/top-p truncation",
                            "reference71": True,
                            "outcome_grpo": not hybrid,
                            "delta_ppo": hybrid,
                        },
                    )

            ctx.stage("save-" + label, save)
            ctx.same("saved-weights", parameter_digest(p.model))
            ctx.same("saved-Adam", optimizer_digest(p.optimizer))
            last_saved = (attempt_dir / "checkpoints" / label) if long else run / label
            if long and rank == 0:
                names = [
                    "learner.pt",
                    "policy.json",
                    "adapter/adapter_model.safetensors",
                    "long_progress.json",
                    "frozen_grounding.json",
                ]
                hashes = {name: lifecycle.file_sha(last_saved / name) for name in names}
                lifecycle.commit_latest(run, last_saved, dict(progress), hashes)
            ctx.gather(True)

        if long:
            if args.attempt == 0:
                rows = (
                    lifecycle.reuse_baseline(cfg, run, initial) if rank == 0 else None
                )
                rows = ctx.broadcast(rows)
                if rank == 0:
                    dump(
                        run / "best.json",
                        {
                            "checkpoint": cfg["parent"],
                            "validation_score": lifecycle.validation_score(
                                rows, cfg["train_games"]
                            ),
                            "updates": 0,
                            "baseline_mode": "reused",
                        },
                    )
                checkpoint("initial", 0)
        else:
            if cfg.get("baseline_reuse"):
                from .ppo_continuation import reuse

                status("reuse_verified_baseline", training_active=False)
                rows, _ = ctx.stage(
                    "verify-same-policy-baseline",
                    lambda: reuse(cfg, run, initial) if rank == 0 else None,
                )
                ctx.broadcast(rows)
            else:
                evaluate("before")
        if cfg.get("success_warmup"):
            from .local_delta_warmup import run as success_warmup

            status("success_warmup", training_active=True)
            success_warmup(p, ctx, cfg["success_warmup"], cfg, update_group_policy, run)
            checkpoint("success-warmup", 0)
            # CE and PPO have different gradient scales; do not reuse CE moments.
            p.optimizer = torch.optim.AdamW(
                [v for v in p.model.parameters() if v.requires_grad],
                lr=cfg["lr"],
                weight_decay=0,
            )
            ctx.same("fresh-PPO-Adam", optimizer_digest(p.optimizer))
            if rank == 0:
                dump(
                    run / "ppo-optimizer-reset.json",
                    {
                        "policy_version": p.version,
                        "state_entries": len(p.optimizer.state),
                        "lr": cfg["lr"],
                        "reason": "fresh moments for calibrated owned-local PPO after CE",
                    },
                )
            if cfg["success_warmup"].get("evaluate", True):
                evaluate("after-warmup")
        reason = None
        for gi, group in enumerate(cfg["groups"]):
            if gi < progress["next_group"]:
                continue
            if long:
                reason = lifecycle.stop_reason(
                    cfg, run, progress, started, stop["requested"]
                )
                reasons = ctx.gather(reason)
                if any(reasons):
                    reason = next(x for x in reasons if x)
                    break
            if cfg.get("local_delta") is not None:
                remaining = cfg["budget_seconds"] - (time.time() - started)
                reasons = ctx.gather(
                    "stop_requested"
                    if stop["requested"] or (run / "STOP").exists()
                    else (
                        "evaluation_reserve"
                        if remaining < cfg.get("final_eval_reserve_seconds", 2400)
                        else None
                    )
                )
                if any(reasons):
                    reason = next(x for x in reasons if x)
                    break
            ctx.stage("source-check", check_source)
            status("group_rollouts", training_active=True, group=gi, game=group["game"])
            group_version = p.version
            group_digest = ctx.same("frozen-group-policy", parameter_digest(p.model))
            local_rows = []
            local_samples = []
            episodes = []
            for wave in range(2):
                candidate = wave * world + rank
                tcfg = {
                    **cfg,
                    "seconds": cfg.get("train_seconds_by_game", {}).get(
                        group["game"], cfg["train_seconds"]
                    ),
                    "sampling_seed": cfg["sampling_seed"] + gi * 100 + candidate,
                }

                def rollout(tcfg=tcfg, group=group, gi=gi, candidate=candidate):
                    row, samples, _ = tool_ppo_rollout.play_aligned_episode(
                        p,
                        rankdir,
                        tcfg,
                        game_id=group["game"],
                        seed=group["seed"],
                        label="group-" + str(gi) + "-candidate-" + str(candidate),
                        learn=True,
                    )
                    if row["status"] != "complete":
                        raise ValueError("candidate failed")
                    return row, samples

                result, _ = ctx.stage(
                    "group-" + str(gi) + "-wave-" + str(wave), rollout
                )
                row, samples = result
                eligible = set(row["eligible_sample_ids"])
                tokens = sum(s.tokens.numel() for s in samples if s.id in eligible)
                if not tokens and not long and not hybrid:
                    raise ValueError("candidate has no executed sampled tokens")
                task_score = (
                    lifecycle.group_score(
                        row,
                        rankdir / ("group-" + str(gi) + "-candidate-" + str(candidate)),
                        cfg,
                    )
                    if long or hybrid
                    else row["score"]
                )
                if long:
                    row["grpo_outcome_score"] = task_score
                    row["grpo_metric"] = cfg.get("reward_metrics", {}).get(
                        group["game"], "normalized_native_best"
                    )
                    dump(
                        rankdir
                        / ("group-" + str(gi) + "-candidate-" + str(candidate))
                        / "episode.json",
                        row,
                    )
                outcome = task_score - (
                    cfg["startup_failure_penalty"]
                    if row["first_playing_observation_s"] is None
                    else 0
                )
                utility = outcome - min(cfg["max_cost_penalty"], row["call_cost_total"])
                local_rows.append(
                    {
                        "candidate": candidate,
                        "game": group["game"],
                        "seed": group["seed"],
                        "outcome": outcome,
                        "utility": utility,
                        "score": row["score"],
                        "calls": len(samples),
                        "eligible_tokens": tokens,
                        "initial_fingerprint": row["initial_fingerprint"],
                        **({"delta_ppo": row["delta_ppo"]} if hybrid else {}),
                    }
                )
                delta = (
                    json.loads(
                        (
                            rankdir
                            / ("group-" + str(gi) + "-candidate-" + str(candidate))
                            / "delta-credit.json"
                        ).read_text()
                    )
                    if hybrid
                    else None
                )
                episodes.append((candidate, samples, eligible, tokens, delta))
                local_samples.extend(samples)
            gathered = [r for part in ctx.gather(local_rows) for r in part]
            gathered.sort(key=lambda r: r["candidate"])
            if len(gathered) != 4 or any(
                r["game"] != group["game"] or r["seed"] != group["seed"]
                for r in gathered
            ):
                raise ValueError("mixed candidate group")
            matched = all(
                r["initial_fingerprint"] == gathered[0]["initial_fingerprint"]
                for r in gathered
            )
            p.verify_grounding()
            p.reference.verify()
            ctx.same("still-on-policy", parameter_digest(p.model))
            if p.version != group_version or parameter_digest(p.model) != group_digest:
                raise ValueError("weights changed while sampling candidates")
            relative = group_advantages(
                [r["outcome"] for r in gathered], [r["utility"] for r in gathered]
            )
            status("group_update", training_active=True, group=gi, game=group["game"])
            if (long or hybrid) and any(r["eligible_tokens"] == 0 for r in gathered):
                update = {
                    "updated": False,
                    "reason": "no eligible sampled tokens in a candidate",
                }
            elif not matched:
                update = {
                    "updated": False,
                    "reason": "initial public states differ; group quarantined",
                }
            elif hybrid and any(not r["delta_ppo"]["valid"] for r in gathered):
                update = {
                    "updated": False,
                    "reason": "delta reward integrity; entire group quarantined",
                }
            elif not relative["informative"] and not (
                hybrid and any(r["delta_ppo"]["nonzero_returns"] for r in gathered)
            ):
                update = {
                    "updated": False,
                    "reason": "equal task outcomes; cost-only preference skipped",
                }
            else:
                returns = []
                weights = []
                for candidate, samples, eligible, tokens, delta in episodes:
                    advantage = relative["advantages"][candidate]
                    per_call = (
                        delta_targets(
                            delta,
                            [r["outcome"] for r in gathered],
                            candidate,
                            cfg["delta_ppo"],
                        )
                        if hybrid
                        else None
                    )
                    returns.extend(
                        (per_call[str(s.id)] if hybrid else advantage)
                        if s.id in eligible
                        else None
                        for s in samples
                    )
                    weights.extend(
                        1 / (4 * tokens) if s.id in eligible else 0 for s in samples
                    )
                update = update_group_policy(
                    p,
                    local_samples,
                    returns,
                    ctx,
                    lr=cfg["lr"],
                    cfg=cfg["kl"],
                    ppo=cfg["ppo"],
                    sample_weights=weights,
                )
                if hybrid:
                    update.update(
                        algorithm="hybrid-action-delta-PPO",
                        advantage_estimator="standardized global LOO + owned-interval local units - bounded own cost; no value head"
                        if cfg.get("local_delta") is not None
                        else "global leave-one-out outcome + execution-anchored MC delta return - bounded own cost; no value head",
                        local_reward_config=cfg.get("local_delta"),
                        reward_config=cfg["delta_ppo"],
                    )
            ctx.same("post-group-policy", parameter_digest(p.model))
            ctx.same("post-group-Adam", optimizer_digest(p.optimizer))
            p.verify_grounding()
            p.reference.verify()
            report = {
                "attempt": args.attempt,
                "group": gi,
                "game": group["game"],
                "seed": group["seed"],
                "same_initial_public_state": matched,
                "candidates": gathered,
                "relative": relative,
                "update": update,
            }
            dump(rankdir / ("group-" + str(gi) + ".json"), report)
            if rank == 0:
                append(run / "groups.jsonl", report)
            p.samples.clear()
            p.calls = []
            if long or cfg.get("local_delta") is not None:
                entry = (
                    {
                        "path": str(
                            (rankdir / ("group-" + str(gi) + ".json")).relative_to(run)
                        ),
                        "sha256": sha(rankdir / ("group-" + str(gi) + ".json")),
                    }
                    if rank == 0
                    else None
                )
                progress.setdefault("reports", []).append(ctx.broadcast(entry))
                progress["next_group"] = gi + 1
                if update.get("updated"):
                    progress["updates"] += 1
                    progress["consecutive_quarantines"] = 0
                elif "probability mismatch" in str(update.get("reason", "")):
                    progress["consecutive_quarantines"] += 1
            checkpoint("group-" + str(gi), gi + 1)
            if (
                long
                and progress["updates"] - progress["last_eval_updates"]
                >= long["eval_every_updates"]
            ):
                label = (
                    "validation-u" + str(progress["updates"]) + "-a" + str(args.attempt)
                )
                rows = evaluate(label)
                if rank == 0:
                    score = lifecycle.validation_score(rows, cfg["train_games"])
                    best = json.loads((run / "best.json").read_text())
                    if score > best["validation_score"]:
                        dump(
                            run / "best.json",
                            {
                                "checkpoint": str(last_saved.relative_to(ROOT)),
                                "validation_score": score,
                                "updates": progress["updates"],
                                "evaluation": label,
                            },
                        )
                progress["last_eval_updates"] = progress["updates"]

        if long:
            if reason is None:
                reason = (
                    lifecycle.stop_reason(cfg, run, progress, started)
                    or "attempt_limit"
                )
            checkpoint("final", progress["next_group"])
            if reason not in {"stop_requested", "disk_reserve"}:
                evaluate("after-a" + str(args.attempt))
                final_path = last_saved
                ctx.stage("test-load-parent", lambda: p.restore(ROOT / cfg["parent"]))
                evaluate(
                    "test-parent-a" + str(args.attempt),
                    long["test_seeds"],
                    long["test_sampling_seed"],
                )
                ctx.stage("test-load-final", lambda: p.restore(final_path))
                evaluate(
                    "test-final-a" + str(args.attempt),
                    long["test_seeds"],
                    long["test_sampling_seed"],
                )
        else:
            checkpoint(
                "final",
                progress["next_group"]
                if cfg.get("local_delta") is not None
                else len(cfg["groups"]),
            )
            evaluate("after")
        p.reference.verify()
        p.verify_grounding()
        if long:
            ctx.stage(
                "long-final-summary",
                lambda: (
                    lifecycle.write_summary(run, progress, args.attempt, reason)
                    if rank == 0
                    else None
                ),
            )
        status(
            "complete",
            status="complete",
            training_active=False,
            stop_reason=reason,
            policy_version=p.version,
            weights_changed=parameter_digest(p.model)
            != (
                json.loads((ROOT / cfg["parent"] / "policy.json").read_text())[
                    "trainable_sha256"
                ]
                if long
                else initial
            ),
            wall_s=time.time() - started,
        )
    except BaseException as exc:
        status("failed", status="failed", training_active=False, error=repr(exc))
        raise
    finally:
        if lock:
            lock.close()
        ctx.close()


if __name__ == "__main__":
    main()
