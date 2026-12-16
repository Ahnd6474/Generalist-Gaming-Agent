"""Synchronous token PPO-Clip with MC/role-EMA advantages and fixed-reference penalty.

The moving rollout policy controls clipping/early stopping. Policy71 is only a
regularizer; its accumulated KL never rejects an update. No value head or GAE.
"""

from __future__ import annotations

import math
import random
from collections import Counter
from pathlib import Path

from .joint_kl import (
    KLStats,
    PolicyParityError,
    ReferenceCache,
    categorical_kl,
    cpu_copy,
)
from .joint_policy import parameter_digest


def validate_ppo(cfg):
    if not isinstance(cfg, dict):
        raise TypeError("PPO configuration required")
    for key in ["clip_ratio", "target_kl", "advantage_epsilon"]:
        if not math.isfinite(cfg[key]) or cfg[key] <= 0:
            raise ValueError("invalid PPO " + key)
    if cfg["clip_ratio"] >= 1:
        raise ValueError("PPO clip ratio must be below one")
    for key, limit in [("epochs", 8), ("minibatch_calls_per_rank", 256)]:
        if type(cfg[key]) is not int or not 1 <= cfg[key] <= limit:
            raise ValueError("invalid PPO " + key)
    if type(cfg["normalize_advantages"]) is not bool:
        raise ValueError("invalid advantage normalization")
    return cfg


def clipped_loss(logps, old_logps, advantage, denominator, epsilon):
    """Token-level PPO surrogate; both advantage signs use the same minimum."""
    import torch

    log_ratio = logps - old_logps
    ratio = log_ratio.exp()
    if not torch.isfinite(ratio).all():
        raise ValueError("nonfinite PPO ratio")
    objective = torch.minimum(
        ratio * advantage,
        ratio.clamp(1 - epsilon, 1 + epsilon) * advantage,
    )
    return -objective.sum() / denominator, ratio


def cache_at(cache, index, torch):
    value = cache.entries[index]
    return (
        torch.load(value, map_location="cpu", weights_only=True)
        if isinstance(value, Path)
        else value
    )


def update_ppo(
    policy,
    samples,
    returns,
    ctx,
    *,
    lr,
    cfg,
    ppo,
    objective="reinforce",
    teacher_mask=None,
    max_grad_norm=1.0,
):
    """One rollout batch, multiple synchronous minibatch steps, one policy version."""
    torch = policy.torch
    supervised = objective == "supervised"
    mask = list(teacher_mask) if teacher_mask is not None else [True] * len(samples)
    version, baselines = policy.version, dict(policy.baselines)
    before = parameter_digest(policy.model)
    params = [p for p in policy.model.parameters() if p.requires_grad]
    old_cache = ReferenceCache(cfg.get("cache_memory_mib", 2048))
    ref_cache = ReferenceCache(cfg.get("cache_memory_mib", 2048))
    old_logps = []
    snapshot = None
    started = False

    def validate():
        validate_ppo(ppo)
        if objective not in {"reinforce", "supervised"} or not 0 < lr <= 0.001:
            raise ValueError("invalid objective or learning rate")
        if (
            cfg.get("mode") != "penalty_only"
            or not math.isfinite(cfg["beta"])
            or cfg["beta"] <= 0
        ):
            raise ValueError(
                "PPO requires a positive reference penalty, without reference hard cap"
            )
        if len(samples) != len(returns) or len(mask) != len(samples):
            raise ValueError("sample/return/mask length mismatch")
        if any(type(v) is not bool for v in mask):
            raise ValueError("invalid teacher mask")
        for s, ret in zip(samples, returns):
            if s.version != version:
                raise ValueError("stale rollout policy version")
            if s.tokens.numel() < 1:
                raise ValueError("empty sampled output")
            if supervised and ret is not None:
                raise ValueError("supervised targets are not game rewards")
            if ret is not None and not math.isfinite(ret):
                raise ValueError("nonfinite return")
        policy.reference.verify()
        return len(samples)

    def restore():
        if snapshot is not None:
            weights, optimizer, rng = snapshot
            with torch.no_grad():
                for p, value in zip(params, weights):
                    p.copy_(value.to(p.device))
            policy.optimizer.load_state_dict(cpu_copy(optimizer))
            torch.set_rng_state(rng[0])
            torch.cuda.set_rng_state_all(rng[1])
        policy.version, policy.baselines = version, dict(baselines)
        policy.reference.activate_default()

    def prepare():
        ref_stats = KLStats()
        parity = []
        policy.model.eval()
        with torch.no_grad():
            for s in samples:
                ref = policy.reference.distribution(s)
                # Match the teacher-forced training path (including checkpointing).
                # Immediately detach: the old policy stays fixed through all epochs.
                with torch.enable_grad():
                    old = policy.log_distribution(s, training=True).detach()
                logps = old.gather(-1, s.tokens.to(old.device)[:, None]).squeeze(-1)
                if not supervised:
                    if s.old_logps is None or s.old_logps.shape != logps.shape:
                        raise ValueError("rollout log probability shape mismatch")
                    if not torch.isfinite(s.old_logps).all():
                        raise ValueError("nonfinite rollout log probabilities")
                    delta = (logps.cpu() - s.old_logps).abs()
                    mean, maximum = float(delta.mean()), float(delta.max())
                    parity.append({"mean": mean, "max": maximum})
                    if mean > 0.15 or maximum > 1:
                        raise PolicyParityError(s.id, mean, maximum)
                # Freeze a teacher-forced old distribution after parity validation.
                # This avoids treating cached/full-forward BF16 noise as policy change.
                old_logps.append(logps.detach().cpu().clone())
                old_cache.append(old)
                ref_cache.append(ref)
                ref_stats.add(s.role, categorical_kl(old, ref.to(old.device)))
                del ref, old, logps
        return ref_stats, parity

    policy.optimizer.zero_grad(set_to_none=True)
    try:
        count, _ = ctx.stage("PPO-validate-rollouts", validate)
        ctx.same(
            "PPO-initial-state",
            {
                "weights": before,
                "version": version,
                "baselines": baselines,
                "lr": lr,
                "ppo": ppo,
                "reference": cfg,
            },
        )
        counts = ctx.gather(count)
        chosen = [
            i
            for i, ret in enumerate(returns)
            if (mask[i] if supervised else ret is not None)
        ]
        selected_counts = ctx.gather(len(chosen))
        if not sum(selected_counts):
            return {
                "updated": False,
                "reason": "no measured reward interval",
                "world_size": ctx.world_size,
                "policy_version": version,
            }

        prepared, errors = ctx.stage(
            "PPO-freeze-rollout-policy", prepare, allow_parity=True
        )
        if errors:
            ctx.same("PPO-quarantine-weights", parameter_digest(policy.model))
            return {
                "updated": False,
                "reason": "probability mismatch; entire parallel batch quarantined",
                "details": errors,
                "world_size": ctx.world_size,
                "policy_version": version,
                "weights_before": before,
                "weights_after": before,
                "weights_changed": False,
            }
        ref_before = ctx.kl_stats(prepared[0])
        raw = (
            [returns[i] - baselines.get(samples[i].role, 0) for i in chosen]
            if not supervised
            else []
        )
        summaries = ctx.gather(
            {"n": len(raw), "sum": sum(raw), "square": sum(v * v for v in raw)}
        )
        n = sum(v["n"] for v in summaries)
        mean = sum(v["sum"] for v in summaries) / n if n else 0.0
        variance = (
            max(0.0, sum(v["square"] for v in summaries) / n - mean * mean)
            if n
            else 0.0
        )
        std = math.sqrt(variance)
        # A single/constant-return batch keeps its signal instead of normalizing to zero.
        whiten = (
            not supervised
            and ppo["normalize_advantages"]
            and std > ppo["advantage_epsilon"]
        )
        advantages = (
            {
                i: (
                    (returns[i] - baselines.get(samples[i].role, 0) - mean) / std
                    if whiten
                    else returns[i] - baselines.get(samples[i].role, 0)
                )
                for i in chosen
            }
            if not supervised
            else {}
        )
        snapshot, _ = ctx.stage(
            "PPO-snapshot",
            lambda: (
                [p.detach().cpu().clone() for p in params],
                cpu_copy(policy.optimizer.state_dict()),
                (torch.get_rng_state(), torch.cuda.get_rng_state_all()),
            ),
        )
        steps = []
        early_stop = None
        epochs_done = 0
        epochs = 1 if supervised else ppo["epochs"]
        batch_size = ppo["minibatch_calls_per_rank"]
        for epoch in range(epochs):
            order = list(range(len(samples)))
            random.Random(version * 1009 + epoch * 101 + ctx.rank).shuffle(order)
            mini_count = max((v + batch_size - 1) // batch_size for v in counts)
            for mini in range(mini_count):
                ids = order[mini * batch_size : (mini + 1) * batch_size]
                denominators = ctx.gather(
                    {
                        "policy": sum(
                            samples[i].tokens.numel() for i in ids if i in chosen
                        ),
                        "prefix": sum(samples[i].tokens.numel() for i in ids),
                    }
                )
                pg_den = sum(v["policy"] for v in denominators)
                kl_den = sum(v["prefix"] for v in denominators)
                if not kl_den:
                    continue
                policy.optimizer.zero_grad(set_to_none=True)

                def backward(
                    ids=ids, pg_den=pg_den, kl_den=kl_den, epoch=epoch, mini=mini
                ):
                    old_stats, ref_stats = KLStats(), KLStats()
                    pg_sum = penalty_sum = 0.0
                    clipped = measured = 0
                    for i in ids:
                        s = samples[i]
                        logd = policy.log_distribution(s, training=True)
                        logps = logd.gather(
                            -1, s.tokens.to(logd.device)[:, None]
                        ).squeeze(-1)
                        old = cache_at(old_cache, i, torch).to(logd.device)
                        ref = cache_at(ref_cache, i, torch).to(logd.device)
                        old_stats.add(s.role, categorical_kl(old, logd))
                        ref_values = categorical_kl(logd, ref)
                        ref_stats.add(s.role, ref_values)
                        if i in chosen and pg_den:
                            if supervised:
                                pg = -logps.sum() / pg_den
                            else:
                                pg, ratio = clipped_loss(
                                    logps,
                                    old_logps[i].to(logps.device),
                                    advantages[i],
                                    pg_den,
                                    ppo["clip_ratio"],
                                )
                                clipped += int(
                                    (
                                        (ratio < 1 - ppo["clip_ratio"])
                                        | (ratio > 1 + ppo["clip_ratio"])
                                    ).sum()
                                )
                                measured += ratio.numel()
                        else:
                            pg = logps.sum() * 0
                        penalty = cfg["beta"] * ref_values.sum() / kl_den
                        loss = pg + penalty
                        if not torch.isfinite(loss):
                            raise ValueError("nonfinite PPO loss")
                        loss.backward()
                        pg_sum += float(pg.detach())
                        penalty_sum += float(penalty.detach())
                        print(
                            "PPO_BACKWARD",
                            ctx.rank,
                            epoch,
                            mini,
                            s.id,
                            s.role,
                            flush=True,
                        )
                        del logd, logps, old, ref, ref_values, pg, penalty, loss
                    return old_stats, ref_stats, pg_sum, penalty_sum, clipped, measured

                local, _ = ctx.stage("PPO-minibatch-backward", backward)
                old_stats = ctx.kl_stats(local[0])
                ref_stats = ctx.kl_stats(local[1])
                # Early stop retains already completed steps. No policy71 hard rejection.
                if old_stats["mean"] > ppo["target_kl"]:
                    early_stop = {
                        "epoch": epoch,
                        "minibatch": mini,
                        "reason": "old_policy_target_kl",
                        "old_kl": old_stats,
                    }
                    policy.optimizer.zero_grad(set_to_none=True)
                    break
                ctx.gradients(params)
                norm, _ = ctx.stage(
                    "PPO-gradient-clip",
                    lambda: (
                        float(
                            torch.nn.utils.clip_grad_norm_(
                                params, max_grad_norm, error_if_nonfinite=True
                            )
                        )
                        if ctx.rank == 0
                        else None
                    ),
                )
                norm = ctx.broadcast(norm)
                ctx.broadcast_gradients(params)
                if norm <= 0:
                    continue
                started = True

                def step():
                    for group in policy.optimizer.param_groups:
                        group["lr"] = lr
                    policy.optimizer.step()
                    if any(not torch.isfinite(p).all() for p in params):
                        raise ValueError("nonfinite PPO weights")

                ctx.stage("PPO-optimizer-step", step)
                ctx.same("PPO-step-weights", parameter_digest(policy.model))
                losses = ctx.gather(local[2:])
                metrics = {
                    "epoch": epoch,
                    "minibatch": mini,
                    "grad_norm": norm,
                    "policy_loss": sum(x[0] for x in losses),
                    "kl_penalty_loss": sum(x[1] for x in losses),
                    "clip_fraction": sum(x[2] for x in losses)
                    / max(1, sum(x[3] for x in losses)),
                    "old_policy_kl_before_step": old_stats,
                    "reference_kl_before_step": ref_stats,
                }
                steps.append(metrics)
                print(
                    "PPO_STEP",
                    ctx.rank,
                    epoch,
                    mini,
                    "old_kl",
                    old_stats["mean"],
                    "clip_fraction",
                    metrics["clip_fraction"],
                    flush=True,
                )
            if early_stop:
                break
            epochs_done += 1

        def measure():
            old_stats, ref_stats = KLStats(), KLStats()
            policy.model.eval()
            with torch.no_grad():
                for i, s in enumerate(samples):
                    logd = policy.log_distribution(s, training=False)
                    old_stats.add(
                        s.role,
                        categorical_kl(
                            cache_at(old_cache, i, torch).to(logd.device), logd
                        ),
                    )
                    ref_stats.add(
                        s.role,
                        categorical_kl(
                            logd, cache_at(ref_cache, i, torch).to(logd.device)
                        ),
                    )
                    del logd
            policy.reference.verify()
            return old_stats, ref_stats

        measured, _ = ctx.stage("PPO-final-KL-diagnostics", measure)
        old_after, ref_after = ctx.kl_stats(measured[0]), ctx.kl_stats(measured[1])
        roles = Counter()
        return_sums, return_counts = Counter(), Counter()
        payload = {
            "roles": dict(Counter(s.role for s in samples)),
            "returns": [(samples[i].role, returns[i]) for i in chosen]
            if not supervised
            else [],
        }
        for item in ctx.gather(payload):
            roles.update(item["roles"])
            for role, ret in item["returns"]:
                return_sums[role] += ret
                return_counts[role] += 1
        if steps:
            policy.version += 1
            if not supervised:
                for role, number in return_counts.items():
                    policy.baselines[role] = (
                        0.9 * baselines.get(role, 0) + 0.1 * return_sums[role] / number
                    )
        after = ctx.same("PPO-committed-weights", parameter_digest(policy.model))
        ctx.same("PPO-committed-baselines", policy.baselines)
        common = {
            "algorithm": "synchronous-token-PPO-Clip-MC-role-EMA"
            if not supervised
            else "synchronous-auxiliary-CE-reference-penalty",
            "objective": "ppo" if not supervised else "supervised",
            "world_size": ctx.world_size,
            "gradient_reduction": "SUM",
            "normalization": "global response tokens per minibatch; call-weighted global advantage normalization",
            "old_policy_version": version,
            "policy_version": policy.version,
            "samples_per_rank": counts,
            "samples": sum(counts),
            "roles": dict(roles),
            "reward_samples": sum(selected_counts) if not supervised else 0,
            "supervised_samples": sum(selected_counts) if supervised else 0,
            "response_tokens": old_after["tokens"],
            "optimizer_steps": len(steps),
            "epochs_completed": epochs_done,
            "ppo_clip_ratio": ppo["clip_ratio"],
            "target_kl": ppo["target_kl"],
            "early_stop": early_stop,
            "minibatches": steps,
            "advantage_estimator": "Monte-Carlo return minus frozen role EMA; no value head/GAE",
            "advantage_normalized": whiten,
            "advantage_mean": mean,
            "advantage_std": std,
            "kl_after": old_after,
            "kl_direction": "old_rollout_policy||current",
            "kl_scope": "observed response prefixes; target is early stopping, not a hard post-step bound",
            "reference_kl_before": ref_before,
            "reference_kl_after": ref_after,
            "kl_beta": cfg["beta"],
            "reference": policy.stats["kl_reference"],
            "reference_unchanged": True,
            "reference_hard_cap": False,
            "learning_rate": lr,
            "weights_before": before,
            "weights_after": after,
            "weights_changed": after != before,
            "baseline_before": baselines,
            "baseline_after": dict(policy.baselines),
            "grad_norm": steps[-1]["grad_norm"] if steps else 0.0,
            "loss": sum(x["policy_loss"] + x["kl_penalty_loss"] for x in steps)
            / len(steps)
            if steps
            else None,
            "clip_fraction": sum(x["clip_fraction"] for x in steps) / len(steps)
            if steps
            else 0.0,
            "updated": bool(steps),
            "reason": None if steps else "no optimizer step",
        }
        return common
    except BaseException:
        if started:
            restore()
        raise
    finally:
        policy.optimizer.zero_grad(set_to_none=True)
        policy.reference.activate_default()
        policy.model.eval()
        old_cache.close()
        ref_cache.close()
