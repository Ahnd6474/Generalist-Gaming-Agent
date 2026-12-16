"""Token-normalized all-reduce joint RL/CE with globally atomic KL acceptance."""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict

from .distributed_context import within_parallel_target
from .joint_kl import (
    KLStats,
    PolicyParityError,
    ReferenceCache,
    categorical_kl,
    cpu_copy,
    validate_kl,
)
from .joint_policy import parameter_digest, policy_loss


def update_distributed(
    policy,
    samples,
    returns,
    ctx,
    *,
    lr,
    cfg,
    objective="reinforce",
    teacher_mask=None,
    max_grad_norm=1.0,
):
    cfg = validate_kl(cfg)
    torch = policy.torch
    supervised = objective == "supervised"
    mask = list(teacher_mask) if teacher_mask is not None else [True] * len(samples)
    original_version = policy.version
    frozen_baseline = dict(policy.baselines)
    params = [p for p in policy.model.parameters() if p.requires_grad]
    before = parameter_digest(policy.model)
    cached = ReferenceCache(cfg.get("cache_memory_mib", 2048))
    weights_snapshot = optimizer_snapshot = rng_snapshot = None
    candidate_started = False

    def validate_local():
        if objective not in {"reinforce", "supervised"} or not 0 < lr <= 0.001:
            raise ValueError("invalid distributed objective or learning rate")
        if len(samples) != len(returns) or len(mask) != len(samples):
            raise ValueError("sample/return/mask length mismatch")
        if any(type(x) is not bool for x in mask):
            raise ValueError("invalid teacher mask")
        if any(s.version != policy.version for s in samples):
            raise ValueError("stale rollout policy version")
        if supervised and any(x is not None for x in returns):
            raise ValueError("supervised targets are not game rewards")
        if any(s.tokens.numel() < 1 for s in samples):
            raise ValueError("empty output")
        if not supervised and any(
            x is not None and not math.isfinite(x) for x in returns
        ):
            raise ValueError("nonfinite return")
        policy.reference.verify()
        selected = [
            s
            for i, (s, r) in enumerate(zip(samples, returns))
            if (mask[i] if supervised else r is not None)
        ]
        return {
            "samples": len(samples),
            "selected": len(selected),
            "policy_tokens": sum(s.tokens.numel() for s in selected),
            "kl_tokens": sum(s.tokens.numel() for s in samples),
        }

    def rollback():
        if weights_snapshot is not None:
            with torch.no_grad():
                for p, v in zip(params, weights_snapshot):
                    p.copy_(v.to(p.device))
            policy.optimizer.load_state_dict(cpu_copy(optimizer_snapshot))
            torch.set_rng_state(rng_snapshot[0])
            torch.cuda.set_rng_state_all(rng_snapshot[1])
        policy.version = original_version
        policy.baselines = dict(frozen_baseline)
        policy.reference.activate_default()

    policy.optimizer.zero_grad(set_to_none=True)
    try:
        header, _ = ctx.stage("validate-rollouts", validate_local)
        ctx.same(
            "initial-learning-state",
            {
                "version": policy.version,
                "weights": before,
                "baselines": frozen_baseline,
                "lr": lr,
            },
        )
        headers = ctx.gather(header)
        policy_denominator = sum(x["policy_tokens"] for x in headers)
        kl_denominator = sum(x["kl_tokens"] for x in headers)
        if not policy_denominator:
            return {
                "updated": False,
                "reason": "no measured reward interval",
                "world_size": ctx.world_size,
                "policy_version": policy.version,
            }
        local = {
            "pre": KLStats(),
            "roles": Counter(),
            "norms": defaultdict(list),
            "return_sums": Counter(),
            "return_counts": Counter(),
            "pg": 0.0,
            "penalty": 0.0,
            "parity": [],
        }

        def backward():
            for i, (sample, reward_return) in enumerate(zip(samples, returns)):
                reference = policy.reference.distribution(sample)
                cached.append(reference)
                logd = policy.log_distribution(sample, training=True)
                logps = logd.gather(-1, sample.tokens.to(logd.device)[:, None]).squeeze(
                    -1
                )
                if not supervised:
                    delta = (logps.detach().cpu() - sample.old_logps).abs()
                    mean, maximum = float(delta.mean()), float(delta.max())
                    local["parity"].append({"mean": mean, "max": maximum})
                    if mean > 0.15 or maximum > 1:
                        raise PolicyParityError(sample.id, mean, maximum)
                values = categorical_kl(logd, reference)
                local["pre"].add(sample.role, values)
                if supervised:
                    pg = (
                        -logps.sum() / policy_denominator
                        if mask[i]
                        else logps.sum() * 0
                    )
                else:
                    pg = (
                        policy_loss(
                            logps,
                            reward_return - frozen_baseline.get(sample.role, 0),
                            policy_denominator,
                        )
                        if reward_return is not None
                        else logps.sum() * 0
                    )
                penalty = cfg["beta"] * values.sum() / kl_denominator
                loss = pg + penalty
                if not torch.isfinite(loss):
                    raise ValueError("nonfinite regularized loss")
                norms = []
                hooks = [
                    p.register_hook(
                        lambda g, norms=norms: norms.append(g.detach().float().norm())
                    )
                    for p in params
                ]
                try:
                    loss.backward()
                    norm = float(torch.stack(norms).norm()) if norms else 0.0
                finally:
                    for hook in hooks:
                        hook.remove()
                local["roles"][sample.role] += 1
                local["norms"][sample.role].append(norm)
                if reward_return is not None and not supervised:
                    local["return_sums"][sample.role] += reward_return
                    local["return_counts"][sample.role] += 1
                local["pg"] += float(pg.detach())
                local["penalty"] += float(penalty.detach())
                print(
                    "PARALLEL_BACKWARD",
                    ctx.rank,
                    sample.id,
                    sample.role,
                    sample.tokens.numel(),
                    "gradient_norm",
                    norm,
                    flush=True,
                )
                del reference, logd, logps, values, pg, penalty, loss

        _, errors = ctx.stage("local-backward", backward, allow_parity=True)
        if errors:
            ctx.same("quarantine-weights", parameter_digest(policy.model))
            if parameter_digest(policy.model) != before:
                raise ValueError("quarantined batch changed weights")
            return {
                "updated": False,
                "reason": "probability mismatch; entire parallel batch quarantined",
                "details": errors,
                "world_size": ctx.world_size,
                "policy_version": policy.version,
                "weights_before": before,
                "weights_after": before,
                "weights_changed": False,
            }
        pre = ctx.kl_stats(local["pre"])
        # No per-sample collectives: unequal episode lengths and missing roles are valid.
        ctx.gradients(params)

        def clip():
            if ctx.rank == 0:
                return float(
                    torch.nn.utils.clip_grad_norm_(
                        params, max_grad_norm, error_if_nonfinite=True
                    )
                )
            return None

        grad_norm, _ = ctx.stage("global-gradient-clip", clip)
        grad_norm = ctx.broadcast(grad_norm)
        ctx.broadcast_gradients(params)
        if grad_norm <= 0:
            return {
                "updated": False,
                "reason": "zero policy gradient",
                "kl_before": pre,
                "world_size": ctx.world_size,
            }

        def snapshot():
            return (
                [p.detach().cpu().clone() for p in params],
                cpu_copy(policy.optimizer.state_dict()),
                (torch.get_rng_state(), torch.cuda.get_rng_state_all()),
            )

        backup, _ = ctx.stage("snapshot-update", snapshot)
        weights_snapshot, optimizer_snapshot, rng_snapshot = backup
        stats = None
        attempts = []
        accepted = False
        for attempt in range(cfg["max_backtracks"] + 1):
            if attempt:
                ctx.stage("rollback-for-backoff", rollback)
            effective_lr = lr * cfg["backoff"] ** attempt
            candidate_started = True

            def propose(effective_lr=effective_lr):
                for group in policy.optimizer.param_groups:
                    group["lr"] = effective_lr
                policy.optimizer.step()
                if any(not torch.isfinite(p).all() for p in params):
                    raise ValueError("nonfinite proposed policy weights")

            ctx.stage("optimizer-proposal", propose)

            def measure():
                result = KLStats()
                policy.model.eval()
                with torch.no_grad():
                    for sample, ref in zip(samples, cached):
                        logd = policy.log_distribution(sample, training=False)
                        values = categorical_kl(logd, ref.to(logd.device))
                        result.add(sample.role, values)
                        del logd, values
                policy.reference.verify()
                return result

            post, _ = ctx.stage("post-update-KL", measure)
            stats = ctx.kl_stats(post)
            ctx.same("candidate-weights", parameter_digest(policy.model))
            attempts.append(
                {"attempt": attempt, "learning_rate": effective_lr, "kl": stats}
            )
            print(
                "PARALLEL_KL_PROPOSAL", ctx.rank, json.dumps(attempts[-1]), flush=True
            )
            if within_parallel_target(stats, cfg["target_kl"]):
                accepted = True
                break
        payload = {k: dict(local[k]) for k in ["roles", "return_sums", "return_counts"]}
        payload.update(
            pg=local["pg"],
            penalty=local["penalty"],
            norms=dict(local["norms"]),
            parity=local["parity"],
        )
        all_local = ctx.gather(payload)
        roles, return_sums, return_counts = Counter(), Counter(), Counter()
        norms = defaultdict(list)
        for x in all_local:
            roles.update(x["roles"])
            return_sums.update(x["return_sums"])
            return_counts.update(x["return_counts"])
            for role, values in x["norms"].items():
                norms[role].extend(values)
        common = {
            "algorithm": "synchronous-all-reduce-CE-fixed-reference-KL"
            if supervised
            else "synchronous-all-reduce-REINFORCE-role-EMA-fixed-reference-KL",
            "objective": objective,
            "world_size": ctx.world_size,
            "gradient_reduction": "SUM",
            "normalization": "global measured/teacher response tokens; global KL prefix tokens",
            "samples_per_rank": [x["samples"] for x in headers],
            "policy_response_tokens": policy_denominator,
            "response_tokens": kl_denominator,
            "kl_before": pre,
            "kl_attempts": attempts,
            "kl_beta": cfg["beta"],
            "target_kl": cfg["target_kl"],
            "kl_direction": "current||fixed-policy71",
            "kl_scope": "Global and every rank/role mean over observed response-token prefixes",
            "reference": policy.stats["kl_reference"],
            "reference_unchanged": True,
            "roles": dict(roles),
            "weights_before": before,
        }
        if not accepted:
            ctx.stage("rejected-global-proposal-rollback", rollback)
            after = ctx.same("rollback-weights", parameter_digest(policy.model))
            if after != before:
                raise ValueError("global rollback did not restore weights")
            return {
                **common,
                "updated": False,
                "reason": "target KL exceeded; parallel proposal rolled back",
                "policy_version": policy.version,
                "weights_after": after,
                "weights_changed": False,
                "rollback_verified": True,
            }
        policy.version += 1
        if not supervised:
            for role, n in return_counts.items():
                policy.baselines[role] = (
                    0.9 * frozen_baseline.get(role, 0) + 0.1 * return_sums[role] / n
                )
        after = ctx.same("committed-policy-weights", parameter_digest(policy.model))
        ctx.same("committed-role-baselines", policy.baselines)
        pg = sum(x["pg"] for x in all_local)
        penalty = sum(x["penalty"] for x in all_local)
        return {
            **common,
            "updated": True,
            "policy_version": policy.version,
            "samples": sum(x["samples"] for x in headers),
            "reward_samples": 0 if supervised else sum(x["selected"] for x in headers),
            "supervised_samples": sum(x["selected"] for x in headers)
            if supervised
            else 0,
            "per_call_gradient_norms": dict(norms),
            "rank_probability_parity": [x["parity"] for x in all_local],
            "loss": pg + penalty,
            "policy_loss": pg,
            "kl_penalty_loss": penalty,
            "grad_norm": grad_norm,
            "kl_after": stats,
            "backtracks": len(attempts) - 1,
            "learning_rate": effective_lr,
            "baseline_before": frozen_baseline,
            "baseline_after": dict(policy.baselines),
            "weights_after": after,
            "weights_changed": after != before,
        }
    except BaseException:
        if candidate_started:
            rollback()
        raise
    finally:
        policy.optimizer.zero_grad(set_to_none=True)
        policy.reference.activate_default()
        policy.model.eval()
        cached.close()
