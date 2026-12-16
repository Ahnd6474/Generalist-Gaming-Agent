"""Frozen-reference categorical KL and transactional constrained policy updates.

KL is exact over vocabulary, averaged over generated-token prefix positions in
the current rollout, not a global guarantee over all possible game states.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import tempfile
from collections import Counter
from pathlib import Path

from . import ROOT
from .joint_policy import parameter_digest, policy_loss


def validate_kl(cfg):
    if not math.isfinite(cfg["beta"]) or cfg["beta"] <= 0:
        raise ValueError("positive finite KL beta required")
    if not math.isfinite(cfg["target_kl"]) or cfg["target_kl"] <= 0:
        raise ValueError("positive finite target KL required")
    if type(cfg["max_backtracks"]) is not int or not 0 <= cfg["max_backtracks"] <= 8:
        raise ValueError("invalid KL backtracking count")
    if not 0 < cfg["backoff"] < 1:
        raise ValueError("invalid KL backoff")
    if cfg.get("reference_policy_version", 71) != 71:
        raise ValueError("reference must remain policy71")
    if (
        type(cfg.get("cache_memory_mib", 2048)) is not int
        or not 1 <= cfg.get("cache_memory_mib", 2048) <= 4096
    ):
        raise ValueError("invalid reference cache memory budget")
    return cfg


def categorical_kl(logp, logq):
    """Forward KL(current || reference), per generated-token position."""
    if logp.shape != logq.shape:
        raise ValueError("KL distributions have different shapes")
    return (logp.exp() * (logp - logq)).sum(-1)


def cpu_copy(value):
    import torch

    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: cpu_copy(v) for k, v in value.items()}
    if isinstance(value, list):
        return [cpu_copy(v) for v in value]
    if isinstance(value, tuple):
        return tuple(cpu_copy(v) for v in value)
    return copy.deepcopy(value)


class FrozenReference:
    """Two adapters share the same frozen NF4 base; only default is optimized."""

    name = "reference71"

    def __init__(self, policy, checkpoint, expected, *, allow_resolution_change=False):
        self.policy = policy
        self.checkpoint = Path(checkpoint).resolve()
        metadata = json.loads((self.checkpoint / "policy.json").read_text())
        adapter = self.checkpoint / "adapter/adapter_model.safetensors"
        with adapter.open("rb") as f:
            file_sha = hashlib.file_digest(f, "sha256").hexdigest()
        if (
            metadata["policy_version"] != 71
            or metadata["trainable_sha256"] != expected["trainable_sha256"]
            or file_sha != expected["adapter_file_sha256"]
        ):
            raise ValueError("frozen reference must be the pinned policy71")
        for key in ["rank", "temperature", "max_pixels"]:
            if key == "max_pixels" and allow_resolution_change:
                continue
            if metadata[key] != policy.stats[key]:
                raise ValueError("reference hyperparameter mismatch: " + key)
        self.trainable_names = {
            n for n, p in policy.model.named_parameters() if p.requires_grad
        }
        before = parameter_digest(policy.model)
        rng = policy.torch.get_rng_state()
        cuda_rng = policy.torch.cuda.get_rng_state_all()
        try:
            policy.model.load_adapter(
                self.checkpoint / "adapter", adapter_name=self.name, is_trainable=False
            )
        finally:
            self.activate_default()
            policy.torch.set_rng_state(rng)
            policy.torch.cuda.set_rng_state_all(cuda_rng)
        self.expected_digest = metadata["trainable_sha256"]
        self.verify()
        if parameter_digest(policy.model) != before:
            raise ValueError("loading reference changed the learning adapter")
        trainable_ids = {id(p) for p in policy.model.parameters() if p.requires_grad}
        optimizer_ids = {
            id(p) for g in policy.optimizer.param_groups for p in g["params"]
        }
        if trainable_ids != optimizer_ids:
            raise ValueError("optimizer must contain only the learning adapter")
        policy.stats["kl_reference"] = {
            "checkpoint": str(self.checkpoint),
            "policy_version": 71,
            "trainable_sha256": self.expected_digest,
            "adapter_file_sha256": file_sha,
            "frozen": True,
            "reference_training_max_pixels": metadata["max_pixels"],
            "current_input_max_pixels": policy.stats["max_pixels"],
            "resolution_change_explicit": allow_resolution_change,
        }

    def activate_default(self):
        model = self.policy.model
        model.set_adapter("default")
        for n, p in model.named_parameters():
            p.requires_grad_(n in self.trainable_names)
        model.eval()

    def distribution(self, sample):
        policy = self.policy
        try:
            policy.model.set_adapter(self.name)
            for p in policy.model.parameters():
                p.requires_grad_(False)
            with policy.torch.no_grad():
                return policy.log_distribution(sample, training=False).detach()
        finally:
            self.activate_default()

    def verify(self):
        digest = hashlib.sha256()
        count = 0
        for n, p in self.policy.model.named_parameters():
            if f".{self.name}." in n:
                if p.requires_grad or p.grad is not None:
                    raise ValueError("reference parameters became trainable")
                digest.update(n.replace(f".{self.name}.", ".default.").encode())
                digest.update(p.detach().float().cpu().numpy().tobytes())
                count += p.numel()
        if count == 0 or digest.hexdigest() != self.expected_digest:
            raise ValueError("frozen policy71 reference digest mismatch")
        return {
            "trainable_sha256": digest.hexdigest(),
            "parameters": count,
            "frozen": True,
        }


class ReferenceCache:
    """Bound RAM usage; excess exact FP32 distributions spill to project .tools."""

    def __init__(self, memory_mib=2048):
        self.limit = memory_mib * 1024**2
        self.used = 0
        self.entries = []
        self.temp = None

    def append(self, value):
        import torch

        value = value.detach().cpu()
        size = value.numel() * value.element_size()
        if self.used + size <= self.limit:
            self.entries.append(value)
            self.used += size
        else:
            if self.temp is None:
                (ROOT / ".tools").mkdir(exist_ok=True)
                self.temp = tempfile.TemporaryDirectory(
                    prefix="joint-kl-cache-", dir=ROOT / ".tools"
                )
            path = Path(self.temp.name) / f"{len(self.entries)}.pt"
            torch.save(value, path)
            self.entries.append(path)

    def __iter__(self):
        import torch

        for value in self.entries:
            yield (
                torch.load(value, map_location="cpu", weights_only=True)
                if isinstance(value, Path)
                else value
            )

    def close(self):
        self.entries.clear()
        if self.temp is not None:
            self.temp.cleanup()


class KLStats:
    def __init__(self):
        self.sums = Counter()
        self.counts = Counter()
        self.max_token = 0.0

    def add(self, role, values):
        import torch

        if not torch.isfinite(values).all():
            raise ValueError("nonfinite categorical KL")
        # Tiny negative roundoff at identical BF16 policies is not negative KL.
        values = values.detach().clamp_min(0)
        self.sums[role] += float(values.sum())
        self.counts[role] += values.numel()
        self.max_token = max(self.max_token, float(values.max()))

    def result(self):
        means = {r: self.sums[r] / n for r, n in self.counts.items()}
        mean = sum(self.sums.values()) / sum(self.counts.values())
        return {
            "mean": mean,
            "by_role": means,
            "max_role_mean": max(means.values()),
            "max_token": self.max_token,
            "tokens": sum(self.counts.values()),
        }


def within_target(stats, target):
    return max(stats["mean"], stats["max_role_mean"]) <= target


class PolicyParityError(ValueError):
    def __init__(self, sample_id, mean, maximum):
        super().__init__("sampling/recomputation probability mismatch")
        self.detail = {
            "sample_id": sample_id,
            "mean_abs_logp_error": mean,
            "max_abs_logp_error": maximum,
        }


def update_policy_kl(
    policy,
    samples,
    returns,
    *,
    lr,
    cfg,
    max_grad_norm=1.0,
    objective="reinforce",
    teacher_mask=None,
):
    """One REINFORCE+exact-KL proposal, rollback/backoff if measured KL is too large."""
    cfg = validate_kl(cfg)
    torch = policy.torch
    if len(samples) != len(returns):
        raise ValueError("sample/return length mismatch")
    if any(s.version != policy.version for s in samples):
        raise ValueError("stale rollout policy version")
    if objective not in {"reinforce", "supervised"}:
        raise ValueError("unknown KL objective")
    supervised = objective == "supervised"
    if supervised and any(r is not None for r in returns):
        raise ValueError("supervised targets must not be represented as game rewards")
    mask = list(teacher_mask) if teacher_mask is not None else [True] * len(samples)
    if len(mask) != len(samples) or any(type(x) is not bool for x in mask):
        raise ValueError("invalid supervised target mask")
    selected = [
        (s, r)
        for i, (s, r) in enumerate(zip(samples, returns))
        if (mask[i] if supervised else r is not None)
    ]
    if not selected:
        return {"updated": False, "reason": "no measured reward interval"}
    if (
        not supervised and any(not math.isfinite(r) for _, r in selected)
    ) or not 0 < lr <= 0.001:
        raise ValueError("invalid return or learning rate")
    if any(s.tokens.numel() < 1 for s in samples):
        raise ValueError("empty sampled output")
    policy.reference.verify()
    before = parameter_digest(policy.model)
    params = [p for p in policy.model.parameters() if p.requires_grad]
    frozen_baseline = dict(policy.baselines)
    policy_denominator = sum(s.tokens.numel() for s, _ in selected)
    kl_denominator = sum(s.tokens.numel() for s in samples)
    role_returns = {}
    role_norms = {}
    roles = Counter()
    parity = []
    cached_reference = ReferenceCache(cfg.get("cache_memory_mib", 2048))
    original_version = policy.version
    pre = KLStats()
    policy_losses, kl_losses = [], []
    weights_snapshot = None
    optimizer_snapshot = None
    rng_snapshot = None
    accepted = False
    candidate_started = False
    attempts = []
    policy.optimizer.zero_grad(set_to_none=True)

    def rollback():
        if weights_snapshot is not None:
            with torch.no_grad():
                for p, saved in zip(params, weights_snapshot):
                    p.copy_(saved.to(p.device))
            policy.optimizer.load_state_dict(cpu_copy(optimizer_snapshot))
            torch.set_rng_state(rng_snapshot[0])
            torch.cuda.set_rng_state_all(rng_snapshot[1])
        policy.version = original_version
        policy.baselines = dict(frozen_baseline)
        policy.reference.activate_default()

    try:
        for sample_index, (sample, reward_return) in enumerate(zip(samples, returns)):
            reference = policy.reference.distribution(sample)
            cached_reference.append(reference.cpu())
            logd = policy.log_distribution(sample, training=True)
            tokens = sample.tokens.to(logd.device)
            logps = logd.gather(-1, tokens[:, None]).squeeze(-1)
            if not supervised:
                delta = (logps.detach().cpu() - sample.old_logps).abs()
                parity.append({"mean": float(delta.mean()), "max": float(delta.max())})
                if float(delta.mean()) > 0.15 or float(delta.max()) > 1:
                    raise PolicyParityError(
                        sample.id, float(delta.mean()), float(delta.max())
                    )
            values = categorical_kl(logd, reference)
            pre.add(sample.role, values)
            if supervised:
                pg = (
                    -logps.sum() / policy_denominator
                    if mask[sample_index]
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
                for h in hooks:
                    h.remove()
            role_norms.setdefault(sample.role, []).append(norm)
            roles[sample.role] += 1
            if reward_return is not None and not supervised:
                role_returns.setdefault(sample.role, []).append(reward_return)
            policy_losses.append(float(pg.detach()))
            kl_losses.append(float(penalty.detach()))
            print(
                "JOINT_KL_BACKWARD",
                sample.id,
                sample.role,
                sample.tokens.numel(),
                "gradient_norm",
                norm,
                "reference_kl",
                float(values.detach().mean()),
                flush=True,
            )
            del logd, logps, reference, values, pg, penalty, loss
        grad_norm = float(
            torch.nn.utils.clip_grad_norm_(
                params, max_grad_norm, error_if_nonfinite=True
            )
        )
        if grad_norm <= 0:
            return {
                "updated": False,
                "reason": "zero policy gradient",
                "kl_before": pre.result(),
            }
        weights_snapshot = [p.detach().cpu().clone() for p in params]
        optimizer_snapshot = cpu_copy(policy.optimizer.state_dict())
        rng_snapshot = (torch.get_rng_state(), torch.cuda.get_rng_state_all())
        for attempt in range(cfg["max_backtracks"] + 1):
            if attempt:
                rollback()
            effective_lr = lr * cfg["backoff"] ** attempt
            for group in policy.optimizer.param_groups:
                group["lr"] = effective_lr
            candidate_started = True
            policy.optimizer.step()
            if any(not torch.isfinite(p).all() for p in params):
                raise ValueError("nonfinite proposed policy weights")
            post = KLStats()
            policy.model.eval()
            with torch.no_grad():
                for sample, reference_cpu in zip(samples, cached_reference):
                    logd = policy.log_distribution(sample, training=False)
                    values = categorical_kl(logd, reference_cpu.to(logd.device))
                    post.add(sample.role, values)
                    del logd, values
            stats = post.result()
            attempts.append(
                {"attempt": attempt, "learning_rate": effective_lr, "kl": stats}
            )
            print("JOINT_KL_PROPOSAL", json.dumps(attempts[-1]), flush=True)
            policy.reference.verify()
            if within_target(stats, cfg["target_kl"]):
                accepted = True
                break
        common = {
            "algorithm": "teacher-cross-entropy-fixed-reference-KL"
            if supervised
            else "on-policy-token-REINFORCE-role-EMA-fixed-reference-KL",
            "objective": objective,
            "kl_beta": cfg["beta"],
            "target_kl": cfg["target_kl"],
            "kl_direction": "current||fixed-policy71",
            "kl_scope": "Full-vocabulary mean over observed rollout response-token prefixes; overall and each role.",
            "kl_before": pre.result(),
            "kl_attempts": attempts,
            "reference": policy.stats["kl_reference"],
            "reference_unchanged": True,
            "weights_before": before,
            "roles": dict(roles),
        }
        if not accepted:
            rollback()
            after = parameter_digest(policy.model)
            if after != before:
                raise ValueError("KL rollback did not restore policy")
            return {
                **common,
                "updated": False,
                "reason": "target KL exceeded; proposal rolled back",
                "policy_version": policy.version,
                "weights_after": after,
                "weights_changed": False,
                "rollback_verified": True,
            }
        policy.version += 1
        for role, values in role_returns.items():
            policy.baselines[role] = 0.9 * frozen_baseline.get(role, 0) + 0.1 * sum(
                values
            ) / len(values)
        after = parameter_digest(policy.model)
        return {
            **common,
            "updated": True,
            "policy_version": policy.version,
            "samples": len(samples),
            "reward_samples": 0 if supervised else len(selected),
            "supervised_samples": len(selected) if supervised else 0,
            "response_tokens": kl_denominator,
            "policy_response_tokens": policy_denominator,
            "per_call_gradient_norms": role_norms,
            "loss": sum(policy_losses) + sum(kl_losses),
            "policy_loss": sum(policy_losses),
            "kl_penalty_loss": sum(kl_losses),
            "grad_norm": grad_norm,
            "baseline_before": frozen_baseline,
            "baseline_after": dict(policy.baselines),
            "probability_parity": parity,
            "kl_after": attempts[-1]["kl"],
            "learning_rate": effective_lr,
            "backtracks": len(attempts) - 1,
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
        cached_reference.close()


def guarded_policy_update(policy, samples, returns, *, lr, cfg):
    """Reject a whole numerically mismatched rollout, without weakening parity checks."""
    before = parameter_digest(policy.model)
    version = policy.version
    baselines = dict(policy.baselines)
    try:
        return update_policy_kl(policy, samples, returns, lr=lr, cfg=cfg)
    except PolicyParityError as exc:
        if (
            parameter_digest(policy.model) != before
            or policy.version != version
            or policy.baselines != baselines
        ):
            raise ValueError("parity rejection changed the learning state") from exc
        policy.reference.verify()
        return {
            "updated": False,
            "reason": "probability mismatch; entire rollout quarantined",
            "detail": exc.detail,
            "policy_version": policy.version,
            "weights_before": before,
            "weights_after": before,
            "weights_changed": False,
        }
