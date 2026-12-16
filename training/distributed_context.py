"""Synchronous replicated-policy collectives with CPU error consensus."""

from __future__ import annotations

import datetime
import hashlib
import json
from collections import Counter


class ParallelStageError(RuntimeError):
    def __init__(self, stage, errors):
        super().__init__(f"parallel stage {stage} failed: {errors}")
        self.stage, self.errors = stage, errors


class DistributedContext:
    def __init__(
        self,
        rank,
        world_size,
        *,
        gradient_backend="nccl",
        timeout_s=1800,
        init_method=None,
    ):
        import torch
        import torch.distributed as dist

        self.torch, self.dist = torch, dist
        self.rank, self.world_size = rank, world_size
        dist.init_process_group(
            "gloo",
            init_method=init_method or "env://",
            rank=rank,
            world_size=world_size,
            timeout=datetime.timedelta(seconds=timeout_s),
        )
        self.gradient_group = (
            dist.new_group(
                backend=gradient_backend, timeout=datetime.timedelta(seconds=timeout_s)
            )
            if gradient_backend != "gloo"
            else None
        )
        self.gradient_backend = gradient_backend

    def gather(self, value):
        values = [None] * self.world_size
        self.dist.all_gather_object(values, value)
        return values

    def broadcast(self, value):
        values = [value if self.rank == 0 else None]
        self.dist.broadcast_object_list(values, src=0)
        return values[0]

    def stage(self, name, fn, *, allow_parity=False):
        value, error = None, None
        try:
            value = fn()
        except Exception as exc:  # noqa: BLE001 -- synchronize all rank-local failures
            error = {
                "rank": self.rank,
                "type": type(exc).__name__,
                "message": str(exc),
                "detail": getattr(exc, "detail", None),
            }
        errors = [x for x in self.gather(error) if x]
        if errors and not (
            allow_parity and all(x["type"] == "PolicyParityError" for x in errors)
        ):
            raise ParallelStageError(name, errors)
        return value, errors

    def same(self, name, value):
        values = self.gather(value)
        if any(x != values[0] for x in values):
            raise ParallelStageError(
                name, [{"rank": i, "value": x} for i, x in enumerate(values)]
            )
        return values[0]

    def gradients(self, params):
        torch = self.torch
        # Preserve the parameter dtype; SUM because local losses already use
        # the denominator of all ranks, with no extra world-size division.
        groups = {}
        for p in params:
            groups.setdefault(str(p.dtype), []).append(p)
        for dtype in sorted(groups):
            group = groups[dtype]
            flat = torch.cat(
                [
                    (
                        p.grad.detach() if p.grad is not None else torch.zeros_like(p)
                    ).reshape(-1)
                    for p in group
                ]
            )
            self.dist.all_reduce(
                flat, op=self.dist.ReduceOp.SUM, group=self.gradient_group
            )
            offset = 0
            for p in group:
                n = p.numel()
                if p.grad is None:
                    p.grad = torch.empty_like(p)
                p.grad.copy_(flat[offset : offset + n].view_as(p))
                offset += n

    def broadcast_gradients(self, params):
        torch = self.torch
        groups = {}
        for p in params:
            groups.setdefault(str(p.dtype), []).append(p)
        for dtype in sorted(groups):
            group = groups[dtype]
            flat = torch.cat([p.grad.detach().reshape(-1) for p in group])
            self.dist.broadcast(flat, src=0, group=self.gradient_group)
            offset = 0
            for p in group:
                n = p.numel()
                p.grad.copy_(flat[offset : offset + n].view_as(p))
                offset += n

    def kl_stats(self, local):
        payload = {
            "sums": dict(local.sums),
            "counts": dict(local.counts),
            "max_token": local.max_token,
        }
        gathered = self.gather(payload)
        sums, counts = Counter(), Counter()
        ranks = []
        for i, value in enumerate(gathered):
            sums.update(value["sums"])
            counts.update(value["counts"])
            n = sum(value["counts"].values())
            means = {r: value["sums"][r] / c for r, c in value["counts"].items()}
            ranks.append(
                {
                    "rank": i,
                    "mean": sum(value["sums"].values()) / n if n else 0.0,
                    "by_role": means,
                    "tokens": n,
                }
            )
        n = sum(counts.values())
        means = {r: sums[r] / c for r, c in counts.items()}
        return {
            "mean": sum(sums.values()) / n if n else 0.0,
            "by_role": means,
            "max_role_mean": max(means.values(), default=0.0),
            "max_rank_role_mean": max(
                (v for x in ranks for v in x["by_role"].values()), default=0.0
            ),
            "max_token": max(x["max_token"] for x in gathered),
            "tokens": n,
            "by_rank": ranks,
        }

    def close(self):
        self.dist.destroy_process_group()


def optimizer_digest(optimizer):
    """Full state fingerprint, including Adam moments, steps and hyperparameters."""
    import torch

    h = hashlib.sha256()

    def visit(value):
        if isinstance(value, torch.Tensor):
            v = value.detach().cpu().contiguous()
            h.update(str(v.dtype).encode())
            h.update(str(tuple(v.shape)).encode())
            h.update(v.reshape(-1).view(torch.uint8).numpy().tobytes())
        elif isinstance(value, dict):
            for k in sorted(value, key=str):
                h.update(str(k).encode())
                visit(value[k])
        elif isinstance(value, (list, tuple)):
            for v in value:
                visit(v)
        else:
            h.update(json.dumps(value, sort_keys=True).encode())

    visit(optimizer.state_dict())
    return h.hexdigest()


def within_parallel_target(stats, target):
    return (
        max(stats["mean"], stats["max_role_mean"], stats["max_rank_role_mean"])
        <= target
    )
