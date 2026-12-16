"""Replay a saved real GRPO group on two GPUs. Never publishes a policy."""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import defaultdict
from pathlib import Path

from . import ROOT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--variants", default="baseline,balanced")
    ap.add_argument("--memory-fraction", type=float, default=0.60)
    args = ap.parse_args()
    rank = int(os.environ["LOCAL_RANK"])
    devices = os.environ.get("CUDA_VISIBLE_DEVICES", "0,1").split(",")
    os.environ["CUDA_VISIBLE_DEVICES"] = devices[rank]
    import torch

    from . import tool_grpo_update as core
    from .distributed_context import DistributedContext
    from .graph_workflow import dump
    from .joint_kl import FrozenReference, cpu_copy
    from .joint_policy import Sample, parameter_digest
    from .tool_grpo_fast import update_execution, update_group_policy_fast
    from .tool_ppo_policy import PPOToolPolicy

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(args.memory_fraction)
    ctx = DistributedContext(rank, 2, gradient_backend="nccl", timeout_s=1800)
    lock = None
    if rank == 0:
        import fcntl

        lock = (ROOT / ".tools/tool-grpo-v1/active.lock").open("a+")
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    cfg = json.loads((ROOT / "config/tool_grpo_v1.json").read_text())
    group = [
        json.loads(x)
        for x in (ROOT / "runs/tool-grpo-v2/groups.jsonl").read_text().splitlines()
    ][2]
    try:
        p = PPOToolPolicy(
            ROOT / ".tools/models/Qwen3.5-4B",
            temperature=0.6,
            rank=8,
            max_pixels=65536,
            point_pixels=262144,
        )
        p.restore(ROOT / cfg["parent"])
        p.configure_grounding(ROOT / cfg["grounding"])
        p.reference = FrozenReference(
            p, ROOT / cfg["kl"]["reference_checkpoint"], cfg["kl"]
        )
        params = [v for v in p.model.parameters() if v.requires_grad]
        saved = [v.detach().cpu().clone() for v in params]
        p.optimizer = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=0)
        initial_opt = cpu_copy(p.optimizer.state_dict())
        initial_rng = torch.get_rng_state(), torch.cuda.get_rng_state_all()
        version = p.version
        samples, returns, weights = [], [], []
        for candidate in [rank, rank + 2]:
            folder = (
                ROOT / f"runs/tool-grpo-v2/rank-{rank}/group-2-candidate-{candidate}"
            )
            ep = json.loads((folder / "episode.json").read_text())
            eligible = set(ep["eligible_sample_ids"])
            payload = torch.load(
                folder / "rollout.pt", weights_only=True, map_location="cpu"
            )
            rows = payload["samples"]
            denominator = sum(s["tokens"].numel() for s in rows if s["id"] in eligible)
            for s in rows:
                samples.append(
                    Sample(
                        s["id"],
                        version,
                        s["role"],
                        s["inputs"],
                        s["tokens"],
                        s["behavior_logps"],
                    )
                )
                returns.append(
                    group["relative"]["advantages"][candidate]
                    if s["id"] in eligible
                    else None
                )
                weights.append(1 / (4 * denominator) if s["id"] in eligible else 0)
        dump(
            out / f"inputs-rank{rank}.json",
            {
                "source": "tool-grpo-v2 group2 actual sampled tensors",
                "ids": [s.id for s in samples],
                "tokens": sum(s.tokens.numel() for s in samples),
                "max_prompt": max(s.inputs["input_ids"].shape[-1] for s in samples),
                "parent": cfg["parent"],
                "scope": "saved group replay, not new game evaluation",
            },
        )
        # Warm kernels, independent of measured trials.
        warm = p.log_distribution(samples[0], training=True)
        warm.gather(-1, samples[0].tokens.to(warm.device)[:, None]).mean().backward()
        del warm
        p.optimizer.zero_grad(set_to_none=True)
        original_forward = p.log_distribution
        original_backward = torch.Tensor.backward
        original_cache = core.ReferenceCache
        original_cache_at = core.cache_at
        original_stage = ctx.stage
        original_gradients = ctx.gradients
        results = []
        for variant in args.variants.split(","):
            if variant not in {"baseline", "balanced"}:
                raise ValueError(variant)
            if (out / f"{variant}-rank{rank}.json").exists():
                raise FileExistsError("new benchmark output required")
            with torch.no_grad():
                for v, s in zip(params, saved):
                    v.copy_(s.to(v.device))
            p.optimizer.load_state_dict(cpu_copy(initial_opt))
            p.version, p.baselines = version, {}
            torch.set_rng_state(initial_rng[0])
            torch.cuda.set_rng_state_all(initial_rng[1])
            timings, calls = defaultdict(float), defaultdict(int)
            cache_stats = {
                "bytes": 0,
                "disk_bytes": 0,
                "disk_entries": 0,
                "disk_reads": 0,
            }

            def timed(name, fn, *a, timings=timings, calls=calls, **kw):
                torch.cuda.synchronize()
                started = time.perf_counter()
                try:
                    return fn(*a, **kw)
                finally:
                    torch.cuda.synchronize()
                    timings[name] += time.perf_counter() - started
                    calls[name] += 1

            def forward(s, training=True):
                name = "forward_train" if training else "forward_eval"
                return timed(name, original_forward, s, training=training)

            def backward(tensor, *a, **kw):
                return timed("autograd_backward", original_backward, tensor, *a, **kw)

            class ProfileCache(original_cache):
                def append(self, value, cache_stats=cache_stats):
                    timed("cache_write", super().append, value)
                    size = value.numel() * value.element_size()
                    cache_stats["bytes"] += size
                    if isinstance(self.entries[-1], Path):
                        cache_stats["disk_bytes"] += size
                        cache_stats["disk_entries"] += 1

            def cache_at(cache, index, torch, cache_stats=cache_stats):
                if isinstance(cache.entries[index], Path):
                    cache_stats["disk_reads"] += 1
                return timed("cache_read", original_cache_at, cache, index, torch)

            def stage(name, fn, **kw):
                return timed("stage:" + name, original_stage, name, fn, **kw)

            gradient_no = [0]

            def gradients(ps, gradient_no=gradient_no, variant=variant):
                timed("gradient_allreduce", original_gradients, ps)
                # Store first full synchronized preclip gradient for equivalence.
                if gradient_no[0] == 0:
                    torch.save(
                        [v.grad.detach().cpu().clone() for v in ps],
                        out / f"{variant}-grad-rank{rank}.pt",
                    )
                gradient_no[0] += 1

            p.log_distribution = forward
            torch.Tensor.backward = backward
            core.ReferenceCache, core.cache_at = ProfileCache, cache_at
            ctx.stage, ctx.gradients = stage, gradients
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            ctx.same("start-variant", variant)
            started = time.perf_counter()
            dump(
                out / f"status-rank{rank}.json",
                {"variant": variant, "status": "running", "pid": os.getpid()},
            )
            try:
                if variant == "balanced":
                    report = update_group_policy_fast(
                        p,
                        samples,
                        returns,
                        ctx,
                        lr=cfg["lr"],
                        cfg=cfg["kl"],
                        ppo=cfg["ppo"],
                        sample_weights=weights,
                    )
                else:
                    with update_execution(
                        p, cache_memory_mib=512, checkpointing=True
                    ) as override:
                        report = core.update_group_policy(
                            p,
                            samples,
                            returns,
                            ctx,
                            lr=cfg["lr"],
                            cfg={**cfg["kl"], **override},
                            ppo=cfg["ppo"],
                            sample_weights=weights,
                        )
                torch.cuda.synchronize()
                wall = time.perf_counter() - started
                assert report["updated"], report
                assert p.model.is_gradient_checkpointing
                torch.save(
                    [v.detach().cpu().clone() for v in params],
                    out / f"{variant}-weights-rank{rank}.pt",
                )
                torch.save(
                    cpu_copy(p.optimizer.state_dict()),
                    out / f"{variant}-optimizer-rank{rank}.pt",
                )
                row = {
                    "variant": variant,
                    "rank": rank,
                    "wall_s": wall,
                    "peak_allocated_mib": torch.cuda.max_memory_allocated() / 1024**2,
                    "peak_reserved_mib": torch.cuda.max_memory_reserved() / 1024**2,
                    "timings_s": dict(timings),
                    "calls": dict(calls),
                    "cache": cache_stats,
                    "report": report,
                    "execution_stats": p.grpo_execution_stats,
                    "final_digest": parameter_digest(p.model),
                }
                dump(out / f"{variant}-rank{rank}.json", row)
                results.append(row)
                dump(
                    out / f"status-rank{rank}.json",
                    {"variant": variant, "status": "complete"},
                )
            finally:
                p.log_distribution = original_forward
                torch.Tensor.backward = original_backward
                core.ReferenceCache, core.cache_at = original_cache, original_cache_at
                ctx.stage, ctx.gradients = original_stage, original_gradients
        parts = ctx.gather(results)
        if rank == 0:
            dump(out / "summary.json", {"status": "complete", "ranks": parts})
    except BaseException as exc:
        dump(out / f"failure-rank{rank}.json", {"error": repr(exc)})
        raise
    finally:
        if lock:
            lock.close()
        ctx.close()


if __name__ == "__main__":
    main()
