"""Verify same-input GRPO speed comparison; scheduler changes minibatch grouping."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from training import ROOT


def tensor_difference(left, right):
    import torch

    if len(left) != len(right):
        raise ValueError("tensor count mismatch")
    err = base = dot = other = maximum = 0.0
    exact = True
    for a, b in zip(left, right):
        if a.shape != b.shape or a.dtype != b.dtype:
            raise ValueError("shape/dtype mismatch")
        exact = exact and torch.equal(a, b)
        af, bf = a.double(), b.double()
        delta = af - bf
        err += float((delta * delta).sum())
        base += float((af * af).sum())
        other += float((bf * bf).sum())
        dot += float((af * bf).sum())
        maximum = max(maximum, float(delta.abs().max()))
    return {
        "bitwise_equal": exact,
        "max_abs": maximum,
        "relative_l2": math.sqrt(err / max(base, 1e-300)),
        "cosine": dot / math.sqrt(max(base * other, 1e-300)),
    }


def equal_tree(a, b):
    import torch

    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and torch.equal(a, b)
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(equal_tree(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(equal_tree(x, y) for x, y in zip(a, b))
    return a == b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    out = args.out.resolve()
    if not out.is_relative_to(ROOT / ".tools"):
        raise ValueError("benchmark output must be in .tools")
    import torch

    rows = {
        v: [json.loads((out / f"{v}-rank{r}.json").read_text()) for r in [0, 1]]
        for v in ["baseline", "balanced"]
    }
    a, b = rows["baseline"][0]["report"], rows["balanced"][0]["report"]
    keys = [
        "weights_before",
        "samples",
        "response_tokens",
        "reward_samples",
        "roles",
        "optimizer_steps",
        "epochs_completed",
        "learning_rate",
        "kl_beta",
        "ppo_clip_ratio",
        "target_kl",
        "normalization",
        "reference",
    ]
    for key in keys:
        if a[key] != b[key]:
            raise ValueError("training invariant changed: " + key)
    if not all(
        row["report"]["reference_unchanged"] for part in rows.values() for row in part
    ):
        raise ValueError("reference changed")
    execution = b["execution"]
    identities = [
        (v["source_rank"], v["source_index"])
        for part in execution["assignment"]
        for v in part
    ]
    expected = [(r, i) for r, n in enumerate(a["samples_per_rank"]) for i in range(n)]
    if sorted(identities) != expected:
        raise ValueError("input dropped or duplicated")
    for kind in ["weights", "optimizer"]:
        tensors = [
            torch.load(
                out / f"balanced-{kind}-rank{r}.pt",
                weights_only=True,
                map_location="cpu",
            )
            for r in [0, 1]
        ]
        if not equal_tree(*tensors):
            raise ValueError("rank state drift: " + kind)
    base = max(x["wall_s"] for x in rows["baseline"])
    fast = max(x["wall_s"] for x in rows["balanced"])
    result = {
        "status": "complete",
        "scope": "one complete saved Memory G4 group, 72 responses; two GPUs; no model loading, game rollouts or checkpoint saving timed",
        "baseline_wall_s": base,
        "optimized_wall_s": fast,
        "speedup": base / fast,
        "time_reduction_percent": 100 * (1 - fast / base),
        "same_input_multiset": True,
        "same_hyperparameters": True,
        "same_response_tokens": a["response_tokens"],
        "same_optimizer_steps": a["optimizer_steps"],
        "rank_weights_and_adam_equal": True,
        "minibatch_grouping_changed": True,
        "gradient_validation": "FP64 CPU full-batch two-rank/serial equivalence; per-minibatch real-model gradients differ because grouping changes",
        "execution": execution,
        "old_kl_before": a["kl_after"]["mean"],
        "old_kl_after": b["kl_after"]["mean"],
        "reference_unchanged": True,
        "variants": rows,
    }
    (out / "comparison.json").write_text(json.dumps(result, indent=2))
    print(
        json.dumps(
            {k: v for k, v in result.items() if k not in {"variants", "execution"}},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
