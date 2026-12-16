"""CPU verification of the completed main-action/coordinate SFT and real-game ablation."""

import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from safetensors.torch import load_file

from scripts.summarize_behavior_ab import read_rows
from scripts.summarize_main_point_sft import extras
from training.point_head import PointHead, pack_features, state_digest


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def finite(value):
    if isinstance(value, torch.Tensor):
        return bool(torch.isfinite(value).all())
    if isinstance(value, dict):
        return all(finite(x) for x in value.values())
    if isinstance(value, (list, tuple)):
        return all(finite(x) for x in value)
    return not isinstance(value, float) or math.isfinite(value)


def verify(root):
    protocol = json.loads((root / "protocol.json").read_text())
    status = json.loads((root / "run-state.json").read_text())
    assert status["status"] == "complete" and status["returncodes"] == [0, 0]
    assert all(x == [0, 0] for x in status["stage_returncodes"].values())
    assert all(sha(ROOT / n) == v for n, v in protocol["source_sha256"].items())
    dataset = ROOT / protocol["dataset"]
    assert sha(dataset / "manifest.json") == protocol["dataset_manifest_sha256"]
    assert (
        sha(ROOT / protocol["parent"] / "adapter/adapter_model.safetensors")
        == protocol["parent_adapter_sha256"]
    )
    ref = protocol["kl"]
    assert (
        sha(ROOT / ref["reference_checkpoint"] / "adapter/adapter_model.safetensors")
        == ref["adapter_file_sha256"]
    )
    train = root / "train"
    final = train / "final"
    meta = json.loads((final / "policy.json").read_text())
    point = json.loads((final / "point_head.json").read_text())
    state = json.loads((train / "progress.json").read_text())
    assert (
        state["status"] == "complete"
        and state["ce_steps"] == protocol["ce_steps"]
        and state["head_steps"] == protocol["head_steps"]
    )
    ce = read_rows(train / "ce-updates.jsonl")
    head_updates = read_rows(train / "point-updates.jsonl")
    assert (
        len(ce) == protocol["ce_steps"] and len(head_updates) == protocol["head_steps"]
    )
    chain = protocol["parent_weights_sha256"]
    for item in ce:
        assert (
            item["updated"]
            and item["weights_changed"]
            and item["weights_before"] == chain
        )
        assert item["reference_unchanged"] and item["reward_samples"] == 0
        assert item["baseline_before"] == item["baseline_after"]
        chain = item["weights_after"]
    assert chain == meta["trainable_sha256"] == point["trunk_sha256"]
    ce_meta = json.loads((train / "after-main-ce/policy.json").read_text())
    assert ce_meta["trainable_sha256"] == chain
    assert ce_meta["policy_version"] + 1 == meta["policy_version"]
    final_tensors = load_file(final / "adapter/adapter_model.safetensors")
    ce_tensors = load_file(train / "after-main-ce/adapter/adapter_model.safetensors")
    assert final_tensors.keys() == ce_tensors.keys()
    assert all(torch.equal(final_tensors[k], ce_tensors[k]) for k in final_tensors)
    learner = torch.load(final / "learner.pt", map_location="cpu", weights_only=True)
    parent = torch.load(
        ROOT / protocol["parent"] / "learner.pt", map_location="cpu", weights_only=True
    )
    assert finite(learner) and learner["baselines"] == parent["baselines"]
    steps = {float(v["step"]) for v in learner["optimizer"]["state"].values()}
    assert steps == {float(protocol["ce_steps"])}, steps
    assert finite(load_file(final / "adapter/adapter_model.safetensors"))
    assert point["trained"] and point["updates"] in range(
        100, protocol["head_steps"] + 1, 100
    )
    assert sha(final / "point_head.safetensors") == point["file_sha256"]
    module = PointHead(point["hidden_size"], point["width"])
    tensors = load_file(final / "point_head.safetensors")
    assert finite(tensors)
    module.load_state_dict(tensors)
    assert state_digest(module) == point["head_sha256"]
    optimizer = torch.load(
        final / "point_optimizer.pt", map_location="cpu", weights_only=True
    )
    assert finite(optimizer)
    head_steps = {float(v["step"]) for v in optimizer["state"].values()}
    assert head_steps == {float(point["updates"])}, head_steps
    validation = read_rows(train / "head-validation.jsonl")
    best = min(validation, key=lambda x: x["mse"])
    assert best["step"] == point["updates"]
    assert all(finite(x) for x in head_updates)
    cache = torch.load(
        train / "validation-features.pt", map_location="cpu", weights_only=True
    )
    assert cache["trunk_sha256"] == chain
    groups = {}
    squared = []
    module.eval()
    torch.set_num_threads(2)
    with torch.no_grad():
        for offset in range(0, len(cache["records"]), 8):
            batch = cache["records"][offset : offset + 8]
            xy, _ = module(*pack_features(batch, "cpu"))
            for uv, record in zip(xy.tolist(), batch):
                error = (
                    sum((a - b) ** 2 for a, b in zip(uv, record["target"].tolist())) / 2
                )
                squared.append(error)
                category = groups.setdefault(
                    record["kind"], {"cases": 0, "hits": 0, "squared_error_sum": 0.0}
                )
                category["cases"] += 1
                category["squared_error_sum"] += error
                box = record["box"]
                w, h = record["size"]
                if box:
                    category["hits"] += int(
                        box[0] <= uv[0] * (w - 1) <= box[2]
                        and box[1] <= uv[1] * (h - 1) <= box[3]
                    )
    cpu_mse = sum(squared) / len(squared)
    assert abs(cpu_mse - best["mse"]) < 1e-4
    for category in groups.values():
        category["mse"] = category.pop("squared_error_sum") / category["cases"]
    variants = {}
    for variant in ["before", "after-language", "after-head"]:
        folder = root / variant
        progress = json.loads((folder / "progress.json").read_text())
        evals = read_rows(folder / "evaluation.jsonl")
        assert (
            progress["status"] == "complete"
            and len(evals) == 10
            and len(progress["eval_done"]) == 10
        )
        expected = protocol["parent_weights_sha256"] if variant == "before" else chain
        for row in evals:
            assert (
                row["status"] == "complete"
                and not row["driver_error"]
                and row["trunk_sha256"] == expected
            )
            assert row["head_enabled"] == (variant == "after-head")
            if variant == "after-head":
                assert row["head_sha256"] == point["head_sha256"]
        used = sum(
            extras(folder / f"{r['game']}-{r['seed']}")["head_calls"] for r in evals
        )
        assert used > 0 if variant == "after-head" else used == 0
        variants[variant] = {
            "episodes": len(evals),
            "head_calls": used,
            "trunk_sha256": expected,
        }
    return {
        "status": "verified",
        "sources_and_parent_unchanged": True,
        "reference71_unchanged": True,
        "physical_policy_frozen_during_evaluation": True,
        "ce_steps": len(ce),
        "head_steps_executed": len(head_updates),
        "selected_head_step": point["updates"],
        "selected_head_validation": best,
        "head_validation_cpu_mse": cpu_mse,
        "head_validation_by_kind": groups,
        "fresh_ce_Adam_parameter_steps": sorted(steps),
        "head_Adam_parameter_steps": sorted(head_steps),
        "finite_trainable_weights_optimizers_rng": True,
        "game_ema_unchanged": True,
        "trunk_sha256": chain,
        "head_sha256": point["head_sha256"],
        "policy_version": meta["policy_version"],
        "main_optimizer_reset_for_new_SFT_objective": True,
        "MSE_updates": "point head on frozen post-CE Qwen features",
        "token_PPO_compatible": False,
        "variants": variants,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=ROOT / "runs/main-point-sft-v1")
    args = ap.parse_args()
    result = verify(args.root)
    (args.root / "completion-verification.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
