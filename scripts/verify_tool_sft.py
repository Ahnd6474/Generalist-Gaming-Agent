"""Verify actual tool-SFT artifacts, optimizer, data/source pins and paired games."""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
from pathlib import Path

from training import ROOT


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def finite(value):
    import math

    import torch

    if isinstance(value, torch.Tensor):
        return bool(torch.isfinite(value).all())
    if isinstance(value, float):
        return math.isfinite(value)
    if isinstance(value, dict):
        return all(finite(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return all(finite(v) for v in value)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, default=ROOT / "runs/tool-use-sft-v1")
    args = ap.parse_args()
    run = args.run
    import torch
    from safetensors.torch import load_file

    protocol = json.loads((run / "protocol.json").read_text())
    state = json.loads((run / "owner-state.json").read_text())
    if state["status"] != "complete":
        raise ValueError("experiment not finished")
    for rel, digest in protocol["source_sha256"].items():
        if sha(ROOT / rel) != digest:
            raise ValueError("executed source changed: " + rel)
    for pid in [state["pid"], *state["workers"].values()]:
        p = Path("/proc") / str(pid) / "cmdline"
        if p.exists() and p.read_bytes():
            raise ValueError("owned experiment process still alive")
    data = ROOT / ".tools/tool-use-data-v2"
    manifest = json.loads((data / "manifest.json").read_text())
    if sha(data / "manifest.json") != protocol["data_manifest_sha256"]:
        raise ValueError("SFT manifest changed")
    for rel, digest in manifest["files_sha256"].items():
        if sha(data / rel) != digest:
            raise ValueError("SFT data changed")
    preserved = json.loads((ROOT / ".tools/runtime-sft-v2/completion.json").read_text())
    for version, record in preserved["preserved_checkpoints"].items():
        if (
            sha(Path(record["path"]) / "adapter/adapter_model.safetensors")
            != record["adapter_file_sha256"]
        ):
            raise ValueError("prior model changed: " + version)
    parent = ROOT / protocol["parent_checkpoint"]
    if sha(parent / "point_head.safetensors") != preserved["head_file_sha256"]:
        raise ValueError("parent head changed")
    final = ROOT / protocol["candidate_checkpoint"]
    metadata = json.loads((final / "policy.json").read_text())
    updates = [
        json.loads(x) for x in (run / "train/updates.jsonl").read_text().splitlines()
    ]
    if len(updates) != 96 or [r["step"] for r in updates] != list(range(1, 97)):
        raise ValueError("missing SFT steps")
    if metadata["policy_version"] != 1176:
        raise ValueError("unexpected policy version")
    learner = torch.load(final / "learner.pt", map_location="cpu", weights_only=True)
    steps = {int(v["step"]) for v in learner["optimizer"]["state"].values()}
    if steps != {96}:
        raise ValueError("optimizer not96")
    weights = load_file(final / "adapter/adapter_model.safetensors")
    if not finite(weights) or not finite(learner):
        raise ValueError("nonfinite saved tensors")
    if sha(final / "adapter/adapter_model.safetensors") == sha(
        parent / "adapter/adapter_model.safetensors"
    ):
        raise ValueError("language unchanged")
    if not all(s["gradient_norm"] > 0 for r in updates for s in r["samples"]):
        raise ValueError("missing role gradient")
    frozen = json.loads((final / "frozen_grounding.json").read_text())
    if Path(frozen["checkpoint"]).resolve() != parent.resolve():
        raise ValueError("wrong frozen grounding parent")
    for rel, digest in frozen["pins"].items():
        if sha(rel) != digest:
            raise ValueError("frozen grounding changed")
    if not metadata["extra"]["fixed_input_grounding_features_unchanged"]:
        raise ValueError("no fixed-coordinate equivalence proof")
    comparison = json.loads((run / "comparison.json").read_text())
    if comparison["status"] != "complete" or comparison["cases_per_arm"] != 16:
        raise ValueError("incomplete game comparison")
    probes = {}
    for label in ["before", "after"]:
        d = json.loads((run / "train" / ("validation-" + label + ".json")).read_text())
        fields = {k: v for k, v in d.items() if k != "rows"}
        fields["continuation_exact"] = sum(
            r.get("exact", False)
            for r in d["rows"]
            if r["kind"]
            in [
                "vision_resume",
                "wait_resume",
                "effect_resume",
                "notes_resume",
                "notes_read_resume",
            ]
        )
        fields["continuation_cases"] = sum(
            r["kind"]
            in [
                "vision_resume",
                "wait_resume",
                "effect_resume",
                "notes_resume",
                "notes_read_resume",
            ]
            for r in d["rows"]
        )
        fields["recovery_exact"] = sum(
            r.get("exact", False) for r in d["rows"] if r["kind"].startswith("recover_")
        )
        fields["recovery_cases"] = sum(
            r["kind"].startswith("recover_") for r in d["rows"]
        )
        probes[label] = fields
    return_probes = {}
    for label in ["before", "after"]:
        d = json.loads((run / ("return-probe-" + label + ".json")).read_text())
        if d["status"] != "complete" or not d["weights_unchanged"]:
            raise ValueError("return reading probe incomplete")
        return_probes[label] = {k: v for k, v in d.items() if k != "rows"}
    draws = collections.Counter(
        (s["group"], s["kind"]) for r in updates for s in r["samples"]
    )
    report = {
        "status": "verified",
        "policy_version": 1176,
        "language_sha256": metadata["trainable_sha256"],
        "adapter_file_sha256": sha(final / "adapter/adapter_model.safetensors"),
        "optimizer_steps": sorted(steps),
        "saved_tensors_finite": True,
        "grounding1080_and_head_unchanged": True,
        "reference71_and_prior_models_unchanged": True,
        "source_and_dataset_pins_valid": True,
        "tool_probe": probes,
        "return_reading_probe": return_probes,
        "draws": {str(k): v for k, v in draws.items()},
        "roles": dict(
            collections.Counter(s["role"] for r in updates for s in r["samples"])
        ),
        "actual_game_cases": 32,
        "suites": comparison["suites"],
        "all_owned_workers_stopped": True,
        "ppo_training_active": json.loads(
            (ROOT / "runs/general-training-v1/run-state.json").read_text()
        )["training_active"],
        "default_promoted": False,
    }
    if report["ppo_training_active"]:
        raise ValueError("PPO unexpectedly active")
    path = ROOT / ".tools/tool-use-sft-v1/final-verification.json"
    path.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
