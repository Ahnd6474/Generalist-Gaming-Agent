"""Verify saved SFT, preserved ancestors, data/source pins and48 actual games."""

from __future__ import annotations

import collections
import json
from pathlib import Path

from scripts.verify_tool_sft import finite, sha
from training import ROOT
from training.object_tracking_eval import ARMS, pins


def main():
    run = ROOT / "runs/object-tracking-sft-v1"
    protocol = json.loads((run / "protocol.json").read_text())
    state = json.loads((run / "owner-state.json").read_text())
    assert state["status"] == "complete"
    for pid in [state["pid"], *[c["pid"] for c in state["children"].values()]]:
        path = Path("/proc") / str(pid) / "cmdline"
        assert not path.exists() or not path.read_bytes(), "owned process alive"
    owned_groups = {state["pid"], *[c["pid"] for c in state["children"].values()]}
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit():
            continue
        try:
            fields = (proc / "stat").read_text().rsplit(")", 1)[1].split()
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
        assert not (int(fields[2]) in owned_groups and fields[0] != "Z"), (
            "owned process group alive"
        )
    assert pins() == protocol["source_sha256"], "source changed"
    assert (
        json.loads(
            (ROOT / ".tools/object-tracking-sft-v1/source/manifest.json").read_text()
        )
        == pins()
    )
    for name, checksum in pins().items():
        assert sha(ROOT / ".tools/object-tracking-sft-v1/source" / name) == checksum
    data = ROOT / protocol["data"]
    assert sha(data / "manifest.json") == protocol["data_manifest_sha256"]
    manifest = json.loads((data / "manifest.json").read_text())
    for name, checksum in manifest["files_sha256"].items():
        assert sha(data / name) == checksum, name
    training_protocol = json.loads((run / "train/protocol.json").read_text())
    assert training_protocol["data_manifest_sha256"] == protocol["data_manifest_sha256"]
    replay_roots = {
        "old": ROOT / ".tools/general-success-curated-v1",
        "prior": ROOT / ".tools/main-action-data-v4",
    }
    new_validation_images = {
        image
        for line in (data / "validation.jsonl").read_text().splitlines()
        for image in json.loads(line)["images"]
    }
    for key, root in replay_roots.items():
        assert (
            sha(root / "manifest.json")
            == training_protocol["replay_manifest_sha256"][key]
        )
        source_manifest = json.loads((root / "manifest.json").read_text())
        for name, checksum in source_manifest["files_sha256"].items():
            assert sha(root / name) == checksum, name
        training_images = {
            image
            for line in (root / "train.jsonl").read_text().splitlines()
            for image in json.loads(line)["images"]
        }
        assert not training_images & new_validation_images
    assert (
        sha(ROOT / ".tools/object-tracking-sft-v1/generator-at-augmentation.py")
        == manifest["augmentation_source_sha256"]
    )
    ancestors = json.loads((ROOT / ".tools/runtime-sft-v2/completion.json").read_text())
    for record in ancestors["preserved_checkpoints"].values():
        assert (
            sha(ROOT / record["path"] / "adapter/adapter_model.safetensors")
            == record["adapter_file_sha256"]
        )
    assert (
        sha(ROOT / "runs/runtime-sft-v2/train/final/point_head.safetensors")
        == ancestors["head_file_sha256"]
    )
    assert (
        sha(ROOT / "runs/tool-use-sft-v1/train/final/adapter/adapter_model.safetensors")
        == "5593f662b6b6ea34d5a509144f7ac8ce900beda5959a33565bf384994c80ca39"
    )
    extra_preserved = json.loads(
        (ROOT / ".tools/object-tracking-sft-v1/preservation.json").read_text()
    )
    for name, checksum in extra_preserved.items():
        assert sha(ROOT / name) == checksum, "old artifact changed " + name

    import torch
    from safetensors.torch import load_file

    final = ROOT / protocol["candidate_checkpoint"]
    policy = json.loads((final / "policy.json").read_text())
    assert policy["policy_version"] == 1272
    runtime = json.loads((final / "tool_runtime.json").read_text())
    assert runtime["policy_class"] == "training.tool_frozen_policy.FastFrozenToolPolicy"
    assert runtime["agent_class"] == "training.grounded_tool_agent.GroundedToolAgent"
    assert runtime["grounding_checkpoint"] == protocol["grounding_checkpoint"]
    assert runtime["language_sha256"] == policy["trainable_sha256"]
    assert runtime["runtime_learning_enabled"] is False

    updates = [
        json.loads(x) for x in (run / "train/updates.jsonl").read_text().splitlines()
    ]
    assert [r["step"] for r in updates] == list(range(1, 97))
    learner = torch.load(final / "learner.pt", map_location="cpu", weights_only=True)
    steps = {int(v["step"]) for v in learner["optimizer"]["state"].values()}
    assert steps == {96}
    assert finite(learner) and finite(
        load_file(final / "adapter/adapter_model.safetensors")
    )
    assert all(s["gradient_norm"] > 0 for row in updates for s in row["samples"])
    frozen = json.loads((final / "frozen_grounding.json").read_text())
    assert (
        Path(frozen["checkpoint"]).resolve()
        == (ROOT / protocol["grounding_checkpoint"]).resolve()
    )
    for name, checksum in frozen["pins"].items():
        assert sha(name) == checksum
    assert policy["extra"]["fixed_input_grounding_features_unchanged"]
    assert not (final / "point_head.safetensors").exists()

    expected = {(g, s) for g in protocol["games"] for s in protocol["seeds"]}
    results = {a: json.loads((run / a / "results.json").read_text()) for a in ARMS}
    for value in results.values():
        assert value["status"] == "complete" and value["weights_unchanged"]
        assert value["source_sha256"] == pins()
        assert len(value["episodes"]) == 16
        assert {(r["game"], r["seed"]) for r in value["episodes"]} == expected
        assert all(
            r["status"] == "complete" and r["driver_error"] is None
            for r in value["episodes"]
        )
        for row in value["episodes"]:
            assert row["seconds"] == protocol["seconds"][row["game"]]
    assert results[ARMS[0]]["language_sha256"] == results[ARMS[1]]["language_sha256"]
    assert results[ARMS[2]]["language_sha256"] == policy["trainable_sha256"]
    assert len({v["head_sha256"] for v in results.values()}) == 1
    assert all(
        r["grounding_verified"] == results[ARMS[0]]["grounding_verified"]
        for r in results.values()
    )
    queue = json.loads((run / "candidate-queue.json").read_text())
    assert len(queue) == 16 and all(t["status"] == "complete" for t in queue)
    comparison = json.loads((run / "comparison.json").read_text())
    assert comparison["status"] == "complete" and comparison["cases"] == 48
    ppo = json.loads((ROOT / "runs/general-training-v1/run-state.json").read_text())
    assert not ppo["training_active"]

    report = {
        "status": "verified",
        "policy_version": 1272,
        "language_sha256": policy["trainable_sha256"],
        "adapter_file_sha256": sha(final / "adapter/adapter_model.safetensors"),
        "optimizer_steps": sorted(steps),
        "saved_tensors_finite": True,
        "source_and_dataset_pins_valid": True,
        "prior_models_preserved": True,
        "grounding1080_and_reference71_unchanged": True,
        "same_input_grounding_features_unchanged": True,
        "all_owned_processes_stopped": True,
        "actual_game_cases": 48,
        "draws": {
            str(k): v
            for k, v in collections.Counter(
                (s["group"], s["kind"]) for row in updates for s in row["samples"]
            ).items()
        },
        "roles": dict(
            collections.Counter(s["role"] for row in updates for s in row["samples"])
        ),
        "ppo_training_active": False,
        "default_promoted": False,
        "suites": comparison["suites"],
        "probes": comparison["probes"],
    }
    path = ROOT / ".tools/object-tracking-sft-v1/final-verification.json"
    path.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
