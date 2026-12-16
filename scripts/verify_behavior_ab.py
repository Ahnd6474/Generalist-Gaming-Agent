"""Read-only validation of completed pilot artifacts, with CPU tensors only."""

import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path
from types import SimpleNamespace

os.environ["CUDA_VISIBLE_DEVICES"] = ""
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from safetensors.torch import load_file

from training.distributed_context import optimizer_digest


def rows(path):
    return (
        [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
        if path.exists()
        else []
    )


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


def check(root):
    protocol = json.loads((root / "protocol.json").read_text())
    status = json.loads((root / "run-state.json").read_text())
    assert status["status"] == "complete" and status["returncodes"] == [0, 0], status
    assert all(
        sha(ROOT / name) == value for name, value in protocol["source_sha256"].items()
    )
    parent_path = ROOT / protocol["parent"]
    assert (
        sha(parent_path / "adapter/adapter_model.safetensors")
        == protocol["parent_adapter_file_sha256"]
    )
    parent = torch.load(
        parent_path / "learner.pt", map_location="cpu", weights_only=False
    )
    assert (
        optimizer_digest(SimpleNamespace(state_dict=lambda: parent["optimizer"]))
        == protocol["parent_optimizer_sha256"]
    )
    ref = protocol["base_config"]["kl"]
    assert (
        sha(ROOT / ref["reference_checkpoint"] / "adapter/adapter_model.safetensors")
        == ref["adapter_file_sha256"]
    )
    receipt = {
        "status": "verified",
        "arms": {},
        "reference_unchanged": True,
        "sources_unchanged": True,
    }
    for arm in ["A", "B"]:
        folder = root / arm
        pointer = json.loads((folder / "latest.json").read_text())
        checkpoint = folder / pointer["path"]
        meta = json.loads((checkpoint / "policy.json").read_text())
        learner = torch.load(
            checkpoint / "learner.pt", map_location="cpu", weights_only=False
        )
        state = json.loads((folder / "progress.json").read_text())
        assert state["status"] == "complete" and state["train_round"] == 6
        assert state["sft_step"] == (protocol["sft_steps"] if arm == "B" else 0)
        learned = rows(folder / "learning.jsonl")
        supervised = rows(folder / "supervised-updates.jsonl")
        assert len(learned) == 6 and all(x["updated"] for x in learned)
        assert len(supervised) == (protocol["sft_steps"] if arm == "B" else 0)
        assert all(x["updated"] for x in supervised)
        chain = protocol["parent_weights_sha256"]
        for update in supervised + learned:
            assert update["weights_before"] == chain and update["weights_changed"]
            assert update["reference_unchanged"]
            chain = update["weights_after"]
        assert chain == state["weights_sha256"]
        assert all(
            x["reward_samples"] == 0 and x["baseline_before"] == x["baseline_after"]
            for x in supervised
        )
        expected_steps = sum(x["optimizer_steps"] for x in learned + supervised)
        deltas = []
        for key, value in learner["optimizer"]["state"].items():
            before = parent["optimizer"]["state"].get(key, {}).get("step", 0)
            deltas.append(float(value["step"]) - float(before))
        assert deltas and set(deltas) == {float(expected_steps)}, (
            arm,
            min(deltas),
            max(deltas),
            expected_steps,
        )
        assert (
            meta["policy_version"]
            == learner["version"]
            == protocol["parent_version"] + 6 + len(supervised)
        )
        assert state["weights_sha256"] == meta["trainable_sha256"]
        assert state["optimizer_sha256"] == optimizer_digest(
            SimpleNamespace(state_dict=lambda learner=learner: learner["optimizer"])
        )
        assert finite(learner)
        tensors = load_file(checkpoint / "adapter/adapter_model.safetensors")
        assert finite(tensors)
        assert sum(x.numel() for x in tensors.values()) == meta["trainable_parameters"]
        assert (
            meta["kl_reference"]["frozen"]
            and meta["kl_reference"]["trainable_sha256"] == ref["trainable_sha256"]
        )
        evaluations = rows(folder / "evaluation.jsonl")
        assert len(evaluations) == 24 and len(state["eval_done"]) == 24
        assert all(
            x["status"] == "complete" and not x["driver_error"] for x in evaluations
        )
        for row in evaluations:
            expected = (
                protocol["parent_weights_sha256"]
                if row["stage"] == "before"
                else state["weights_sha256"]
            )
            assert row["weights_sha256"] == expected
        train_episodes = [e for update in learned for e in update["episodes"]]
        assert len(train_episodes) == 12
        assert {x["seed"] for x in train_episodes} == set(
            range(protocol["train_seed_start"], protocol["train_seed_start"] + 12)
        )
        assert all(
            x["game"] != "cavebots" and x["status"] == "complete"
            for x in train_episodes
        )
        reward_checks = 0
        unexecuted_checks = 0
        if arm == "B":
            for path in folder.glob("train-*/transitions.jsonl"):
                credit = json.loads((path.parent / "credit.json").read_text())
                credits = {x["sample_id"]: x["return"] for x in credit["samples"]}
                for row in rows(path):
                    if row.get("reward_source") == "unexecuted":
                        assert row["reward"] is None and all(
                            credits[x] is None for x in row["sample_ids"]
                        )
                        unexecuted_checks += len(row["sample_ids"])
                    if row.get("reward") is None:
                        continue
                    expected = (
                        (row.get("progress_reward") or 0)
                        + (row.get("startup_reward") or 0)
                        + row.get("stagnation_reward", 0)
                        - row["inference_cost"]
                    )
                    assert abs(expected - row["reward"]) < 1e-9
                    assert row["reward_end_frame"] >= row["execution"]["frame"]
                    reward_checks += 1
        receipt["arms"][arm] = {
            "checkpoint": str(checkpoint),
            "policy_version": meta["policy_version"],
            "weights_sha256": meta["trainable_sha256"],
            "optimizer_sha256": state["optimizer_sha256"],
            "ppo_rounds": len(learned),
            "ppo_optimizer_steps": sum(x["optimizer_steps"] for x in learned),
            "sft_updates": len(supervised),
            "optimizer_parameter_step_delta": [min(deltas), max(deltas)],
            "finite_weights_and_optimizer": True,
            "evaluation_episodes": len(evaluations),
            "reward_reconciliations": reward_checks,
            "unexecuted_samples_excluded": unexecuted_checks,
            "supervised_row_uses": sum(len(x["row_ids"]) for x in supervised),
            "supervised_unique_rows": len(
                {v for x in supervised for v in x["row_ids"]}
            ),
        }
    return receipt


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=ROOT / "runs/ppo-ab-behavior-v1")
    args = ap.parse_args()
    receipt = check(args.root)
    path = args.root / "completion-verification.json"
    path.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(receipt, ensure_ascii=False, indent=2))
