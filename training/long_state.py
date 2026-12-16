"""Atomic two-slot checkpoint publication and bounded-run utilities."""

from __future__ import annotations

import json
import math
from pathlib import Path

from .graph_workflow import dump


def scheduled_lr(initial, final, elapsed_s, budget_s):
    if not 0 < final <= initial <= 0.001 or budget_s <= 0:
        raise ValueError("invalid long-run learning-rate schedule")
    fraction = min(1.0, max(0.0, elapsed_s / budget_s))
    return final + (initial - final) * 0.5 * (1 + math.cos(math.pi * fraction))


def fresh_label(root, base):
    if not (Path(root) / base).exists():
        return base
    i = 2
    while (Path(root) / f"{base}-attempt{i}").exists():
        i += 1
    return f"{base}-attempt{i}"


class CheckpointSlots:
    """Never overwrite the checkpoint currently published by latest.json."""

    def __init__(self, root):
        self.root = Path(root).resolve()

    def load(self):
        pointer = self.root / "latest.json"
        if not pointer.exists():
            return None
        value = json.loads(pointer.read_text())
        checkpoint = (self.root / value["path"]).resolve()
        if not checkpoint.is_relative_to(self.root):
            raise ValueError("checkpoint pointer outside this run")
        metadata = json.loads((checkpoint / "policy.json").read_text())
        if (
            metadata["policy_version"] != value["policy_version"]
            or metadata["trainable_sha256"] != value["trainable_sha256"]
        ):
            raise ValueError("published checkpoint metadata mismatch")
        if (
            not (checkpoint / "learner.pt").is_file()
            or not (checkpoint / "adapter/adapter_model.safetensors").is_file()
        ):
            raise ValueError("published checkpoint incomplete")
        return {**value, "checkpoint": checkpoint}

    def commit(self, policy, state):
        previous = self.load()
        slot = 1 - previous["slot"] if previous else 0
        destination = self.root / "checkpoints" / f"slot-{slot}"
        # If saving is interrupted, latest.json still points to the other slot.
        policy.save(destination, {"long_state": state})
        metadata = json.loads((destination / "policy.json").read_text())
        if metadata["policy_version"] != policy.version:
            raise ValueError("checkpoint save did not preserve policy version")
        if (
            not (destination / "learner.pt").is_file()
            or not (destination / "adapter/adapter_model.safetensors").is_file()
        ):
            raise ValueError("checkpoint save incomplete")
        value = {
            "path": str(destination.relative_to(self.root)),
            "slot": slot,
            "policy_version": metadata["policy_version"],
            "trainable_sha256": metadata["trainable_sha256"],
            "long_state": state,
        }
        dump(self.root / "latest.json", value)
        return destination


def continuation_info(root, cfg, now):
    """Explicit algorithm migration: preserve original clock and committed cursor."""
    root = Path(root).resolve()
    meta = json.loads((root / "long-run.json").read_text())
    status = json.loads((root / "run-state.json").read_text())
    if status["status"] not in {"stopped", "stopped_safety", "failed"} or status.get(
        "training_active"
    ):
        raise ValueError("continuation requires a stopped parent run")
    parent_pids = [
        status.get("supervisor_pid"),
        status.get("child_pid"),
        *status.get("child_pids", []),
    ]
    if any(pid and (Path("/proc") / str(pid)).exists() for pid in parent_pids):
        raise ValueError("parent process still alive")
    allowed = {"kl", "startup_reward", "startup_sft", "distributed", "ppo"}
    old = {k: v for k, v in meta["config"].items() if k not in allowed}
    new = {k: v for k, v in cfg.items() if k not in allowed}
    if old != new:
        raise ValueError(
            "continuation may change KL/startup/distributed/PPO controls only"
        )
    if cfg.get("ppo"):
        from .joint_ppo import validate_ppo

        validate_ppo(cfg["ppo"])
        old_kl, new_kl = meta["config"].get("kl", {}), cfg.get("kl", {})
        pinned = [
            "reference_checkpoint",
            "reference_policy_version",
            "trainable_sha256",
            "adapter_file_sha256",
            "beta",
        ]
        if (
            any(old_kl.get(k) != new_kl.get(k) for k in pinned)
            or new_kl.get("reference_policy_version") != 71
            or new_kl.get("mode") != "penalty_only"
        ):
            raise ValueError(
                "PPO migration must preserve policy71 reference and penalty"
            )
    elif cfg.get("startup_reward") and cfg.get("kl") != meta["config"].get("kl"):
        raise ValueError(
            "startup migration must preserve fixed reference and KL controls"
        )
    if meta["deadline_unix"] <= now:
        raise ValueError("original continuation deadline has expired")
    pointer = CheckpointSlots(root).load()
    if pointer is None:
        raise ValueError("continuation requires a committed checkpoint")
    state = pointer["long_state"]
    if state["deadline_unix"] != meta["deadline_unix"]:
        raise ValueError("continuation deadline mismatch")
    return {
        "root": root,
        "meta": meta,
        "pointer": pointer,
        "checkpoint": pointer["checkpoint"],
        "state": state,
    }
