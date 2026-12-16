"""Checkpoint/progress helpers for bounded, resumable outcome-GRPO training."""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import time
from pathlib import Path

from . import ROOT


def file_sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def validate_long(cfg):
    long = cfg["long_run"]
    for k, lo, hi in [
        ("target_updates", 1, 1000),
        ("eval_every_updates", 1, 500),
        ("final_reserve_seconds", 600, 7200),
        ("max_restarts", 0, 3),
    ]:
        if type(long[k]) is not int or not lo <= long[k] <= hi:
            raise ValueError("invalid long_run " + k)
    if not 3600 <= cfg["budget_seconds"] <= 72 * 3600:
        raise ValueError("long run must be bounded to 72h")
    if long["final_reserve_seconds"] >= cfg["budget_seconds"]:
        raise ValueError("reserve exceeds budget")
    if not 1 <= len(cfg["groups"]) <= 1000:
        raise ValueError("invalid attempt count")
    train = set(cfg["train_seeds"])
    evaluation = set(cfg["eval_seeds"]) | set(long["test_seeds"])
    if (
        train & evaluation
        or set(cfg["eval_seeds"]) & set(long["test_seeds"])
        or len(set(long["test_seeds"])) != 2
    ):
        raise ValueError("train/validation/test seeds overlap")
    if any(
        g["game"] not in cfg["train_games"] or g["seed"] not in train
        for g in cfg["groups"]
    ):
        raise ValueError("undeclared training group")
    if "cavebots" in cfg["train_games"]:
        raise ValueError("Cavebots must remain unseen in training")
    meta = json.loads((ROOT / cfg["parent"] / "policy.json").read_text())
    if (
        meta["policy_version"],
        meta["rank"],
        meta["temperature"],
        meta["max_pixels"],
    ) != (1179, 8, 0.6, 65536):
        raise ValueError("long stage requires the current policy1179")
    for name, digest in long["parent_pins"].items():
        if file_sha(ROOT / cfg["parent"] / name) != digest:
            raise ValueError("parent checkpoint changed: " + name)
    if (
        cfg["ppo"]["normalize_advantages"]
        or cfg["kl"]["reference_policy_version"] != 71
    ):
        raise ValueError("group z-score / reference71 required")
    if cfg["kl"]["beta"] != 0.02 or cfg["ppo"]["target_kl"] != 0.02:
        raise ValueError("keep registered KL controls")
    baseline = json.loads((ROOT / long["baseline_path"]).read_text())
    if (
        file_sha(ROOT / long["baseline_path"]) != long["baseline_sha256"]
        or baseline["language_sha256"] != meta["trainable_sha256"]
    ):
        raise ValueError("baseline weights/provenance mismatch")
    changed = []
    for name, digest in baseline["source_sha256"].items():
        if (
            name
            not in {
                "training/tool_grpo_train.py",
                "training/tool_grpo_owner.py",
                "scripts/prepare_tool_grpo.py",
            }
            and file_sha(ROOT / name) != digest
        ):
            changed.append(name)
    if changed:
        raise ValueError("baseline inference sources changed: " + repr(changed))
    return cfg


def restore_rank_rng(policy, rank, world):
    states = policy.restored_distributed_rng
    if states is None or len(states) != world:
        raise ValueError("two saved rank RNG states required")
    item = states[rank]
    if len(item["cuda_rng"]) != 1:
        raise ValueError("expected one visible GPU per saved rank")
    policy.torch.set_rng_state(item["torch_rng"])
    policy.torch.cuda.set_rng_state_all(item["cuda_rng"])


def read_latest(run):
    run = Path(run).resolve()
    record = json.loads((run / "latest.json").read_text())
    checkpoint = (run / record["checkpoint"]).resolve()
    if not checkpoint.is_relative_to(run):
        raise ValueError("checkpoint escapes run")
    for name, digest in record["sha256"].items():
        if file_sha(checkpoint / name) != digest:
            raise ValueError("latest checkpoint pin changed")
    return checkpoint, record["progress"]


def atomic_save(policy, path, extra):
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    temporary = path.with_name(path.name + ".partial-" + str(os.getpid()))
    if temporary.exists():
        raise FileExistsError(temporary)
    path.parent.mkdir(parents=True, exist_ok=True)
    policy.save(temporary, extra)
    (temporary / "long_progress.json").write_text(
        json.dumps(extra["progress"], indent=2)
    )
    for name in [
        "learner.pt",
        "policy.json",
        "adapter/adapter_model.safetensors",
        "long_progress.json",
    ]:
        if not (temporary / name).is_file():
            raise ValueError("checkpoint incomplete")
    temporary.rename(path)
    names = [
        "learner.pt",
        "policy.json",
        "adapter/adapter_model.safetensors",
        "long_progress.json",
        "frozen_grounding.json",
    ]
    return {name: file_sha(path / name) for name in names}


def commit_latest(run, checkpoint, progress, pins):
    run = Path(run)
    value = {
        "checkpoint": str(Path(checkpoint).relative_to(run)),
        "progress": progress,
        "sha256": pins,
        "committed_unix": time.time(),
    }
    tmp = run / ("latest.json.partial-" + str(os.getpid()))
    tmp.write_text(json.dumps(value, indent=2))
    tmp.replace(run / "latest.json")


def stop_reason(cfg, run, progress, started, requested=False, now=None, free_gib=None):
    if requested or (Path(run) / "STOP").exists():
        return "stop_requested"
    if progress["updates"] >= cfg["long_run"]["target_updates"]:
        return "target_updates"
    if progress["next_group"] >= len(cfg["groups"]):
        return "attempt_limit"
    if (time.time() if now is None else now) - started >= cfg["budget_seconds"] - cfg[
        "long_run"
    ]["final_reserve_seconds"]:
        return "time_budget"
    available = shutil.disk_usage(run).free / 1024**3 if free_gib is None else free_gib
    if available < cfg["long_run"]["minimum_free_gib"]:
        return "disk_reserve"
    if progress.get("consecutive_quarantines", 0) >= 5:
        return "persistent_probability_quarantine"
    return None


def group_score(row, folder, cfg):
    """Private training outcome; never injected into policy observations."""
    from gga.scoring import normalize

    game = row["game"]
    key = cfg.get("reward_metrics", {}).get(game)
    if key:
        values = []
        for line in (Path(folder) / "transitions.jsonl").read_text().splitlines():
            t = json.loads(line)
            for field in ["reading_before", "reading_after"]:
                reading = t.get(field) or {}
                v = reading.get("details", {}).get(key)
                if (
                    reading.get("metric_valid")
                    and isinstance(v, (int, float))
                    and math.isfinite(v)
                ):
                    values.append(v)
        if not values and row["first_playing_observation_s"] is not None:
            raise ValueError("missing declared private outcome metric: " + key)
        raw = max(values, default=0)
        return normalize(
            raw,
            cfg["reward_references"][game],
            "maximize",
            cfg.get("reward_floors", {}).get(game, 0),
        )
    if game in cfg.get("reward_floors", {}):
        raw = row["raw_best"] or 0
        return normalize(
            raw, cfg["reward_references"][game], "maximize", cfg["reward_floors"][game]
        )
    return row.get("score") or 0.0


def validation_score(rows, train_games):
    selected = [float(x.get("score") or 0) for x in rows if x["game"] in train_games]
    if not selected:
        raise ValueError("no seen-game validation cases")
    return sum(selected) / len(selected)


def reuse_baseline(cfg, run, weight_digest):
    long = cfg["long_run"]
    source = ROOT / long["baseline_path"]
    data = json.loads(source.read_text())
    if (
        file_sha(source) != long["baseline_sha256"]
        or data["language_sha256"] != weight_digest
    ):
        raise ValueError("baseline pin mismatch")
    result = {
        **data,
        "baseline_mode": "reused_completed_policy1179_evaluation",
        "reused_from": long["baseline_path"],
        "reused_file_sha256": long["baseline_sha256"],
    }
    (Path(run) / "before.json").write_text(json.dumps(result, indent=2))
    return result["episodes"]


def write_summary(run, progress, attempt, reason):
    run = Path(run)
    reports = []
    for item in progress.get("reports", []):
        path = (run / item["path"]).resolve()
        if not path.is_relative_to(run) or file_sha(path) != item["sha256"]:
            raise ValueError("committed group report changed")
        reports.append(json.loads(path.read_text()))
    updated = [x for x in reports if x["update"].get("updated")]
    summary = {
        "status": "complete",
        "stop_reason": reason,
        "completed_groups": len(reports),
        "updated_groups": len(updated),
        "native_training_candidates": 4 * len(reports),
        "optimizer_steps": sum(x["update"].get("optimizer_steps", 0) for x in updated),
        "eligible_updated_calls": sum(
            x["update"].get("reward_samples", 0) for x in updated
        ),
        "eligible_updated_output_tokens": sum(
            sum(c["eligible_tokens"] for c in x["candidates"]) for x in updated
        ),
        "default_promoted": False,
    }
    arms = {}
    for arm in ["parent", "final"]:
        path = run / f"test-{arm}-a{attempt}.json"
        if path.exists():
            data = json.loads(path.read_text())
            scores = {}
            for row in data["episodes"]:
                scores.setdefault(row["game"], []).append(float(row.get("score") or 0))
            arms[arm] = {
                "by_game": scores,
                "macro": sum(sum(v) / len(v) for v in scores.values()) / len(scores),
                "episodes": len(data["episodes"]),
                "language_sha256": data["language_sha256"],
            }
    summary["new_seed_test"] = arms
    if len(arms) == 2:
        summary["test_macro_difference"] = (
            arms["final"]["macro"] - arms["parent"]["macro"]
        )
        summary["test_scope"] = (
            "two new game/model seed pairs; descriptive, not statistical proof"
        )
    (run / "long-summary.json").write_text(json.dumps(summary, indent=2))
    return summary
