"""Checked continuation of unchanged PPO units and same-weight native baselines."""

import hashlib
import json
from pathlib import Path

from . import ROOT
from .graph_workflow import dump


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_optimizer(cfg, metadata, parent):
    reset = cfg.get("reset_optimizer")
    if type(reset) is not bool:
        raise ValueError("explicit reset_optimizer boolean required")
    if reset:
        return
    if cfg.get("success_warmup"):
        raise ValueError("CE warmup requires a fresh optimizer")
    previous = json.loads((Path(parent).parent / "config.json").read_text())
    if not metadata.get("extra", {}).get("delta_ppo"):
        raise ValueError("optimizer continuation requires a delta PPO parent")
    for key in ["delta_ppo", "local_delta", "kl", "lr", "gamma_per_second"]:
        if cfg.get(key) != previous.get(key):
            raise ValueError("optimizer units/config changed: " + key)


def baseline(cfg, digest, *, root=ROOT):
    info = cfg["baseline_reuse"]
    path = (root / info["path"]).resolve()
    if not path.is_relative_to(root.resolve()) or sha(path) != info["sha256"]:
        raise ValueError("baseline file pin mismatch")
    previous_run = path.parent
    owner = json.loads((previous_run / "owner-state.json").read_text())
    data = json.loads(path.read_text())
    previous_cfg = json.loads((previous_run / "config.json").read_text())
    protocol = json.loads((previous_run / "protocol.json").read_text())
    if (
        owner["status"] != "complete"
        or data["status"] != "complete"
        or not data["weights_unchanged"]
    ):
        raise ValueError("baseline native evaluation not completed")
    if digest != data["language_sha256"]:
        raise ValueError("baseline is a different policy")
    if (
        sha(previous_run / "config.json") != protocol["config_sha256"]
        or data["source_sha256"] != protocol["source_sha256"]
    ):
        raise ValueError("baseline source/config evidence differs")
    for key in [
        "runtime",
        "eval_seconds",
        "eval_games",
        "eval_seeds",
        "heldout_games",
        "grounding",
        "delta_ppo",
        "local_delta",
        "max_decisions",
        "settle_frames",
        "reward_balance",
        "call_cost",
        "token_cost",
        "time_cost",
        "invalid_cost",
        "gamma_per_second",
    ]:
        if cfg.get(key) != previous_cfg.get(key):
            raise ValueError("baseline runtime option changed: " + key)
    if cfg.get("eval_sampling_seed", cfg["sampling_seed"]) != previous_cfg.get(
        "eval_sampling_seed", previous_cfg["sampling_seed"]
    ):
        raise ValueError("baseline sampling seed differs")
    # The driver adds only baseline reuse; preparation/tests/config do not run
    # inside the actor. All other recorded Python and native reader files match.
    ignored = {"training/tool_grpo_train.py", "scripts/prepare_tool_grpo.py"}
    checked = []
    for name, value in data["source_sha256"].items():
        if name in ignored or name.startswith("tests/"):
            continue
        if name.endswith((".py", ".js")) or name.startswith("data/games/"):
            if sha(root / name) != value:
                raise ValueError("baseline inference source differs: " + name)
            checked.append(name)
    if not checked:
        raise ValueError("baseline has no inference source evidence")
    expected = {
        (game, seed) for game in cfg["eval_games"] for seed in cfg["eval_seeds"]
    }
    actual = [(row["game"], row["seed"]) for row in data["episodes"]]
    if (
        len(actual) != len(expected)
        or set(actual) != expected
        or any(
            row["status"] != "complete" or not row["delta_ppo"]["valid"]
            for row in data["episodes"]
        )
    ):
        raise ValueError("baseline cases incomplete or invalid")
    return {
        **data,
        "baseline_mode": "reused_same_weights_runtime_and_sampling",
        "reused_from": info["path"],
        "reused_file_sha256": info["sha256"],
        "verified_inference_files": checked,
    }


def reuse(cfg, run, digest):
    data = baseline(cfg, digest)
    dump(Path(run) / "before.json", data)
    return data["episodes"]
