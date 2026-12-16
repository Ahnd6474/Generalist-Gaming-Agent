"""Own the official-game joint-RL run under the shared training lock.

Use the prepared local environment and GPUs; do not install Torch/CUDA.
"""

from __future__ import annotations

import argparse
import datetime
import fcntl
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from submission.delegation_prompts import PROMPT_VERSION
from training.graph_workflow import dump
from training.joint_online import validate_config
from training.joint_policy import REVISION


def read(path, default=None):
    path = Path(path)
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text())
    except (ValueError, OSError):
        return default


def verify_base(model):
    proofs = []
    for path in sorted(model.glob("*.safetensors")):
        meta = model / ".cache/huggingface/download" / (path.name + ".metadata")
        lines = meta.read_text().splitlines()
        if lines[0] != REVISION or len(lines[1]) != 64:
            raise ValueError("local base does not have pinned SHA256 provenance")
        with path.open("rb") as handle:
            actual = hashlib.file_digest(handle, "sha256").hexdigest()
        if actual != lines[1]:
            raise ValueError("local model shard digest mismatch")
        proofs.append({"file": path.name, "sha256": actual, "revision": lines[0]})
    if len(proofs) != 2:
        raise ValueError("expected the two pinned Qwen3.5-4B shards")
    return proofs


def run(args):
    lock = (ROOT / "data/state/qwen_training.lock").open("a+")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    cfg = validate_config(read(args.config))
    if cfg.get("prompt_version", PROMPT_VERSION) != PROMPT_VERSION:
        raise ValueError("configured prompt version does not match current runtime")
    if args.output.exists():
        raise FileExistsError(args.output)
    parent = read(args.resume / "policy.json")
    if not parent or not (args.resume / "learner.pt").is_file():
        raise ValueError("complete joint-RL parent checkpoint required")
    for key in ["rank", "temperature", "max_pixels"]:
        if parent[key] != cfg[key]:
            raise ValueError("resume configuration mismatch: " + key)
    state = {
        "status": "starting",
        "pipeline": "joint_official_online_rl",
        "prompt_version": PROMPT_VERSION,
        "phase": "verifying_local_base",
        "training_active": False,
        "supervisor_pid": os.getpid(),
        "output": str(args.output),
        "config": str(args.config),
        "resume": str(args.resume),
        "initial_policy_version": parent["policy_version"],
        "initial_trainable_sha256": parent["trainable_sha256"],
        "gpu_indices": [args.gpu],
        "world_size": 1,
        "episodes_target": cfg["episodes"],
        "episode_seconds": cfg["seconds"],
        "train_games": cfg["train_games"],
        "heldout_games": cfg["heldout_games"],
        "diagnostic_delegate_first": cfg["diagnostic_delegate_first"],
        "learning_rate": cfg["lr"],
        "log": str(args.log),
        "started_at_utc": datetime.datetime.now(datetime.UTC).isoformat(),
    }
    child = None

    def save():
        state["heartbeat_utc"] = datetime.datetime.now(datetime.UTC).isoformat()
        dump(ROOT / "data/state/joint_official_main.json", state)
        dump(ROOT / "data/state/qwen_training.json", state)
        if args.output.is_dir():
            dump(args.output / "run-state.json", state)

    def stop(sig, frame):
        state["stop_requested"] = True
        save()
        if child is not None and child.poll() is None:
            # The runner unwinds the active browser in its finally block.
            child.send_signal(signal.SIGINT)

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    save()
    try:
        state["local_base_proof"] = verify_base(args.model)
        env = os.environ.copy()
        for key in ["WORLD_SIZE", "RANK", "LOCAL_RANK", "MASTER_ADDR", "MASTER_PORT"]:
            env.pop(key, None)
        env.update(
            CUDA_VISIBLE_DEVICES=str(args.gpu),
            PYTHONPATH=os.pathsep.join([str(ROOT / ".tools/perf-kernels"), str(ROOT)]),
            CC=str(ROOT / ".tools/perf-cc"),
            USE_TF="0",
            USE_FLAX="0",
            USE_HUB_KERNELS="0",
            HF_HUB_OFFLINE="1",
            HF_DATASETS_OFFLINE="1",
            PLAYWRIGHT_BROWSERS_PATH=str(ROOT / ".tools/playwright"),
            OMP_NUM_THREADS="2",
            OPENBLAS_NUM_THREADS="2",
            NPROC_PER_NODE="1",
            TOKENIZERS_PARALLELISM="false",
            PYTHONUNBUFFERED="1",
            PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
        )
        command = [
            str(args.python),
            "-u",
            "-m",
            "training.joint_online",
            "--config",
            str(args.config),
            "--out",
            str(args.output),
            "--resume",
            str(args.resume),
            "--model",
            str(args.model),
        ]
        state["command"] = command
        if state.get("stop_requested"):
            state.update(status="stopped", phase="stopped_before_launch")
            save()
            return
        with args.log.open("a") as log:
            child = subprocess.Popen(
                command,
                cwd=ROOT,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            state.update(
                status="running",
                phase="initialization",
                training_active=True,
                child_pid=child.pid,
            )
            save()
            while child.poll() is None:
                episodes = [read(p) for p in args.output.glob("*/episode.json")]
                episodes = [x for x in episodes if x]
                state["rollouts_completed"] = sum(
                    e.get("learn", False) and e.get("status") == "complete"
                    for e in episodes
                )
                state["evaluation_episodes_completed"] = sum(
                    not e.get("learn", False) and e.get("status") == "complete"
                    for e in episodes
                )
                active = [e for e in episodes if e.get("status") == "running"]
                state["active_episode"] = active[-1] if active else None
                state["phase"] = (
                    "gameplay" if active else "initialization_or_policy_update"
                )
                progress = read(args.output / "progress.json", {})
                updates = [u for u in progress.get("updates", []) if u.get("updated")]
                state["updates_completed"] = len(updates)
                state["latest_policy_version"] = (
                    updates[-1]["policy_version"]
                    if updates
                    else parent["policy_version"]
                )
                if updates:
                    state["latest_checkpoint"] = str(args.output / "latest")
                    state["last_update"] = updates[-1]
                if args.log.exists():
                    with args.log.open("rb") as h:
                        h.seek(max(0, args.log.stat().st_size - 12000))
                        lines = h.read().decode(errors="replace").splitlines()
                    state["last_log_line"] = lines[-1][-4000:] if lines else ""
                save()
                time.sleep(10)
        state.update(
            returncode=child.returncode,
            training_active=False,
            status="stopped"
            if state.get("stop_requested")
            else "complete"
            if child.returncode == 0
            else "failed",
            phase="finished",
            finished_at_utc=datetime.datetime.now(datetime.UTC).isoformat(),
        )
        summary = read(args.output / "summary.json")
        if summary:
            finished = summary["episodes"]
            actual_updates = [u for u in summary["updates"] if u.get("updated")]
            state.update(
                active_episode=None,
                rollouts_completed=sum(
                    e.get("learn", False) and e.get("status") == "complete"
                    for e in finished
                ),
                evaluation_episodes_completed=sum(
                    not e.get("learn", False) and e.get("status") == "complete"
                    for e in finished
                ),
                updates_completed=len(actual_updates),
                latest_policy_version=actual_updates[-1]["policy_version"]
                if actual_updates
                else parent["policy_version"],
            )
            state["summary"] = {
                k: summary[k]
                for k in [
                    "learned_roles",
                    "joint_gradient_verified",
                    "all_updates_changed_weights",
                    "metrics",
                ]
            }
        if (args.output / "final/policy.json").is_file():
            state["final_checkpoint"] = str(args.output / "final")
        save()
    except BaseException as exc:
        state.update(status="failed", training_active=False, error=repr(exc))
        save()
        raise
    finally:
        lock.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--config", type=Path, default=ROOT / "config/joint_official_main_v1.json"
    )
    p.add_argument(
        "--resume",
        type=Path,
        default=ROOT / "runs/joint-official-smoke-d62117120b/final",
    )
    p.add_argument("--output", type=Path, default=ROOT / "runs/joint-official-main-v1")
    p.add_argument("--model", type=Path, default=ROOT / ".tools/models/Qwen3.5-4B")
    p.add_argument(
        "--python", type=Path, default=ROOT / ".tools/graph-node-eval-env/bin/python"
    )
    p.add_argument(
        "--log", type=Path, default=ROOT / "data/state/joint_official_main_v1.log"
    )
    p.add_argument("--gpu", type=int, default=1)
    args = p.parse_args()
    run(args)


if __name__ == "__main__":
    main()
