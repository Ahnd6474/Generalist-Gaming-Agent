"""Own two allocated desktop GPUs for a bounded, matched A/B experiment."""

import argparse
import datetime
import fcntl
import hashlib
import json
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from training.graph_workflow import dump


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "runs/ppo-ab-behavior-v1")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    lock = (ROOT / "data/state/qwen_training.lock").open("a+")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    root = args.out.resolve()
    if args.resume:
        protocol = json.loads((root / "protocol.json").read_text())
        if time.time() > protocol["deadline_unix"]:
            raise ValueError("experiment budget expired")
    else:
        if root.exists():
            raise FileExistsError(root)
        root.mkdir(parents=True)
        prior = ROOT / "runs/joint-official-ppo-v1"
        status = json.loads((prior / "run-state.json").read_text())
        if status["training_active"]:
            raise ValueError("parent still running")
        pointer = json.loads((prior / "latest.json").read_text())
        parent = prior / pointer["path"]
        meta = json.loads((parent / "policy.json").read_text())
        assert meta["policy_version"] == 730
        dataset = ROOT / ".tools/behavior-corrections-v2"
        assert json.loads((dataset / "manifest.json").read_text())["status"] == "ready"
        cfg = json.loads((ROOT / "config/joint_official_ppo_v1.json").read_text())
        cfg.pop("startup_sft")
        files = [
            "training/joint_online.py",
            "training/aligned_rollout.py",
            "training/behavior_feedback.py",
            "training/behavior_ab.py",
            "training/joint_policy.py",
            "training/joint_kl.py",
            "training/joint_ppo.py",
            "training/distributed_context.py",
            "submission/delegation.py",
            "submission/delegation_prompts.py",
            "submission/llm_interface.py",
            "scripts/run_behavior_ab.py",
        ]
        protocol = {
            "experiment": "reward-alignment-grounding-AB-v1",
            "parent": str(parent.relative_to(ROOT)),
            "parent_version": 730,
            "parent_weights_sha256": meta["trainable_sha256"],
            "parent_optimizer_sha256": pointer["long_state"][
                "replica_optimizer_sha256"
            ],
            "parent_adapter_file_sha256": sha(
                parent / "adapter/adapter_model.safetensors"
            ),
            "created_unix": time.time(),
            "deadline_unix": time.time() + 120 * 60,
            "budget_minutes": 120,
            "base_config": cfg,
            "train_games": ["off_line", "asteroid_capitalist", "blarglike"],
            "training_episodes": 12,
            "train_seed_start": 912001,
            "train_seconds": 60,
            "evaluation_games": [
                "off_line",
                "asteroid_capitalist",
                "blarglike",
                "cavebots",
            ],
            "eval_seeds": [914001, 914002, 914003, 914004],
            "eval_seconds": 60,
            "cave_eval_seconds": 120,
            "learning_rate": 5e-7,
            "ppo": {**cfg["ppo"], "minibatch_calls_per_rank": 256},
            "sft_steps": 8,
            "sft_learning_rate": 1e-6,
            "correction_data": str(dataset.relative_to(ROOT)),
            "progress_scales": {
                "off_line": 1.0,
                "asteroid_capitalist": 100.0,
                "blarglike": 1000.0,
            },
            "source_sha256": {n: sha(ROOT / n) for n in files},
            "arms": {
                "A": {"pixels": 65536, "config": {"aligned_rollout": False}},
                "B": {
                    "pixels": 262144,
                    "config": {
                        "aligned_rollout": True,
                        "settle_frames": 4,
                        "call_cost": 1e-5,
                        "token_cost": 1e-7,
                        "time_cost": 1e-6,
                        "invalid_cost": 1e-4,
                        "startup_reward": {
                            "success_bonus": 0.005,
                            "wait_cost_per_second": 0.00005,
                            "failure_penalty": 0.01,
                        },
                        "reward_balance": {
                            "progress_scale": 1.0,
                            "progress_cap": 0.1,
                            "stagnation_penalty": 0.00005,
                            "stagnation_image_threshold": 0.006,
                        },
                    },
                },
            },
            "comparison": "Same parent weights/Adam and paired train/eval seeds. Two full-batch PPO epochs per round; B adds8verified CE steps. Separate before/after and cross-runtime Cavebots evaluation. Treatment bundle, not component attribution.",
            "evaluation_limits": "One training replica per arm;4Cavebots seeds/2per trained game. Pilot results, no hidden Kaggle/generalization claim.",
        }
        dump(root / "protocol.json", protocol)
    children = []
    stopping = {"flag": False}

    def stop(sig, frame):
        stopping["flag"] = True
        for p in children:
            if p.poll() is None:
                p.send_signal(signal.SIGINT)

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    state = {
        "pipeline": "paired_behavior_PPO_AB",
        "status": "starting",
        "training_active": True,
        "supervisor_pid": os.getpid(),
        "output": str(root),
        "gpus": [0, 1],
        "deadline_unix": protocol["deadline_unix"],
    }

    def save():
        state["heartbeat_utc"] = datetime.datetime.now(datetime.UTC).isoformat()
        state["arms"] = {}
        for arm in ["A", "B"]:
            path = root / arm / "progress.json"
            if path.exists():
                state["arms"][arm] = json.loads(path.read_text())
        dump(root / "run-state.json", state)
        dump(ROOT / "data/state/ppo_ab.json", state)
        dump(ROOT / "data/state/qwen_training.json", state)

    try:
        save()
        for arm, gpu in [("A", 0), ("B", 1)]:
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                port = sock.getsockname()[1]
            env = os.environ.copy()
            for k in ["RANK", "WORLD_SIZE", "LOCAL_RANK"]:
                env.pop(k, None)
            env.update(
                CUDA_VISIBLE_DEVICES=str(gpu),
                GGA_PHYSICAL_GPU=str(gpu),
                MASTER_ADDR="127.0.0.1",
                MASTER_PORT=str(port),
                PYTHONPATH=str(ROOT / ".tools/perf-kernels") + os.pathsep + str(ROOT),
                CC=str(ROOT / ".tools/perf-cc"),
                PLAYWRIGHT_BROWSERS_PATH=str(ROOT / ".tools/playwright"),
                HF_HUB_OFFLINE="1",
                HF_DATASETS_OFFLINE="1",
                USE_TF="0",
                USE_FLAX="0",
                USE_HUB_KERNELS="0",
                OMP_NUM_THREADS="2",
                OPENBLAS_NUM_THREADS="2",
                TOKENIZERS_PARALLELISM="false",
                PYTHONUNBUFFERED="1",
                PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
            )
            cmd = [
                str(ROOT / ".tools/graph-node-eval-env/bin/python"),
                "-u",
                "-m",
                "training.behavior_ab",
                "--root",
                str(root),
                "--arm",
                arm,
            ]
            if args.resume:
                cmd.append("--resume")
            with (root / f"{arm}.log").open("a") as log:
                p = subprocess.Popen(
                    cmd,
                    cwd=ROOT,
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            children.append(p)
        state.update(status="running", child_pids=[p.pid for p in children])
        save()
        stop_at = None
        while any(p.poll() is None for p in children):
            failed = any(p.poll() not in {None, 0} for p in children)
            if (
                failed or time.time() > protocol["deadline_unix"] or stopping["flag"]
            ) and stop_at is None:
                stop_at = time.time()
                stop(None, None)
            if stop_at is not None and time.time() - stop_at > 600:
                for p in children:
                    if p.poll() is None:
                        os.killpg(p.pid, signal.SIGKILL)
                state["forced_stop"] = True
            save()
            time.sleep(5)
        state.update(
            status="complete" if all(p.returncode == 0 for p in children) else "failed",
            training_active=False,
            returncodes=[p.returncode for p in children],
            finished_unix=time.time(),
        )
        save()
    finally:
        lock.close()


if __name__ == "__main__":
    main()
