"""Run one bounded main+point SFT and paired real-game head ablation."""

import argparse
import copy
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


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "runs/main-point-sft-v1")
    args = ap.parse_args()
    root = args.out.resolve()
    lock = (ROOT / "data/state/qwen_training.lock").open("a+")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    root.mkdir(parents=True, exist_ok=False)
    base = json.loads((ROOT / "config/joint_official_ppo_v1.json").read_text())
    base.pop("startup_sft", None)
    evaluation = copy.deepcopy(base)
    evaluation.update(
        aligned_rollout=True,
        settle_frames=4,
        reward_balance={
            "progress_scale": 1,
            "progress_cap": 0.1,
            "stagnation_penalty": 0,
            "stagnation_image_threshold": 0.006,
        },
        save_rollout_tensors=False,
    )
    parent = ROOT / "runs/joint-official-ppo-v1/checkpoints/slot-0"
    meta = json.loads((parent / "policy.json").read_text())
    assert meta["policy_version"] == 730
    dataset = ROOT / ".tools/main-action-data-v4"
    assert json.loads((dataset / "manifest.json").read_text())["status"] == "ready"
    files = [
        "training/point_head.py",
        "training/grounded_policy.py",
        "training/main_action_data.py",
        "training/prepare_behavior_compat.py",
        "training/main_point_sft.py",
        "scripts/run_main_point_sft.py",
        "training/joint_online.py",
        "training/aligned_rollout.py",
        "training/behavior_feedback.py",
        "training/joint_policy.py",
        "training/joint_kl.py",
        "training/joint_ppo.py",
        "submission/delegation.py",
        "submission/delegation_prompts.py",
    ]
    protocol = {
        "experiment": "main-post-return-point-SFT-v1",
        "parent": str(parent.relative_to(ROOT)),
        "parent_weights_sha256": meta["trainable_sha256"],
        "parent_adapter_sha256": sha(parent / "adapter/adapter_model.safetensors"),
        "dataset": str(dataset.relative_to(ROOT)),
        "dataset_manifest_sha256": sha(dataset / "manifest.json"),
        "created_unix": time.time(),
        "deadline_unix": time.time() + 120 * 60,
        "budget_minutes": 120,
        "ce_steps": 96,
        "ce_lr": 1e-5,
        "point_pixels": 262144,
        "head_steps": 800,
        "head_batch_size": 16,
        "head_lr": 0.001,
        "head_train_points": 320,
        "head_val_points": 96,
        "heatmap_weight": 0.02,
        "kl": base["kl"],
        "ppo": {**base["ppo"], "minibatch_calls_per_rank": 256},
        "evaluation_config": evaluation,
        "evaluation_games": [
            "off_line",
            "asteroid_capitalist",
            "blarglike",
            "cavebots",
        ],
        "eval_seeds": [918001, 918002, 918003, 918004],
        "source_sha256": {n: sha(ROOT / n) for n in files},
        "evaluation_plan": "Same corrected unpaused runtime, language65536pixels. Parent730 before; final SFT with/without262144pixel coordinate head. 2fresh seeds/60s per train game,4Cave/120s. Cave excluded from training.",
        "loss": "Main token CE + frozen policy71 penalty; then frozen post-CE feature head MSE + .02 nearest-patch CE. Not PPO.",
        "limits": "One SFT seed and a small public-game evaluation. Continuous head not token-PPO compatible.",
    }
    dump(root / "protocol.json", protocol)
    state = {
        "pipeline": "main_post_return_point_SFT",
        "status": "running",
        "training_active": True,
        "supervisor_pid": os.getpid(),
        "output": str(root),
        "deadline_unix": protocol["deadline_unix"],
    }
    children = []
    stopping = {"flag": False}

    def stop(*_):
        stopping["flag"] = True
        for p in children:
            if p.poll() is None:
                p.send_signal(signal.SIGINT)

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)

    def save(stage):
        state.update(
            stage=stage,
            heartbeat_unix=time.time(),
            children=[p.pid for p in children],
            workers={},
        )
        for label in ["before", "train", "after-head", "after-language"]:
            p = root / label / "progress.json"
            if p.exists():
                state["workers"][label] = json.loads(p.read_text())
        dump(root / "run-state.json", state)
        dump(ROOT / "data/state/qwen_training.json", state)
        dump(ROOT / "data/state/main_point_sft.json", state)

    def launch(gpu, phase, label, checkpoint=None, head=False):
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
            "training.main_point_sft",
            "--root",
            str(root),
            "--phase",
            phase,
            "--label",
            label,
        ]
        if checkpoint:
            cmd += ["--checkpoint", str(checkpoint)]
        if head:
            cmd += ["--head"]
        with (root / f"{label}.log").open("a") as log:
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

    def wait(stage):
        stop_at = None
        while any(p.poll() is None for p in children):
            bad = any(p.poll() not in {None, 0} for p in children)
            if (
                bad or stopping["flag"] or time.time() > protocol["deadline_unix"]
            ) and stop_at is None:
                stop_at = time.time()
                stop()
            if stop_at and time.time() - stop_at > 300:
                for p in children:
                    if p.poll() is None:
                        os.killpg(p.pid, signal.SIGKILL)
            save(stage)
            time.sleep(5)
        state.setdefault("stage_returncodes", {})[stage] = [
            p.returncode for p in children
        ]
        if any(p.returncode != 0 for p in children):
            raise RuntimeError("worker failure; preserved logs")

    try:
        launch(0, "evaluate", "before")
        launch(1, "train", "train")
        wait("training_and_parent_evaluation")
        checkpoint = root / "train/final"
        assert (checkpoint / "point_head.json").exists()
        children = []
        launch(0, "evaluate", "after-head", checkpoint, True)
        launch(1, "evaluate", "after-language", checkpoint, False)
        wait("paired_head_ablation")
        state.update(
            status="complete",
            training_active=False,
            returncodes=[p.returncode for p in children],
            finished_unix=time.time(),
        )
        save("finished")
    except BaseException as exc:
        stop()
        state.update(status="failed", training_active=False, error=repr(exc))
        save("failed")
        raise
    finally:
        lock.close()


if __name__ == "__main__":
    main()
