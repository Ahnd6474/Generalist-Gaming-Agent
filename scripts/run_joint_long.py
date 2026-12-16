"""Supervise a bounded, resumable official-game joint-RL run on an allocated GPU."""

from __future__ import annotations

import argparse
import datetime
import fcntl
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.run_joint_main import read, verify_base
from submission.delegation_prompts import PROMPT_VERSION
from training.graph_workflow import dump
from training.joint_online import validate_config
from training.long_state import continuation_info


def budget_times(output, cfg, resume_run, now, continue_from_run=None):
    meta = read(Path(output) / "long-run.json")
    if continue_from_run:
        if resume_run or Path(output).exists():
            raise ValueError("continuation requires a new output without --resume-run")
        prior = continuation_info(continue_from_run, cfg, now)
        return prior["meta"]["started_unix"], prior["meta"]["deadline_unix"]
    if resume_run:
        summary = read(Path(output) / "summary.json", {})
        if summary.get("stop_reason") in {"wall_budget", "episode_cap"}:
            raise ValueError("run has already finished its budget or episode ceiling")
        if not meta or meta["config"] != cfg:
            raise ValueError("resume requires original frozen run configuration")
        started, deadline = meta["started_unix"], meta["deadline_unix"]
    else:
        if Path(output).exists():
            raise FileExistsError(output)
        started, deadline = now, now + cfg["budget_hours"] * 3600
    if deadline <= now or deadline <= started:
        raise ValueError("original run budget has expired")
    return started, deadline


def run(args):
    lock = (ROOT / "data/state/qwen_training.lock").open("a+")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    cfg = validate_config(read(args.config))
    if cfg["prompt_version"] != PROMPT_VERSION:
        raise ValueError("prompt version mismatch")
    started, deadline = budget_times(
        args.output, cfg, args.resume_run, time.time(), args.continue_from_run
    )
    if args.continue_from_run:
        prior = continuation_info(args.continue_from_run, cfg, time.time())
        args.resume = prior["checkpoint"]
    parent = read(args.resume / "policy.json")
    if not parent or not (args.resume / "learner.pt").is_file():
        raise ValueError("complete parent checkpoint required")
    for key in ["rank", "temperature", "max_pixels"]:
        if parent[key] != cfg[key]:
            raise ValueError("parent mismatch: " + key)
    state = {
        "status": "starting",
        "pipeline": "joint_official_long_rl",
        "phase": "verifying_local_base",
        "training_active": False,
        "supervisor_pid": os.getpid(),
        "output": str(args.output),
        "config": str(args.config),
        "resume": str(args.resume),
        "initial_policy_version": parent["policy_version"],
        "initial_trainable_sha256": parent["trainable_sha256"],
        "prompt_version": PROMPT_VERSION,
        "gpu_indices": [args.gpu],
        "world_size": 1,
        "budget_hours": cfg["budget_hours"],
        "started_unix": started,
        "deadline_unix": deadline,
        "started_at_utc": datetime.datetime.fromtimestamp(
            started, datetime.UTC
        ).isoformat(),
        "deadline_at_utc": datetime.datetime.fromtimestamp(
            deadline, datetime.UTC
        ).isoformat(),
        "episode_ceiling": cfg["episodes"],
        "episode_seconds": cfg["seconds"],
        "train_games": cfg["train_games"],
        "heldout_games": cfg["heldout_games"],
        "eval_every": cfg["eval_every"],
        "eval_seeds": cfg["eval_seeds"],
        "learning_rate": cfg["lr"],
        "log": str(args.log),
    }
    state["kl_control"] = cfg.get("kl")
    state["continued_from_run"] = (
        str(args.continue_from_run) if args.continue_from_run else None
    )
    child = None
    stopping_since = None

    def save():
        state["heartbeat_utc"] = datetime.datetime.now(datetime.UTC).isoformat()
        state["remaining_seconds"] = max(0, deadline - time.time())
        for name in [
            "joint_official_long.json",
            "joint_official_main.json",
            "qwen_training.json",
        ]:
            dump(ROOT / "data/state" / name, state)
        if args.output.is_dir():
            dump(args.output / "run-state.json", state)

    def refresh():
        progress = read(args.output / "progress.json", {})
        for key in [
            "phase",
            "active_episode",
            "latest_policy_version",
            "latest_checkpoint",
            "updates_completed",
            "evaluation_rounds",
            "evaluation_episodes_completed",
            "trained_role_calls",
            "last_update",
            "stop_reason",
            "learning_rate",
            "baseline_mean_score",
            "last_eval_episode",
            "no_update_streak",
            "driver_failure_streak",
            "kl_updates_completed",
            "sft_updates_completed",
            "startup_sft_attempts",
            "last_startup_validation",
            "last_sft_update",
            "startup_reward_config",
            "kl_control",
            "reference_policy_version",
        ]:
            if key in progress:
                state[key] = progress[key]
        state["rollouts_completed"] = progress.get("next_episode", 0)
        best = read(args.output / "best.json")
        if best:
            state["best"] = {
                k: best[k]
                for k in ["policy_version", "mean_score", "checkpoint", "episode"]
            }
        state["learner_heartbeat_utc"] = progress.get("heartbeat_utc")
        return progress

    def stop(sig, frame):
        nonlocal stopping_since
        state["stop_requested"] = True
        stopping_since = stopping_since or time.time()
        if child is not None and child.poll() is None:
            child.send_signal(signal.SIGINT)

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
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
            "training.joint_long",
            "--config",
            str(args.config),
            "--out",
            str(args.output),
            "--resume",
            str(args.resume),
            "--model",
            str(args.model),
            "--started-unix",
            str(started),
            "--deadline-unix",
            str(deadline),
        ]
        if args.resume_run:
            command.append("--resume-run")
        if args.continue_from_run:
            command.extend(["--continue-from-run", str(args.continue_from_run)])
        state["command"] = command
        if state.get("stop_requested"):
            state.update(status="stopped", phase="stopped_before_launch")
            save()
            return
        args.log.parent.mkdir(parents=True, exist_ok=True)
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
            last_change = time.time()
            last_heartbeat = None
            while child.poll() is None:
                progress = refresh()
                heartbeat = progress.get("heartbeat_utc")
                if heartbeat != last_heartbeat:
                    last_heartbeat, last_change = heartbeat, time.time()
                now = time.time()
                if stopping_since is None and (
                    now >= deadline or now - last_change > 1800
                ):
                    state["supervisor_stop_reason"] = (
                        "wall_deadline" if now >= deadline else "learner_stall_guard"
                    )
                    stopping_since = now
                    child.send_signal(signal.SIGINT)
                if stopping_since is not None and now - stopping_since > 600:
                    os.killpg(child.pid, signal.SIGKILL)
                    state["forced_stop"] = True
                save()
                time.sleep(10)
        refresh()
        summary = read(args.output / "summary.json")
        reason = summary.get("stop_reason") if summary else None
        state.update(
            training_active=False,
            active_episode=None,
            returncode=child.returncode,
            status="failed"
            if child.returncode != 0 or not summary
            else "complete"
            if reason in {"wall_budget", "episode_cap"}
            else "stopped"
            if reason == "user_stop"
            else "stopped_safety",
            phase="finished",
            finished_at_utc=datetime.datetime.now(datetime.UTC).isoformat(),
        )
        if summary:
            state["summary"] = {
                k: summary.get(k)
                for k in [
                    "stop_reason",
                    "next_episode",
                    "updates_completed",
                    "trained_role_calls",
                    "latest_checkpoint",
                    "baseline_mean_score",
                    "evaluation_rounds",
                ]
            }
        save()
    except BaseException as exc:
        if child is not None and child.poll() is None:
            child.send_signal(signal.SIGINT)
            try:
                child.wait(timeout=600)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
        state.update(status="failed", training_active=False, error=repr(exc))
        save()
        raise
    finally:
        lock.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--config", type=Path, default=ROOT / "config/joint_official_startup_v4.json"
    )
    p.add_argument(
        "--resume", type=Path, default=ROOT / "runs/joint-official-main-v2/final"
    )
    p.add_argument(
        "--output", type=Path, default=ROOT / "runs/joint-official-startup-v4"
    )
    p.add_argument("--model", type=Path, default=ROOT / ".tools/models/Qwen3.5-4B")
    p.add_argument(
        "--python", type=Path, default=ROOT / ".tools/graph-node-eval-env/bin/python"
    )
    p.add_argument(
        "--log", type=Path, default=ROOT / "data/state/joint_official_startup_v4.log"
    )
    p.add_argument("--gpu", type=int, default=1)
    p.add_argument("--resume-run", action="store_true")
    p.add_argument("--continue-from-run", type=Path)
    run(p.parse_args())


if __name__ == "__main__":
    main()
