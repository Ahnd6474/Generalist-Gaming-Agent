"""Own two allocated GPUs for synchronous RL; preserve the original run deadline."""

from __future__ import annotations

import argparse
import datetime
import fcntl
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.run_joint_long import budget_times
from scripts.run_joint_main import read, verify_base
from submission.delegation_prompts import PROMPT_VERSION
from training.graph_workflow import dump
from training.joint_online import validate_config
from training.joint_ppo import validate_ppo
from training.long_state import CheckpointSlots, continuation_info


def run(args):
    lock = (ROOT / "data/state/qwen_training.lock").open("a+")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    cfg = validate_config(read(args.config))
    if cfg.get("ppo"):
        validate_ppo(cfg["ppo"])
    gpus = cfg["distributed"]["gpus"]
    if (
        len(gpus) != 2
        or len(set(gpus)) != 2
        or any(type(x) is not int or x < 0 for x in gpus)
    ):
        raise ValueError("two distinct physical GPU indices required")
    if cfg["distributed"]["world_size"] != 2 or cfg["prompt_version"] != PROMPT_VERSION:
        raise ValueError("distributed world/prompt mismatch")
    started, deadline = budget_times(
        args.output, cfg, args.resume_run, time.time(), args.continue_from_run
    )
    if args.continue_from_run:
        args.resume = continuation_info(args.continue_from_run, cfg, time.time())[
            "checkpoint"
        ]
    elif args.resume_run:
        committed = CheckpointSlots(args.output).load()
        if committed is None:
            raise ValueError("resume requires a committed checkpoint")
        args.resume = committed["checkpoint"]
    parent = read(args.resume / "policy.json")
    if not parent or not (args.resume / "learner.pt").exists():
        raise ValueError("complete parent checkpoint required")
    for key in ["rank", "temperature", "max_pixels"]:
        if parent[key] != cfg[key]:
            raise ValueError("parent hyperparameter mismatch")
    state = {
        "status": "starting",
        "pipeline": "joint_official_synchronous_parallel_ppo"
        if cfg.get("ppo")
        else "joint_official_synchronous_parallel_rl",
        "algorithm": "PPO-Clip" if cfg.get("ppo") else "REINFORCE",
        "ppo_control": cfg.get("ppo"),
        "phase": "verifying_local_base",
        "training_active": False,
        "supervisor_pid": os.getpid(),
        "output": str(args.output),
        "config": str(args.config),
        "resume": str(args.resume),
        "initial_policy_version": parent["policy_version"],
        "initial_trainable_sha256": parent["trainable_sha256"],
        "world_size": 2,
        "gpu_indices": gpus,
        "kl_control": cfg["kl"],
        "reference_policy_version": 71,
        "started_unix": started,
        "deadline_unix": deadline,
        "budget_hours": cfg["budget_hours"],
        "started_at_utc": datetime.datetime.fromtimestamp(
            started, datetime.UTC
        ).isoformat(),
        "deadline_at_utc": datetime.datetime.fromtimestamp(
            deadline, datetime.UTC
        ).isoformat(),
        "continued_from_run": str(args.continue_from_run)
        if args.continue_from_run
        else None,
    }
    workers = []
    logs = []
    stop_since = None

    def save():
        state["heartbeat_utc"] = datetime.datetime.now(datetime.UTC).isoformat()
        state["remaining_seconds"] = max(0, deadline - time.time())
        for name in [
            "joint_official_ppo.json",
            "joint_official_parallel.json",
            "joint_official_long.json",
            "joint_official_main.json",
            "qwen_training.json",
        ]:
            dump(ROOT / "data/state" / name, state)
        if args.output.is_dir():
            dump(args.output / "run-state.json", state)

    def stop(sig, frame):
        nonlocal stop_since
        state["stop_requested"] = True
        stop_since = stop_since or time.time()
        for p in workers:
            if p.poll() is None:
                p.send_signal(signal.SIGINT)

    def refresh():
        progress = read(args.output / "progress.json", {})
        for key in [
            "phase",
            "latest_policy_version",
            "latest_checkpoint",
            "updates_completed",
            "kl_updates_completed",
            "sft_updates_completed",
            "distributed_updates_completed",
            "ppo_updates_completed",
            "ppo_optimizer_steps_completed",
            "auxiliary_optimizer_steps_completed",
            "last_update",
            "last_sft_update",
            "startup_sft_attempts",
            "last_startup_validation",
            "startup_reward_config",
            "trained_role_calls",
            "evaluation_rounds",
            "evaluation_episodes_completed",
            "last_eval_episode",
            "baseline_mean_score",
            "no_update_streak",
            "driver_failure_streak",
            "stop_reason",
            "error",
            "replica_weights_sha256",
            "replica_optimizer_sha256",
            "rank_layout",
        ]:
            if key in progress:
                state[key] = progress[key]
        state["rollouts_completed"] = progress.get("next_episode", 0)
        rank_states = [
            read(args.output / f"rank-{i}" / "status.json", {}) for i in range(2)
        ]
        state["workers"] = rank_states
        state["active_episodes"] = [
            x["active_episode"] for x in rank_states if x.get("active_episode")
        ]
        state["active_episode"] = (
            state["active_episodes"][0] if state["active_episodes"] else None
        )
        state["learner_heartbeat_utc"] = progress.get("heartbeat_utc")
        best = read(args.output / "best.json")
        if best:
            state["best"] = {
                k: best[k]
                for k in ["policy_version", "mean_score", "checkpoint", "episode"]
            }

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    save()
    try:
        state["local_base_proof"] = verify_base(args.model)
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        for rank, gpu in enumerate(gpus):
            env = os.environ.copy()
            for key in [
                "WORLD_SIZE",
                "RANK",
                "LOCAL_RANK",
                "MASTER_ADDR",
                "MASTER_PORT",
            ]:
                env.pop(key, None)
            env.update(
                CUDA_VISIBLE_DEVICES=str(gpu),
                RANK=str(rank),
                LOCAL_RANK="0",
                WORLD_SIZE="2",
                MASTER_ADDR="127.0.0.1",
                MASTER_PORT=str(port),
                GGA_PHYSICAL_GPU=str(gpu),
                PYTHONPATH=os.pathsep.join(
                    [str(ROOT / ".tools/perf-kernels"), str(ROOT)]
                ),
                CC=str(ROOT / ".tools/perf-cc"),
                USE_TF="0",
                USE_FLAX="0",
                USE_HUB_KERNELS="0",
                HF_HUB_OFFLINE="1",
                HF_DATASETS_OFFLINE="1",
                PLAYWRIGHT_BROWSERS_PATH=str(ROOT / ".tools/playwright"),
                OMP_NUM_THREADS="2",
                OPENBLAS_NUM_THREADS="2",
                TOKENIZERS_PARALLELISM="false",
                PYTHONUNBUFFERED="1",
                PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
            )
            log_path = Path(str(args.log_prefix) + f"_rank{rank}.log")
            log_path.parent.mkdir(parents=True, exist_ok=True)
            logs.append(log_path)
            command = [
                str(args.python),
                "-u",
                "-m",
                "training.joint_parallel",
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
            with log_path.open("a") as log:
                p = subprocess.Popen(
                    command,
                    cwd=ROOT,
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            workers.append(p)
        state.update(
            status="running",
            training_active=True,
            child_pid=workers[0].pid,
            child_pids=[p.pid for p in workers],
            rank_pids={str(i): p.pid for i, p in enumerate(workers)},
            logs=[str(x) for x in logs],
            log=str(logs[0]),
        )
        save()
        last_activity = time.time()
        while any(p.poll() is None for p in workers):
            refresh()
            now = time.time()
            paths = [
                *logs,
                args.output / "progress.json",
                args.output / "rank-0/status.json",
                args.output / "rank-1/status.json",
            ]
            last_activity = max(
                [last_activity, *[p.stat().st_mtime for p in paths if p.exists()]]
            )
            failed = [i for i, p in enumerate(workers) if p.poll() not in {None, 0}]
            if stop_since is None and (
                failed or now >= deadline or now - last_activity > 1800
            ):
                state["supervisor_stop_reason"] = (
                    "worker_failed"
                    if failed
                    else "wall_deadline"
                    if now >= deadline
                    else "learner_stall_guard"
                )
                stop_since = now
                for p in workers:
                    if p.poll() is None:
                        p.send_signal(signal.SIGINT)
            grace = 30 if failed else 600
            if stop_since is not None and now - stop_since > grace:
                for p in workers:
                    if p.poll() is None:
                        os.killpg(p.pid, signal.SIGKILL)
                state["forced_stop"] = True
            save()
            time.sleep(3)
        refresh()
        summary = read(args.output / "summary.json")
        reason = summary.get("stop_reason") if summary else None
        codes = [p.returncode for p in workers]
        state.update(
            returncodes=codes,
            training_active=False,
            active_episode=None,
            active_episodes=[],
            status="failed"
            if any(c != 0 for c in codes) or not summary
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
                    "next_episode",
                    "updates_completed",
                    "distributed_updates_completed",
                    "stop_reason",
                    "latest_checkpoint",
                ]
            }
        save()
    except BaseException as exc:
        for p in workers:
            if p.poll() is None:
                os.killpg(p.pid, signal.SIGKILL)
                p.wait()
        state.update(status="failed", training_active=False, error=repr(exc))
        save()
        raise
    finally:
        lock.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--config", type=Path, default=ROOT / "config/joint_official_parallel_v1.json"
    )
    p.add_argument(
        "--resume", type=Path, default=ROOT / "runs/joint-official-main-v2/final"
    )
    p.add_argument(
        "--output", type=Path, default=ROOT / "runs/joint-official-parallel-v1"
    )
    p.add_argument("--model", type=Path, default=ROOT / ".tools/models/Qwen3.5-4B")
    p.add_argument(
        "--python", type=Path, default=ROOT / ".tools/graph-node-eval-env/bin/python"
    )
    p.add_argument(
        "--log-prefix",
        type=Path,
        default=ROOT / "data/state/joint_official_parallel_v1",
    )
    p.add_argument("--continue-from-run", type=Path)
    p.add_argument("--resume-run", action="store_true")
    run(p.parse_args())


if __name__ == "__main__":
    main()
