"""Bounded owner with at most two source-verified checkpoint resumes."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time

from . import ROOT
from .graph_workflow import dump
from .tool_grpo_long import file_sha


def own(run, cfg):
    protocol = json.loads((run / "protocol.json").read_text())
    deadline = protocol["created_unix"] + cfg["budget_seconds"]
    stop = {"requested": False}
    for sig in [signal.SIGTERM, signal.SIGINT]:
        signal.signal(sig, lambda *_: stop.update(requested=True))
    for attempt in range(cfg["long_run"]["max_restarts"] + 1):
        for name, digest in protocol["source_sha256"].items():
            if file_sha(ROOT / name) != digest:
                raise ValueError("registered source changed before worker start")
        if stop["requested"] or time.time() >= deadline:
            break
        command = [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc_per_node=2",
            "-m",
            "training.tool_grpo_train",
            "--out",
            str(run),
            "--attempt",
            str(attempt),
        ]
        with (run / f"worker-{attempt}.log").open("x") as log:
            child = subprocess.Popen(
                command,
                cwd=ROOT,
                env=os.environ.copy(),
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        while child.poll() is None:
            dump(
                run / "owner-state.json",
                {
                    "status": "running",
                    "pid": os.getpid(),
                    "worker_pid": child.pid,
                    "attempt": attempt,
                    "heartbeat_unix": time.time(),
                    "deadline_unix": deadline,
                    "remaining_s": max(0, deadline - time.time()),
                },
            )
            if stop["requested"] or time.time() > deadline + 120:
                os.killpg(child.pid, signal.SIGTERM)
                try:
                    child.wait(timeout=45)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait()
                dump(
                    run / "owner-state.json",
                    {
                        "status": "stopped",
                        "attempt": attempt,
                        "reason": "owner_stop"
                        if stop["requested"]
                        else "hard_time_budget",
                        "pid": os.getpid(),
                        "worker_pid": child.pid,
                        "returncode": child.returncode,
                        "heartbeat_unix": time.time(),
                    },
                )
                return
            time.sleep(5)
        if child.returncode == 0:
            state = json.loads((run / "run-state.json").read_text())
            if state["status"] != "complete" or state["training_active"]:
                raise ValueError("worker completed without final state")
            dump(
                run / "owner-state.json",
                {
                    "status": "complete",
                    "pid": os.getpid(),
                    "worker_pid": child.pid,
                    "attempt": attempt,
                    "stop_reason": state.get("stop_reason"),
                    "updated_groups": state["updated_groups"],
                    "heartbeat_unix": time.time(),
                },
            )
            return
        state = (
            json.loads((run / "run-state.json").read_text())
            if (run / "run-state.json").exists()
            else {}
        )
        error = str(state.get("error", "worker exit " + str(child.returncode)))
        dump(
            run / f"failure-attempt-{attempt}.json",
            {
                "error": error,
                "returncode": child.returncode,
                "time_unix": time.time(),
                "worker_pid": child.pid,
            },
        )
        critical = any(
            word in error.lower()
            for word in [
                "registered source",
                "frozen",
                "digest mismatch",
                "exclusive-pilot",
                "checkpoint pin",
                "config pin",
                "baseline pin",
                "parent checkpoint",
            ]
        )
        if (
            critical
            or not (run / "latest.json").exists()
            or attempt >= cfg["long_run"]["max_restarts"]
        ):
            dump(
                run / "owner-state.json",
                {
                    "status": "failed",
                    "attempt": attempt,
                    "error": error,
                    "pid": os.getpid(),
                    "heartbeat_unix": time.time(),
                },
            )
            return
        dump(
            run / "owner-state.json",
            {
                "status": "resuming_last_commit",
                "attempt": attempt,
                "last_error": error,
                "heartbeat_unix": time.time(),
            },
        )
    dump(
        run / "owner-state.json",
        {"status": "stopped", "reason": "time_budget", "heartbeat_unix": time.time()},
    )
