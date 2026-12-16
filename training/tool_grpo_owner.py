"""Bounded owner for the authorized two-GPU tool-GRPO pilot."""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from . import ROOT
from .graph_workflow import dump


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    run = args.out.resolve()
    cfg = json.loads((run / "config.json").read_text())
    if cfg.get("long_run"):
        from .tool_grpo_long_owner import own

        return own(run, cfg)
    stop = {"requested": False}
    for sig in [signal.SIGTERM, signal.SIGINT]:
        signal.signal(sig, lambda *_: stop.update(requested=True))
    started = time.time()
    log = (run / "worker.log").open("w")
    child = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc_per_node=2",
            "-m",
            "training.tool_grpo_train",
            "--out",
            str(run),
        ],
        cwd=ROOT,
        env=os.environ.copy(),
        stdout=log,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    log.close()
    try:
        while child.poll() is None:
            dump(
                run / "owner-state.json",
                {
                    "status": "running",
                    "pid": os.getpid(),
                    "worker_pid": child.pid,
                    "heartbeat_unix": time.time(),
                    "wall_s": time.time() - started,
                },
            )
            if stop["requested"] or time.time() - started > cfg["budget_seconds"] + 120:
                os.killpg(child.pid, signal.SIGTERM)
                try:
                    child.wait(timeout=45)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait()
                raise InterruptedError("owner stop or bounded time budget")
            time.sleep(5)
        if child.returncode:
            raise RuntimeError("two-rank worker failed with " + str(child.returncode))
        state = json.loads((run / "run-state.json").read_text())
        if state["status"] != "complete" or state["training_active"]:
            raise ValueError("missing completed training state")
        dump(
            run / "owner-state.json",
            {
                "status": "complete",
                "pid": os.getpid(),
                "worker_pid": child.pid,
                "returncode": 0,
                "heartbeat_unix": time.time(),
                "wall_s": time.time() - started,
            },
        )
    except BaseException as exc:
        if child.poll() is None:
            os.killpg(child.pid, signal.SIGTERM)
            try:
                child.wait(timeout=40)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
        dump(
            run / "owner-state.json",
            {
                "status": "failed",
                "pid": os.getpid(),
                "worker_pid": child.pid,
                "returncode": child.returncode,
                "heartbeat_unix": time.time(),
                "error": repr(exc),
            },
        )
        raise


if __name__ == "__main__":
    main()
