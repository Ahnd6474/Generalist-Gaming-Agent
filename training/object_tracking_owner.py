"""Own the bounded SFT and paired evaluation children; never resumes PPO."""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time

from . import ROOT
from .object_tracking_eval import ARMS, save


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--out", type=lambda s: ROOT / s, default=ROOT / "runs/object-tracking-sft-v1"
    )
    args = ap.parse_args()
    run = args.out
    protocol = json.loads((run / "protocol.json").read_text())
    children = {}
    stop = {"requested": False}
    for sig in [signal.SIGTERM, signal.SIGINT]:
        signal.signal(sig, lambda *_: stop.update(requested=True))

    def start(name, module, argv):
        log = (run / (name + ".log")).open("w")
        child = subprocess.Popen(
            [sys.executable, "-m", module, *argv],
            cwd=ROOT,
            env=os.environ.copy(),
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        log.close()
        children[name] = child
        return child

    def status(phase, **extra):
        save(
            run / "owner-state.json",
            dict(
                status=phase,
                pid=os.getpid(),
                heartbeat_unix=time.time(),
                children={
                    n: {"pid": p.pid, "returncode": p.poll()}
                    for n, p in children.items()
                },
                **extra,
            ),
        )

    started = time.time()
    try:
        start(
            "train",
            "training.object_tracking_train",
            [
                "--gpu",
                "1",
                "--out",
                str(run / "train"),
                "--data",
                str(ROOT / protocol["data"]),
                "--steps",
                "96",
            ],
        )
        start(
            "parent",
            "training.object_tracking_eval",
            ["--phase", "parent", "--gpu", "0", "--out", str(run)],
        )
        while True:
            if stop["requested"]:
                raise InterruptedError("owner stop requested")
            if time.time() - started > 10800:
                raise TimeoutError("3-hour experiment guard")
            for name, child in children.items():
                if child.poll() not in (None, 0):
                    raise RuntimeError(name + " failed with " + str(child.returncode))
            if children["train"].poll() == 0 and "candidate1" not in children:
                summary = json.loads((run / "train/summary.json").read_text())
                if summary["status"] != "complete" or summary["policy_version"] != 1272:
                    raise ValueError("wrong final checkpoint")
                start(
                    "candidate1",
                    "training.object_tracking_eval",
                    ["--phase", "candidate", "--gpu", "1", "--out", str(run)],
                )
            if (
                children["parent"].poll() == 0
                and "candidate1" in children
                and "candidate0" not in children
            ):
                queue = json.loads((run / "candidate-queue.json").read_text())
                if any(r["status"] == "pending" for r in queue):
                    start(
                        "candidate0",
                        "training.object_tracking_eval",
                        ["--phase", "candidate", "--gpu", "0", "--out", str(run)],
                    )
            if "candidate1" in children and all(
                c.poll() == 0 for c in children.values()
            ):
                break
            status("running")
            time.sleep(5)

        expected = {(g, s) for g in protocol["games"] for s in protocol["seeds"]}
        for arm in ARMS:
            results = [
                json.loads(p.read_text())
                for p in sorted((run / arm).glob("*.result.json"))
            ]
            episodes = [r["episode"] for r in results]
            if (
                len(episodes) != len(expected)
                or {(r["game"], r["seed"]) for r in episodes} != expected
            ):
                raise ValueError("incomplete arm " + arm)
            for r in results:
                if (
                    r["source_sha256"] != protocol["source_sha256"]
                    or not r["weights_unchanged"]
                    or r["episode"]["status"] != "complete"
                ):
                    raise ValueError("invalid case " + arm)
            for key in [
                "language_sha256",
                "head_sha256",
                "grounding_verified",
                "checkpoint",
            ]:
                if any(r[key] != results[0][key] for r in results):
                    raise ValueError("inconsistent proof " + key)
            save(
                run / arm / "results.json",
                dict(
                    status="complete",
                    episodes=episodes,
                    weights_unchanged=True,
                    source_sha256=protocol["source_sha256"],
                    **{
                        k: results[0][k]
                        for k in [
                            "language_sha256",
                            "head_sha256",
                            "grounding_verified",
                            "checkpoint",
                        ]
                    },
                ),
            )
        status("complete", cases=48, wall_s=time.time() - started)
    except BaseException as exc:
        for child in children.values():
            if child.poll() is None:
                os.killpg(child.pid, signal.SIGTERM)
        for child in children.values():
            try:
                child.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
        status("failed", error=repr(exc))
        raise


if __name__ == "__main__":
    main()
