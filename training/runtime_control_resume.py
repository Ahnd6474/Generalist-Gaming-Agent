"""Resume completed evaluation cases and share the remaining cases across two free GPUs."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from . import ROOT
from .graph_workflow import dump

LOGGER = logging.getLogger(__name__)


def alive(pid):
    p = Path("/proc") / str(pid) / "stat"
    return p.exists() and p.read_text().split()[2] != "Z"


def require_process(pid, needle):
    p = Path("/proc") / str(pid)
    if (p / "cwd").resolve() != ROOT.resolve() or needle not in (
        p / "cmdline"
    ).read_bytes():
        raise ValueError("owned-process identity mismatch")


def worker(args):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    import torch

    from . import runtime_rollout
    from .fast_grounded_policy import FastGroundedPolicy
    from .joint_policy import parameter_digest
    from .point_head import state_digest
    from .success_sft_eval import RegisteredGameShell

    run = args.out
    manifest = json.loads((run / "control/pending-cases.json").read_text())
    pins = manifest["source_sha256"]
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(0.48)
    p = FastGroundedPolicy(
        ROOT / ".tools/models/Qwen3.5-4B",
        temperature=0.6,
        rank=8,
        max_pixels=65536,
        point_pixels=262144,
    )
    p.restore(ROOT / "runs/general-success-sft-v1/train/final")
    p.load_head(ROOT / "runs/general-success-sft-v1/train/final")
    p.point_enabled = True
    p.optimizer = None
    runtime_rollout.Game = RegisteredGameShell
    cfg = manifest["config"]
    proof, headproof = parameter_digest(p.model), state_digest(p.point_head)
    results = []
    dest = run / "control" / ("resume-shard" + str(args.gpu) + ".json")
    for game, seed in manifest["pending"][args.gpu :: 2]:
        if any(
            hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest
            for name, digest in pins.items()
        ):
            raise ValueError("fixed runtime changed during resumed evaluation")
        cfg["seconds"] = 120 if game in ["general_maze_v1", "blarglike"] else 60
        for name in ["pointer_request", "pointer_call", "pointer_value"]:
            p.__dict__.pop(name, None)
        row, _, _ = runtime_rollout.play_aligned_episode(
            p,
            run / "control",
            cfg,
            game_id=game,
            seed=seed,
            label=game + "-" + str(seed),
            learn=False,
        )
        if (
            row["status"] != "complete"
            or parameter_digest(p.model) != proof
            or state_digest(p.point_head) != headproof
        ):
            raise ValueError("invalid resumed case or changed weights")
        results.append(row)
        p.samples.clear()
        p.calls = []
        dump(dest, {"status": "running", "episodes": results})
    dump(dest, {"status": "complete", "episodes": results, "weights_unchanged": True})


def main(args):
    run = args.out
    tools = ROOT / ".tools/runtime-sft-v2"

    def state(**kw):
        dump(
            run / "owner-state.json",
            {"pid": os.getpid(), "time_unix": time.time(), **kw},
        )

    def handoff(**kw):
        dump(tools / "parallel-control-handoff.json", {"pid": os.getpid(), **kw})

    handoff(status="waiting_for_sft")
    deadline = time.time() + 7200
    while True:
        path = run / "train/progress.json"
        progress = json.loads(path.read_text())
        if progress["status"] == "failed":
            raise RuntimeError("SFT failed; leave existing evaluation alone")
        if progress["status"] == "complete" and not alive(progress["pid"]):
            break
        if time.time() > deadline:
            raise TimeoutError("SFT wait budget")
        time.sleep(3)
    result = json.loads((run / "control/results.json").read_text())
    if result["status"] == "complete" and len(result["episodes"]) == 32:
        handoff(status="not_needed", reason="original owner can continue")
        return
    original = json.loads((run / "owner-state.json").read_text())
    if original["phase"] != "fixed_runtime_control":
        # The training child just exited; let its owner commit the waiting phase.
        for _ in range(10):
            time.sleep(1)
            original = json.loads((run / "owner-state.json").read_text())
            if original.get("phase") == "fixed_runtime_control":
                break
    if original.get("phase") != "fixed_runtime_control":
        raise ValueError("unexpected owner phase")
    dump(run / "owner-before-parallel-control.json", original)
    if alive(original["pid"]):
        require_process(original["pid"], b".tools/runtime-sft-v2/owner.py")
        os.kill(original["pid"], signal.SIGTERM)
    control_owner = json.loads((run / "control-owner.json").read_text())
    if control_owner["status"] != "running":
        raise RuntimeError("control did not remain healthy")
    child = control_owner["child_pid"]
    require_process(child, b"training.runtime_sft_eval")
    cmd = (Path("/proc") / str(child) / "cmdline").read_bytes().split(b"\0")
    if b"--label" not in cmd or cmd[cmd.index(b"--label") + 1] != b"control":
        raise ValueError("not the control worker")
    handoff(
        status="stopping_single_control",
        original_owner=original["pid"],
        control_worker=child,
    )
    os.kill(child, signal.SIGINT)
    until = time.time() + 90
    while alive(child) or alive(control_owner["pid"]):
        if time.time() > until:
            raise TimeoutError("owned evaluation stop timeout")
        time.sleep(2)
    dump(
        run / "control-owner-interrupted.json",
        json.loads((run / "control-owner.json").read_text()),
    )
    prefix_result = json.loads((run / "control/results.json").read_text())
    prefix = prefix_result["episodes"]
    done = {(r["game"], r["seed"]) for r in prefix}
    if len(done) != len(prefix) or any(r["status"] != "complete" for r in prefix):
        raise ValueError("invalid saved evaluation prefix")
    # Interrupted cases are preserved separately; only committed complete rows are reused.
    archive = tools / "interrupted-control"
    for folder in (run / "control").iterdir():
        if not folder.is_dir():
            continue
        ep = folder / "episode.json"
        record = json.loads(ep.read_text()) if ep.exists() else None
        if record and (record["game"], record["seed"]) in done:
            continue
        if not folder.resolve().is_relative_to((run / "control").resolve()):
            raise ValueError("case archive escaped run")
        archive.mkdir(exist_ok=True)
        target = archive / folder.name
        if target.exists():
            raise ValueError("case archive already exists")
        folder.rename(target)
    from .general_games import GAMES

    games = list(GAMES) + [
        "external_2048_v2",
        "off_line",
        "asteroid_capitalist",
        "blarglike",
        "cavebots",
    ]
    cases = [
        (g, s)
        for g in games
        for s in (
            [994001, 994002]
            if g in list(GAMES) + ["external_2048_v2"]
            else [995001, 995002]
        )
    ]
    pending = [case for case in cases if case not in done]
    cfg = json.loads((ROOT / "config/general_training_v1.json").read_text())
    cfg.update(
        train_games=[],
        heldout_games=games,
        train_seeds=[],
        eval_seeds=[994001, 994002, 995001, 995002],
        save_rollout_tensors=False,
        max_decisions=512,
        call_cost=0.00001,
        token_cost=0.0000001,
        time_cost=0.000001,
        invalid_cost=0.001,
        reward_balance={
            "progress_scale": 1,
            "progress_cap": 0.2,
            "stagnation_penalty": 0,
            "stagnation_image_threshold": 0.006,
        },
    )
    cfg["runtime"].update(max_calls=4, max_depth=3, max_tokens=128, max_time_s=30)
    pins = json.loads((run / "control/runtime-protocol.json").read_text())[
        "source_sha256"
    ]
    dump(
        run / "control/pending-cases.json",
        {
            "prefix": prefix,
            "pending": pending,
            "config": cfg,
            "source_sha256": pins,
            "checkpoint": "runs/general-success-sft-v1/train/final",
            "resume_driver_sha256": hashlib.sha256(
                Path(__file__).read_bytes()
            ).hexdigest(),
        },
    )
    env = dict(
        os.environ,
        PYTHONPATH=str(ROOT / ".tools/perf-kernels") + ":" + str(ROOT),
        CC=str(ROOT / ".tools/perf-cc"),
        PLAYWRIGHT_BROWSERS_PATH=str(ROOT / ".tools/playwright"),
        HF_HUB_OFFLINE="1",
        HF_DATASETS_OFFLINE="1",
        USE_TF="0",
        USE_FLAX="0",
        USE_HUB_KERNELS="0",
        OMP_NUM_THREADS="2",
        OPENBLAS_NUM_THREADS="2",
        PYTHONUNBUFFERED="1",
    )
    python = str(ROOT / ".tools/graph-node-eval-env/bin/python")
    processes, logs = [], []
    try:
        for gpu in [0, 1]:
            log = (run / ("control-resumed-gpu" + str(gpu) + ".log")).open("w")
            logs.append(log)
            processes.append(
                subprocess.Popen(
                    [
                        python,
                        "-m",
                        "training.runtime_control_resume",
                        "--worker",
                        "--gpu",
                        str(gpu),
                        "--out",
                        str(run),
                    ],
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            )
        state(
            status="running",
            phase="parallel_control_resume",
            child_pids=[p.pid for p in processes],
        )
        dump(run / "control-owner-before-parallel.json", control_owner)
        dump(
            run / "control-owner.json",
            {
                "status": "running",
                "pid": os.getpid(),
                "child_pids": [p.pid for p in processes],
                "preserved_complete_cases": len(prefix),
                "pending_cases": len(pending),
            },
        )
        while any(p.poll() is None for p in processes):
            if any(p.poll() not in (None, 0) for p in processes):
                raise RuntimeError("resumed control worker failed")
            rows = list(prefix)
            for gpu in [0, 1]:
                path = run / "control" / ("resume-shard" + str(gpu) + ".json")
                if path.exists():
                    rows += json.loads(path.read_text())["episodes"]
            dump(run / "control/results.json", {"status": "running", "episodes": rows})
            time.sleep(3)
        if any(p.returncode != 0 for p in processes):
            raise RuntimeError("resumed control nonzero exit")
        rows = list(prefix)
        for gpu in [0, 1]:
            d = json.loads(
                (run / "control" / ("resume-shard" + str(gpu) + ".json")).read_text()
            )
            if d["status"] != "complete" or not d["weights_unchanged"]:
                raise ValueError("resumed control not complete")
            rows += d["episodes"]
        if {(r["game"], r["seed"]) for r in rows} != set(cases) or len(rows) != 32:
            raise ValueError("resumed control case coverage failed")
        dump(
            run / "control/results.json",
            {
                "status": "complete",
                "episodes": rows,
                "weights_unchanged": True,
                "checkpoint": "runs/general-success-sft-v1/train/final",
                "mode": "same fixed runtime, resumed independent cases",
            },
        )
        dump(
            run / "control-owner.json",
            {
                "status": "complete",
                "pid": os.getpid(),
                "episodes": 32,
                "parallel_resume": True,
            },
        )
    except Exception:
        for child in processes:
            if child.poll() is None:
                child.send_signal(signal.SIGINT)
        raise
    finally:
        for log in logs:
            log.close()
    with (run / "after.log").open("w") as log:
        p = subprocess.Popen(
            [
                python,
                "-m",
                "training.runtime_sft_eval",
                "--checkpoint",
                "runs/runtime-sft-v2/train/final",
                "--label",
                "after",
                "--gpu",
                "1",
                "--out",
                str(run),
            ],
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        state(status="running", phase="after_evaluation", child_pid=p.pid)
        code = p.wait()
    if code:
        raise RuntimeError("after evaluation exit " + str(code))
    state(status="complete", phase="sft_and_evaluation_complete")
    handoff(
        status="complete",
        preserved_complete_cases=len(prefix),
        resumed_cases=len(pending),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--out", type=Path, default=ROOT / "runs/runtime-sft-v2")
    args = ap.parse_args()
    if args.worker:
        worker(args)
    else:
        try:
            main(args)
        except Exception as exc:
            dump(
                args.out / "owner-state.json",
                {"status": "failed", "pid": os.getpid(), "error": repr(exc)},
            )
            dump(
                ROOT / ".tools/runtime-sft-v2/parallel-control-handoff.json",
                {"status": "failed", "error": repr(exc)},
            )
            LOGGER.exception("runtime evaluation continuation failed")
            sys.exit(1)
