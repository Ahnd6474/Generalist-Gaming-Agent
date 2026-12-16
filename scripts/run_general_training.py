"""Launch the prepared two-GPU learner; use --smoke for a bounded test run."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from training.general_train import preflight


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "runs/general-training-v1")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--resume", type=Path)
    ap.add_argument(
        "--config", type=Path, default=ROOT / "config/general_training_v1.json"
    )
    args = ap.parse_args()
    if args.out.exists():
        raise FileExistsError(
            "run output already exists; resume into a new --out directory"
        )
    if not args.out.resolve().is_relative_to(ROOT):
        raise ValueError("run outputs must stay within this project")
    preflight(args.config)
    python = ROOT / ".tools/graph-node-eval-env/bin/python"
    if not python.is_file():
        raise RuntimeError("pinned ML environment missing")
    cmd = [
        str(python),
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nproc_per_node=2",
        "-m",
        "training.general_train",
        "--config",
        str(args.config),
        "--out",
        str(args.out),
    ]
    if args.smoke:
        cmd.append("--smoke")
    if args.resume:
        cmd += ["--resume", str(args.resume.resolve())]
    env = dict(os.environ)
    env.setdefault("CUDA_VISIBLE_DEVICES", "0,1")
    env["PLAYWRIGHT_BROWSERS_PATH"] = str(ROOT / ".tools/playwright")
    kernels = ROOT / ".tools/perf-kernels"
    compiler = ROOT / ".tools/perf-cc"
    if not (kernels / "fla").exists() or not compiler.exists():
        raise RuntimeError(
            "pinned FLA kernels/compiler missing; use the prepared ML environment"
        )
    env.update(
        PYTHONPATH=str(kernels) + os.pathsep + str(ROOT),
        CC=str(compiler),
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
    raise SystemExit(subprocess.call(cmd, cwd=ROOT, env=env))


if __name__ == "__main__":
    main()
