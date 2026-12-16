"""Isolated Naru joint-RL validation; reuse prepared Torch/CUDA."""

import json
import os
import subprocess
import sys
from pathlib import Path

r = Path(__file__).resolve().parent
subprocess.run(
    [sys.executable, "-m", "venv", "--system-site-packages", str(r / ".runtime")],
    check=True,
)
py = str(r / ".runtime/bin/python")
wheels = list((r / "wheels").glob("*.whl"))
if not wheels or any(
    p.name.startswith(("torch-", "torchvision-", "torchaudio-", "nvidia_"))
    for p in wheels
):
    raise RuntimeError("missing dependency wheel or forbidden Torch/CUDA replacement")
subprocess.run(
    [py, "-m", "pip", "install", "--no-deps", "--no-index", *map(str, wheels)],
    check=True,
)
env = os.environ.copy()
env.update(
    PYTHONPATH=os.pathsep.join(
        [str(r / ".tools/perf-kernels"), str(r / "vendor"), str(r)]
    ),
    CC=str(r / ".tools/perf-cc"),
    USE_TF="0",
    USE_FLAX="0",
    USE_HUB_KERNELS="0",
    HF_HOME=str(r / ".hf-cache"),
    PLAYWRIGHT_BROWSERS_PATH=str(r / ".tools/playwright"),
    OMP_NUM_THREADS="2",
    OPENBLAS_NUM_THREADS="2",
    NPROC_PER_NODE="1",
    TOKENIZERS_PARALLELISM="false",
    PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
)
(r / "out").mkdir(exist_ok=True)
(r / "out/bootstrap.json").write_text(
    json.dumps(
        {
            "python": sys.executable,
            "config": "config/joint_official_smoke.json",
            "torch_installation": "existing school prepared environment",
        }
    )
)
command = [
    py,
    "-m",
    "training.joint_online",
    "--config",
    "config/joint_official_smoke.json",
    "--out",
    "out/experiment",
]
if (r / "resume/policy.json").is_file():
    command += ["--resume", "resume"]
subprocess.run(command, cwd=r, env=env, check=True)
