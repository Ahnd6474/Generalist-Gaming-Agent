"""Use prepared system Torch; install only small evaluation dependencies in a job-local venv."""

import os
import subprocess
import sys
from pathlib import Path

root = Path(__file__).resolve().parent
phase = sys.argv[1] if len(sys.argv) > 1 else "all"


def run(cmd, **kwargs):
    subprocess.run(cmd, check=True, **kwargs)


run([sys.executable, "-m", "venv", "--system-site-packages", str(root / ".runtime")])
py = str(root / ".runtime/bin/python")
wheels = sorted((root / "wheels").glob("*.whl"))
if not wheels:
    raise RuntimeError("offline dependency wheelhouse missing")
if any(
    p.name.startswith(("torch-", "torchvision-", "torchaudio-", "nvidia_"))
    for p in wheels
):
    raise RuntimeError("do not reinstall prepared Torch/CUDA")
run(
    [
        py,
        "-m",
        "pip",
        "install",
        "--no-deps",
        "--no-index",
        "--ignore-installed",
        *[str(p) for p in wheels],
    ]
)
env = os.environ.copy()

if (root / ".tools/perf-kernels").is_dir():
    env.update(
        PYTHONPATH=str(root / ".tools/perf-kernels")
        + os.pathsep
        + env.get("PYTHONPATH", ""),
        CC=str(root / ".tools/perf-cc"),
        GGA_EVAL_FLA="1",
        PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
    )
env.update(
    PLAYWRIGHT_BROWSERS_PATH=str(root / ".tools/playwright"),
    USE_HUB_KERNELS="0",
    USE_TF="0",
    USE_FLAX="0",
    HF_HUB_OFFLINE="0",
    HF_DATASETS_OFFLINE="0",
    OMP_NUM_THREADS="4",
    OPENBLAS_NUM_THREADS="4",
    TOKENIZERS_PARALLELISM="false",
    HF_HOME=str(root / ".hf-cache"),
)
# Download only the frozen public base-model snapshot, not the original game corpus.
run(
    [
        py,
        "-m",
        "training.graph_workflow",
        "--adapter",
        str(root / "model/adapter"),
        "--model",
        "Qwen/Qwen3.5-4B",
        "--revision",
        "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
        "--output",
        str(root / "out"),
        "--phase",
        phase,
        "--seconds",
        "45",
        "--router-episodes",
        "6",
        "--correction-steps",
        "48",
    ],
    cwd=root,
    env=env,
)
if (root / "out/node-data").exists():
    run(
        [
            py,
            "-m",
            "training.graph_nodes",
            "--data",
            str(root / "out/node-data"),
            "--output",
            str(root / "out/node-prepared"),
        ],
        cwd=root,
        env=env,
    )
run(
    [py, "-m", "training.graph_assessment", "--data", str(root / "out")],
    cwd=root,
    env=env,
)
out = root / "out"
run(
    [
        py,
        "-c",
        """import json,platform,torch
from importlib.metadata import version
from pathlib import Path
Path('out/environment.json').write_text(json.dumps({
'python':platform.python_version(),'torch':torch.__version__,'gpu':torch.cuda.get_device_name(0),
'versions':{m:version(m) for m in ['transformers','peft','bitsandbytes','playwright']}},
indent=2))""",
    ],
    cwd=root,
    env=env,
)
print("GRAPH_WORKFLOW_COMPLETE", flush=True)
