"""Isolated graph-node SFT followed by matched browser/router evaluation."""

import hashlib
import json
import os
import subprocess
import time

from . import ROOT
from .graph_node_sft import command
from .graph_workflow import dump

OUT = ROOT / "runs/graph-node-sft-v1"
STATE = ROOT / "data/state/graph_node_sft.json"
PARENT = ROOT / "runs/graph-curriculum-v1/model/adapter"
DATA = ROOT / "data/graph_curriculum/v1/prepared"
MODEL = ROOT / ".tools/models/Qwen3.5-4B"
VALIDATION = ROOT / "data/qwen_sft/budget-v2/validation.jsonl"
ROUTER = ROOT / "runs/graph-curriculum-v1/evaluation/router.json"
EVAL_PYTHON = ROOT / ".tools/graph-node-eval-env/bin/python"
MAIN_FILES = [
    "training/budget_sft.py",
    "training/budget_plugin.py",
    "training/qwen_compat.py",
    "training/qwen_performance.py",
    "training/token_batches.py",
    "training/full_corpus.py",
    "config/training_balanced_72h.json",
    "data/qwen_sft/budget-v2/manifest.json",
]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def override(cmd, key, value):
    option = "--" + key
    if option in cmd:
        cmd[cmd.index(option) + 1] = str(value)
    else:
        cmd.extend([option, str(value)])


def main():
    if OUT.exists():
        raise FileExistsError("use a new run version; do not overwrite")
    if not EVAL_PYTHON.is_file():
        raise RuntimeError("prepare the isolated graph-node-eval-env before SFT")
    subprocess.run(
        [
            str(EVAL_PYTHON),
            "-c",
            "import torch,bitsandbytes,peft,transformers,playwright",
        ],
        cwd=ROOT,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": "1"},
        check=True,
    )
    OUT.mkdir(parents=True)
    state = {
        "status": "preparing",
        "pid": os.getpid(),
        "output": str(OUT),
        "started_unix": time.time(),
        "main_training_modified": False,
        "main_sha256": {f: sha(ROOT / f) for f in MAIN_FILES},
    }
    dump(STATE, state)

    def stage(name, cmd, env):
        state.update(status="running", phase=name)
        dump(STATE, state)
        dump(OUT / (name + "-command.json"), {"command": cmd})
        with (OUT / (name + ".log")).open("w") as log:
            p = subprocess.Popen(
                cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT
            )
            state["child_pid"] = p.pid
            dump(STATE, state)
            code = p.wait()
        if code:
            raise RuntimeError(f"{name} exit {code}; see {OUT / (name + '.log')}")
        state[name + "_completed"] = True
        dump(STATE, state)

    try:
        q = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            cwd=ROOT,
            text=True,
            capture_output=True,
            check=True,
        )
        free = int(q.stdout.splitlines()[1])
        if free < 23 * 1024:
            raise RuntimeError(f"GPU1 free {free}MiB below 23GiB; main job untouched")
        m = json.loads((DATA / "manifest.json").read_text())
        if m["rows"] != 552 or m["verified_failure_correction_rows"] != 22:
            raise ValueError("unexpected prepared data version")
        state.update(
            rows=552,
            corrections_included_once=22,
            epochs=1,
            parent_sha256=sha(PARENT / "adapter_model.safetensors"),
            dataset_manifest_sha256=sha(DATA / "manifest.json"),
            validation_sha256=sha(VALIDATION),
            gpu=1,
            memory_limit_gib=21,
        )
        cmd = command(DATA, VALIDATION, PARENT, OUT / "sft", MODEL)
        for k, v in {
            "external_plugins": ROOT / "training/graph_sft_run_plugin.py",
            "max_pixels": 196608,
            "eval_strategy": "epoch",
            "save_strategy": "epoch",
            "logging_steps": 1,
            "attn_impl": "sdpa",
            "dataloader_num_workers": 0,
        }.items():
            override(cmd, k, v)
        env = os.environ.copy()
        env.update(
            CUDA_VISIBLE_DEVICES="1",
            NPROC_PER_NODE="1",
            HF_HUB_OFFLINE="1",
            USE_HUB_KERNELS="0",
            USE_TF="0",
            USE_FLAX="0",
            OMP_NUM_THREADS="2",
            OPENBLAS_NUM_THREADS="2",
            TOKENIZERS_PARALLELISM="false",
            MAX_PIXELS="196608",
            GGA_GRAPH_MEMORY_GIB="21",
            PYTHONPATH=str(ROOT / ".tools/perf-kernels") + os.pathsep + str(ROOT),
            CC=str(ROOT / ".tools/perf-cc"),
            PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
            PLAYWRIGHT_BROWSERS_PATH=str(ROOT / ".tools/playwright"),
            GGA_EVAL_FLA="1",
        )
        stage("sft", cmd, env)
        ck = list((OUT / "sft").rglob("checkpoint-*/adapter_model.safetensors"))
        if not ck:
            raise RuntimeError("SFT produced no complete adapter")
        adapter = max(ck, key=lambda p: int(p.parent.name.split("-")[-1])).parent
        state.update(
            adapter=str(adapter),
            adapter_sha256=sha(adapter / "adapter_model.safetensors"),
        )
        if state["adapter_sha256"] == state["parent_sha256"]:
            raise RuntimeError("adapter did not change")
        stage(
            "reevaluation",
            [
                str(EVAL_PYTHON),
                "-m",
                "training.graph_sft_reevaluate",
                "--parent",
                str(PARENT),
                "--adapter",
                str(adapter),
                "--model",
                str(MODEL),
                "--prior-router",
                str(ROUTER),
                "--output",
                str(OUT / "evaluation"),
            ],
            env,
        )
        state.update(status="complete", phase="complete", finished_unix=time.time())
    except BaseException as exc:
        state.update(status="failed", error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        state["main_files_unchanged"] = all(
            sha(ROOT / f) == h for f, h in state["main_sha256"].items()
        )
        dump(STATE, state)
        dump(OUT / "state.json", state)


if __name__ == "__main__":
    main()
