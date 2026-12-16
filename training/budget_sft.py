"""Launch the balanced 72h corpus; validated kernels and token-budget minibatches."""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import time

from . import ROOT
from .full_corpus import load, sha256
from .full_sft import plan as old_plan


def plan(data, output, adapter, deadline, smoke=False, resume=None, max_steps=None):
    data = pathlib.Path(data).resolve()
    m = load(data / "manifest.json")
    if m["status"] != "ready" or m["format"] != "gga-balanced-compact-v2":
        raise ValueError("Budget corpus is not ready")
    if sha256(pathlib.Path(m["train"])) != m["train_sha256"]:
        raise ValueError("Training rows changed")
    if (
        sha256(pathlib.Path(m.get("provenance_file", data / "train.provenance.jsonl")))
        != m["provenance_sha256"]
    ):
        raise ValueError("Training provenance changed")
    if not (data / "validation.jsonl").exists():
        raise ValueError("Frozen validation subset not ready")
    cmd, env, info = old_plan(
        ROOT / "data/qwen_sft/full-v1",
        output,
        ROOT / ".tools/models/Qwen3.5-4B",
        adapter,
        resume=resume,
    )

    def arg(k, v):
        k = "--" + k
        if k in cmd:
            cmd[cmd.index(k) + 1] = str(v)
        else:
            cmd.extend([k, str(v)])

    settings = {
        "dataset": "gga-budget-train",
        "val_dataset": "gga-budget-validation",
        "streaming": "false",
        "lazy_tokenize": "false",
        "dataset_shuffle": "false",
        "train_dataloader_shuffle": "true",
        "group_by_length": "true",
        "per_device_train_batch_size": 4,
        "gradient_accumulation_steps": 1 if smoke else 4,
        "dataloader_num_workers": 0 if smoke else 2,
        "dataloader_persistent_workers": "false" if smoke else "true",
        "dataloader_prefetch_factor": "None" if smoke else 2,
        "dataset_num_proc": 1 if smoke else 4,
        "max_steps": max_steps or (12 if smoke else 1000000),
        "warmup_steps": 0 if smoke else 100,
        "eval_strategy": "steps",
        "eval_steps": 6 if smoke else 500,
        "save_steps": 6 if smoke else 500,
        "logging_steps": 1 if smoke else 10,
        "save_total_limit": 2 if smoke else 3,
        "callbacks": "gga_wall_budget",
        "external_plugins": ROOT / "training/budget_plugin.py",
        "load_best_model_at_end": "false" if smoke else "true",
        "metric_for_best_model": "eval_loss",
        "greater_is_better": "false",
    }
    if smoke:
        settings.pop("dataloader_prefetch_factor")
    for k, v in settings.items():
        arg(k, v)
    if "--dataloader_prefetch_factor" in cmd and smoke:
        i = cmd.index("--dataloader_prefetch_factor")
        del cmd[i : i + 2]
    env.update(
        PYTHONPATH=str(ROOT / ".tools/perf-kernels") + os.pathsep + str(ROOT),
        CC=str(ROOT / ".tools/perf-cc"),
        GGA_TOKEN_BUDGET="4096",
        GGA_DEADLINE_UNIX=str(0 if smoke else deadline),
        GGA_FULL_RUN_ID="budgeted:" + str(output),
        GGA_BUDGET_DATA=str(data),
        GGA_BUDGET_SMOKE="1" if smoke else "0",
        TOKENIZERS_PARALLELISM="false",
    )
    if resume:
        env["GGA_RESUME_PATH"] = str(pathlib.Path(resume).resolve())
    env.pop("GGA_FULL_SMOKE", None)
    info.update(
        budget_manifest=str(data / "manifest.json"),
        full_one_pass=False,
        sampling_caps=m["config"],
        budget_manifest_sha256=sha256(data / "manifest.json"),
        deadline_unix=deadline,
        token_budget=4096,
        max_examples_per_gpu_batch=4,
        gradient_accumulation=settings["gradient_accumulation_steps"],
        dataset_rows=m["rows"],
        sampling_policy="source-covering balanced budget; all raw data retained",
        command=cmd,
    )
    return cmd, env, info


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--data", type=pathlib.Path, default=ROOT / "data/qwen_sft/budget-v1"
    )
    p.add_argument("--output", type=pathlib.Path, required=True)
    p.add_argument("--init-adapter", type=pathlib.Path, required=True)
    p.add_argument("--deadline-unix", type=float, default=0)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--resume", type=pathlib.Path)
    p.add_argument("--max-steps", type=int)
    p.add_argument("--run", action="store_true")
    a = p.parse_args()
    deadline = a.deadline_unix
    if not deadline and a.resume and (a.resume / "budget-counts.json").exists():
        deadline = load(a.resume / "budget-counts.json").get("deadline_unix", 0)
    deadline = deadline or time.time() + 72 * 3600
    cmd, env, info = plan(
        a.data, a.output, a.init_adapter, deadline, a.smoke, a.resume, a.max_steps
    )
    print(json.dumps(info, indent=2), flush=True)
    if a.run:
        subprocess.run(cmd, cwd=ROOT, env=env, check=True)


if __name__ == "__main__":
    main()
