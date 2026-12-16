"""Launch full-corpus streaming LoRA SFT; dry run unless --run is supplied."""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import sys
from importlib.metadata import version

from . import ROOT
from .full_corpus import load, sha256
from .qwen_sft import local_model_source


def plan(data, output, model, adapter, smoke=False, resume=None):
    data, output = pathlib.Path(data).resolve(), pathlib.Path(output).resolve()
    m = load(data / "manifest.json")
    if (
        m["format"] != "gga-audited-full-stream-v1"
        or m["status"] != "ready_for_streaming_conversion"
        or m["sampling_caps"] is not None
    ):
        raise ValueError("Not a full uncapped source manifest")
    root = pathlib.Path(m["root"])
    if (
        sha256(root / "data/curated/catalog.jsonl") != m["catalog_sha256"]
        or sha256(data / "source_disposition.jsonl") != m["source_disposition_sha256"]
    ):
        raise ValueError("Corpus provenance changed")
    source = local_model_source(model, m["model_revision"])
    adapter = pathlib.Path(adapter).resolve()
    for f in ["adapter_model.safetensors", "adapter_config.json"]:
        if not (adapter / f).is_file():
            raise FileNotFoundError(adapter / f)
    if resume:
        resume = pathlib.Path(resume).resolve()
        if not (resume / "trainer_state.json").is_file():
            raise ValueError("Incomplete resume checkpoint")
    elif output.exists():
        raise FileExistsError("Preserve the existing run; use a new output or --resume")
    opts = load(ROOT / ".tools/qwen35-active-recipe-2gpu.json")["swift_args"].copy()
    opts.update(
        streaming=True,
        dataset_shuffle=not smoke,
        shuffle_buffer_size=32,
        max_steps=12 if smoke else 2147483647,
        num_train_epochs=1,
        learning_rate=2e-5,
        warmup_ratio=0.0,
        warmup_steps=0 if smoke else 100,
        lr_scheduler_type="constant_with_warmup",
        max_length=8192,
        gradient_accumulation_steps=1 if smoke else 8,
        dataloader_num_workers=0,
        eval_strategy="steps",
        eval_steps=12 if smoke else 1000,
        save_steps=12 if smoke else 100,
        logging_steps=1 if smoke else 10,
        save_total_limit=1 if smoke else 3,
        callbacks=["gga_full_pass"],
        external_plugins=[str(ROOT / "training/full_corpus_plugin.py")],
        dataset_num_proc=1,
        ignore_data_skip=False,
    )
    args = [
        "--model",
        source,
        "--model_revision",
        m["model_revision"],
        "--use_hf",
        "true",
        "--dataset",
        "gga-full-train",
        "--val_dataset",
        "gga-full-validation#16" if smoke else "gga-full-validation#1024",
        "--output_dir",
        str(output),
        "--adapters",
        str(adapter),
    ]
    if resume:
        args += ["--resume_from_checkpoint", str(resume)]
    for k, v in opts.items():
        args.append("--" + k)
        for item in v if isinstance(v, list) else [v]:
            args.append(
                json.dumps(item) if isinstance(item, (dict, bool)) else str(item)
            )
    command = [
        sys.executable,
        "-u",
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nproc_per_node=2",
        "--module",
        "swift.cli.sft",
        *args,
    ]
    env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": "0,1",
        "NPROC_PER_NODE": "2",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "USE_HUB_KERNELS": "0",
        "HF_HUB_OFFLINE": "1",
        "HF_DATASETS_OFFLINE": "1",
        "TOKENIZERS_PARALLELISM": "false",
        "GGA_FULL_CORPUS_MANIFEST": str(data / "manifest.json"),
    }
    env["GGA_FULL_RUN_ID"] = str(output)
    env.pop("GGA_FULL_SMOKE", None)
    if smoke:
        env["GGA_FULL_SMOKE"] = "1"
    return (
        command,
        env,
        {
            "manifest": str(data / "manifest.json"),
            "manifest_sha256": sha256(data / "manifest.json"),
            "output": str(output),
            "init_adapter": str(adapter),
            "full_one_pass": not smoke,
            "smoke": smoke,
            "sampling_caps": None,
            "native_raw_train_candidate_upper_estimate": m[
                "native_train_action_upper_estimate"
            ],
            "command": command,
            "note": "max_steps is a scheduler sentinel; gga_full_pass stops after finite dataset exhaustion. Source row filtering and auxiliary chunking determine actual counts.",
        },
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=pathlib.Path, default=ROOT / "data/qwen_sft/full-v1")
    p.add_argument("--output", type=pathlib.Path, required=True)
    p.add_argument(
        "--model-path", type=pathlib.Path, default=ROOT / ".tools/models/Qwen3.5-4B"
    )
    p.add_argument("--init-adapter", type=pathlib.Path, required=True)
    p.add_argument("--resume", type=pathlib.Path)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--run", action="store_true")
    a = p.parse_args()
    cmd, env, info = plan(
        a.data, a.output, a.model_path, a.init_adapter, a.smoke, a.resume
    )
    print(json.dumps(info, indent=2), flush=True)
    if a.run:
        if version("ms-swift") != "4.6.2":
            raise RuntimeError("Use the pinned ms-swift runtime")
        subprocess.run(cmd, cwd=ROOT, env=env, check=True)


if __name__ == "__main__":
    main()
