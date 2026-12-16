"""Prepare a separate node-SFT stage using the already tested Qwen recipe."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

from . import ROOT
from .qwen_sft import local_model_source

REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"


def command(data, validation, adapter, output, model):
    manifest = json.loads((data / "manifest.json").read_text())
    if (
        manifest.get("format") != "gga-graph-nodes-v1"
        or manifest.get("status") != "ready"
    ):
        raise ValueError("prepare node data first")
    for name, digest in manifest["files_sha256"].items():
        if hashlib.sha256((data / name).read_bytes()).hexdigest() != digest:
            raise ValueError("changed dataset")
    if (
        not validation.is_file()
        or validation.resolve() == Path(manifest["train"]).resolve()
    ):
        raise ValueError("provide a separate, frozen held-out validation JSONL")
    if not (adapter / "adapter_model.safetensors").is_file():
        raise ValueError("missing parent adapter")
    if output.exists():
        raise FileExistsError(output)
    model_source = local_model_source(model, REVISION)
    recipe = json.loads((ROOT / "config/qwen35_gui_lora.json").read_text())
    options = dict(recipe["swift_args"])
    options.update(
        learning_rate=1e-5,
        gradient_accumulation_steps=8,
        max_length=8192,
        save_steps=100,
        eval_steps=100,
        save_total_limit=3,
        seed=20261210,
        num_train_epochs=1,
    )
    cmd = [
        sys.executable,
        "-m",
        "swift.cli.sft",
        "--model",
        model_source,
        "--model_revision",
        REVISION,
        "--use_hf",
        "true",
        "--adapters",
        str(adapter),
        "--dataset",
        str(data / "train.jsonl"),
        "--val_dataset",
        str(validation),
        "--output_dir",
        str(output),
        "--external_plugins",
        str(ROOT / "training/graph_node_plugin.py"),
    ]
    for key, value in options.items():
        cmd.append("--" + key)
        for v in value if isinstance(value, list) else [value]:
            cmd.append(
                json.dumps(v)
                if isinstance(v, dict)
                else str(v).lower()
                if isinstance(v, bool)
                else str(v)
            )
    return cmd


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--validation", type=Path, required=True)
    p.add_argument("--adapter", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--model", type=Path, default=ROOT / ".tools/models/Qwen3.5-4B")
    p.add_argument("--run", action="store_true")
    a = p.parse_args()
    cmd = command(a.data, a.validation, a.adapter, a.output, a.model)
    print(
        json.dumps(
            {
                "status": "launching" if a.run else "prepared_not_started",
                "command": cmd,
                "validation_sha256": hashlib.sha256(
                    a.validation.read_bytes()
                ).hexdigest(),
                "note": "One-game weak-teacher pilot. Separate stage; does not change the running 72-hour training.",
            },
            indent=2,
        )
    )
    if a.run:
        env = os.environ.copy()
        env.update(HF_HUB_OFFLINE="1", USE_HUB_KERNELS="0", MAX_PIXELS="393216")
        raise SystemExit(subprocess.run(cmd, cwd=ROOT, env=env, check=False).returncode)


if __name__ == "__main__":
    main()
