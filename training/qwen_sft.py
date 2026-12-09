"""Prepare (default) or explicitly run a pinned ms-swift LoRA action-SFT recipe."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from importlib import metadata
from pathlib import Path

from . import ROOT
from .qwen_data import MODEL, read_json, verify


def local_model_source(path, revision):
    local = Path(path).resolve(strict=True)
    index = read_json(local / "model.safetensors.index.json")
    for name in {"config.json", *index["weight_map"].values()}:
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("unsafe model index path")
        item = (local / relative).resolve(strict=True)
        if not item.is_relative_to(local):
            raise ValueError("model index escapes snapshot")
        proof = local / ".cache/huggingface/download" / (name + ".metadata")
        if proof.read_text(encoding="utf-8").splitlines()[0] != revision:
            raise ValueError("local model revision attestation mismatch")
    return str(local)


def prepare(data, output, recipe, stage="policy", *, model_path=None):
    data, output = Path(data).resolve(), Path(output).resolve()
    manifest = read_json(data / "manifest.json")
    if manifest.get("format") == "gga-qwen-native-mixture-v1":
        from .native_data import verify as verify_native

        if stage not in {"policy", "inverse"}:
            raise ValueError("unknown native curriculum stage")
        checks = verify_native(data)
        train_file, validation_file = (
            stage + ".train.jsonl",
            stage + ".validation.jsonl",
        )
    else:
        if stage != "policy":
            raise ValueError("GUI data has no inverse-dynamics stage")
        checks = verify(data)
        train_file, validation_file = "train.jsonl", "validation.jsonl"
    if manifest["model"] != MODEL:
        raise ValueError("wrong model dataset")
    config = read_json(recipe)
    expected = {
        "tuner_type": "lora",
        "freeze_vit": True,
        "freeze_aligner": True,
        "freeze_llm": False,
        "split_dataset_ratio": 0,
        "truncation_strategy": "delete",
        "add_non_thinking_prefix": True,
    }
    if config.get("model") != MODEL or config.get("framework") != "ms-swift":
        raise ValueError("unexpected training recipe")
    options = config["swift_args"]
    if any(options.get(key) != value for key, value in expected.items()):
        raise ValueError(
            "recipe must preserve language-only LoRA, held-out split and image-token policy"
        )
    if not isinstance(config.get("framework_version"), str):
        raise TypeError("pin the framework version")
    if {
        "model",
        "model_revision",
        "dataset",
        "val_dataset",
        "output_dir",
        "resume_from_checkpoint",
        "adapters",
    } & options.keys():
        raise ValueError(
            "data/model/output paths are controlled by the verified dataset"
        )
    model_source = (
        local_model_source(model_path, manifest["model_revision"])
        if model_path is not None
        else MODEL
    )
    argv = [
        "swift",
        "sft",
        "--model",
        model_source,
        "--model_revision",
        manifest["model_revision"],
        "--use_hf",
        "true",
        "--dataset",
        str(data / train_file),
        "--val_dataset",
        str(data / validation_file),
        "--output_dir",
        str(output),
    ]
    for name, value in options.items():
        if not name.replace("_", "").isalnum():
            raise ValueError("invalid training option")
        values = value if isinstance(value, list) else [value]
        argv.append("--" + name)
        argv.extend(
            json.dumps(v, allow_nan=False)
            if isinstance(v, dict)
            else str(v).lower()
            if isinstance(v, bool)
            else str(v)
            for v in values
        )
    return {
        "stage": stage + " action SFT",
        "model_source": model_source,
        "checks": checks,
        "argv": argv,
        "framework": config["framework"],
        "framework_version": config["framework_version"],
        "model_revision": manifest["model_revision"],
        "environment_defaults": {
            "CUDA_VISIBLE_DEVICES": "0",
            "NPROC_PER_NODE": "1",
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "USE_HUB_KERNELS": "0",
        },
        "training_started": False,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "runs/qwen35-gui-lora")
    parser.add_argument(
        "--recipe", type=Path, default=ROOT / "config/qwen35_gui_lora.json"
    )
    parser.add_argument(
        "--run",
        action="store_true",
        help="explicitly download/load model and start GPU training",
    )
    parser.add_argument("--resume", type=Path)
    parser.add_argument(
        "--model-path", type=Path, help="revision-attested local HF snapshot"
    )
    parser.add_argument("--stage", choices=["policy", "inverse"], default="policy")
    parser.add_argument(
        "--init-adapter", type=Path, help="continue a previous curriculum LoRA adapter"
    )
    args = parser.parse_args(argv)
    plan = prepare(
        args.data, args.output, args.recipe, args.stage, model_path=args.model_path
    )
    if args.init_adapter:
        if args.resume:
            raise ValueError("choose --resume or --init-adapter")
        adapter = args.init_adapter.resolve()
        if (
            not (adapter / "adapter_config.json").is_file()
            or not (adapter / "adapter_model.safetensors").is_file()
        ):
            raise ValueError("initial LoRA adapter files missing")
        plan["argv"].extend(["--adapters", str(adapter)])
    if args.resume:
        if not args.resume.is_dir():
            raise ValueError("resume checkpoint directory missing")
        plan["argv"].extend(["--resume_from_checkpoint", str(args.resume.resolve())])
    if not args.run:
        print(json.dumps(plan, indent=2))
        return
    try:
        installed = metadata.version("ms-swift")
    except metadata.PackageNotFoundError:
        raise RuntimeError(
            "Install ms-swift=="
            + plan["framework_version"]
            + " in a dedicated CUDA environment"
        ) from None
    if installed != plan["framework_version"]:
        raise RuntimeError(
            "Use the pinned ms-swift version: " + plan["framework_version"]
        )
    env = dict(os.environ)
    for key, value in plan["environment_defaults"].items():
        env.setdefault(key, value)
    processes = int(env["NPROC_PER_NODE"])
    if processes < 1:
        raise ValueError("NPROC_PER_NODE must be positive")
    if processes > 1 and int(env.get("WORLD_SIZE", "1")) == 1:
        command = [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            f"--nproc_per_node={processes}",
            "--module",
            "swift.cli.sft",
            *plan["argv"][2:],
        ]
    else:
        command = [sys.executable, "-m", "swift.cli.sft", *plan["argv"][2:]]
    subprocess.run(command, cwd=ROOT, env=env, check=True)


if __name__ == "__main__":
    main()
