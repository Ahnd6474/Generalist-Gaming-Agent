"""Bounded real-model ms-swift SFT check, intended for a naru GPU job.

The caller supplies a tiny, verified train/validation sample bundle. This trains
one update per supplied training example and saves an expendable smoke adapter.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("samples"))
    parser.add_argument("--recipe", type=Path, default=Path("recipe.json"))
    parser.add_argument("--output", type=Path, default=Path("out"))
    parser.add_argument("--model-path", type=Path, help="use an already downloaded, revision-attested model")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    report = {"status": "running", "full_training_started": False}
    try:
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("GPU unavailable")
        report["versions"] = {name: version(name) for name in ("torch", "transformers", "peft", "ms-swift", "qwen-vl-utils")}
        if report["versions"]["ms-swift"] != "4.6.2":
            raise RuntimeError("wrong ms-swift runtime")
        report["gpu"] = torch.cuda.get_device_name(0)
        recipe = json.loads(args.recipe.read_text(encoding="utf-8"))
        model = recipe["model"]
        if args.model_path:
            local = args.model_path.resolve()
            index = json.loads((local / "model.safetensors.index.json").read_text())
            names = {"config.json", *index["weight_map"].values()}
            for name in names:
                metadata = local / ".cache/huggingface/download" / (name + ".metadata")
                if not (local / name).is_file() or metadata.read_text().splitlines()[0] != "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a":
                    raise ValueError("local model revision attestation missing")
            model = str(local)
        train = [json.loads(line) for line in (args.data / "train.jsonl").read_text(encoding="utf-8").splitlines()]
        report["examples"] = len(train)
        if not 1 <= len(train) <= 12:
            raise ValueError("smoke batch must contain 1..12 examples")
        for split in ("train", "validation"):
            for line in (args.data / (split + ".jsonl")).read_text(encoding="utf-8").splitlines():
                row = json.loads(line)
                if row["messages"][1]["content"].count("<image>") != len(row.get("images", [])):
                    raise ValueError("smoke image placeholders mismatch")
                for image in row.get("images", []):
                    if not Path(image).is_file():
                        raise FileNotFoundError(image)
        options = recipe["swift_args"] | {
            "per_device_train_batch_size": 1, "gradient_accumulation_steps": 1,
            "max_steps": len(train), "eval_steps": len(train), "save_steps": len(train),
            "logging_steps": 1, "dataloader_num_workers": 0, "dataset_num_proc": 1,
            "attn_impl": "sdpa", "save_total_limit": 1,
        }
        command = [sys.executable, "-m", "swift.cli.sft", "--model", model,
                   "--model_revision", "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
                   "--use_hf", "true", "--dataset", str((args.data / "train.jsonl").resolve()),
                   "--val_dataset", str((args.data / "validation.jsonl").resolve()),
                   "--output_dir", str((args.output / "adapter").resolve())]
        for key, value in options.items():
            command.append("--" + key)
            for part in value if isinstance(value, list) else [value]:
                command.append(json.dumps(part, allow_nan=False) if isinstance(part, dict) else str(part).lower() if isinstance(part, bool) else str(part))
        env = {**os.environ, "NPROC_PER_NODE": "1", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "HF_HUB_DISABLE_PROGRESS_BARS": "1", "TOKENIZERS_PARALLELISM": "false", "USE_HUB_KERNELS": "0"}
        env.setdefault("CUDA_VISIBLE_DEVICES", "0")
        if args.model_path:
            env["HF_HUB_OFFLINE"] = "1"
        report["cuda_visible_devices"] = env["CUDA_VISIBLE_DEVICES"]
        (args.output / "command.json").write_text(json.dumps(command, indent=2))
        with (args.output / "sft.log").open("w", encoding="utf-8") as log:
            process = subprocess.Popen(command, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
            for line in process.stdout:
                log.write(line)
                log.flush()
                print(line, end="", flush=True)
            if process.wait() != 0:
                raise subprocess.CalledProcessError(process.returncode, command)
        states = list((args.output / "adapter").rglob("trainer_state.json"))
        if not states:
            raise RuntimeError("missing trainer state")
        state = json.loads(states[-1].read_text())
        if state["global_step"] != len(train):
            raise RuntimeError("not all smoke updates completed")
        for record in state["log_history"]:
            for key in ("loss", "eval_loss", "grad_norm"):
                if key in record and not math.isfinite(record[key]):
                    raise RuntimeError("nonfinite training metric: " + key)
        from safetensors.torch import load_file

        weights = list((args.output / "adapter").rglob("adapter_model.safetensors"))
        if not weights:
            raise RuntimeError("smoke adapter was not saved")
        tensors = load_file(str(weights[-1]))
        if not tensors or any(not torch.isfinite(tensor).all().item() for tensor in tensors.values()):
            raise RuntimeError("nonfinite adapter weights")
        if any("visual." in key or "vision_tower." in key for key in tensors):
            raise RuntimeError("vision LoRA unexpectedly enabled")
        if not any("lora_B" in key and torch.count_nonzero(tensor).item() > 0 for key, tensor in tensors.items()):
            raise RuntimeError("LoRA B weights were never updated")
        report.update(status="passed", global_step=state["global_step"], metrics=state["log_history"], adapter_tensors=len(tensors))
    except Exception as exc:
        report.update(status="failed", error=type(exc).__name__ + ": " + str(exc))
        raise
    finally:
        (args.output / "result.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
