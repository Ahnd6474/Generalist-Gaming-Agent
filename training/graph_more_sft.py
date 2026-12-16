"""Additional mixed graph/GUI QLoRA on an isolated naru GPU, then matched evaluation."""

import hashlib
import json
import os
import subprocess
import sys
import time

from . import ROOT
from .graph_workflow import dump

REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
OUT = ROOT / "out"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    import torch
    from huggingface_hub import snapshot_download

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("this run requires a BF16-capable isolated GPU")
    OUT.mkdir(exist_ok=True)
    state = {
        "status": "initializing",
        "phase": "runtime",
        "started_unix": time.time(),
        "gpu": torch.cuda.get_device_name(0),
        "gpu_memory": torch.cuda.get_device_properties(0).total_memory,
        "target_epochs": 2,
        "parent_sha256": sha(ROOT / "model/adapter/adapter_model.safetensors"),
        "rows": 1104,
        "rows_by_kind": {"graph": 552, "gui_anchor": 552},
    }
    dump(OUT / "state.json", state)
    try:
        proof = json.loads((ROOT / "input-manifest.json").read_text())
        for name, digest in proof["files_sha256"].items():
            if sha(ROOT / name) != digest:
                raise ValueError("changed bundle file " + name)
        model = snapshot_download(
            "Qwen/Qwen3.5-4B",
            revision=REVISION,
            cache_dir=str(ROOT / ".hf-cache"),
            allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja"],
        )
        state["base_snapshot"] = model
        recipe = json.loads((ROOT / "config/qwen35_gui_lora.json").read_text())[
            "swift_args"
        ]
        common = recipe | {
            "learning_rate": 5e-6,
            "gradient_accumulation_steps": 4,
            "per_device_train_batch_size": 2,
            "max_length": 8192,
            "max_pixels": 196608,
            "num_train_epochs": 2,
            "save_steps": 138,
            "eval_steps": 138,
            "eval_strategy": "steps",
            "save_strategy": "steps",
            "save_total_limit": 2,
            "logging_steps": 1,
            "dataloader_num_workers": 0,
            "attn_impl": "sdpa",
            "seed": 20261210,
            "quant_method": "bnb",
            "quant_bits": 4,
            "bnb_4bit_compute_dtype": "bfloat16",
            "bnb_4bit_quant_type": "nf4",
            "bnb_4bit_use_double_quant": True,
            "callbacks": ["gga_graph_more"],
        }

        def command(options, data, output, validation=None):
            cmd = [
                sys.executable,
                "-m",
                "swift.cli.sft",
                "--model",
                model,
                "--model_revision",
                REVISION,
                "--use_hf",
                "true",
                "--adapters",
                str(ROOT / "model/adapter"),
                "--dataset",
                str(data),
                "--output_dir",
                str(output),
                "--external_plugins",
                str(ROOT / "training/graph_more_plugin.py"),
            ]
            if validation:
                cmd += ["--val_dataset", str(validation)]
            for k, v in options.items():
                cmd.append("--" + k)
                for x in v if isinstance(v, list) else [v]:
                    cmd.append(
                        json.dumps(x)
                        if isinstance(x, dict)
                        else str(x).lower()
                        if isinstance(x, bool)
                        else str(x)
                    )
            return cmd

        def run(name, cmd, env):
            state.update(status="running", phase=name)
            dump(OUT / "state.json", state)
            dump(OUT / (name + "-command.json"), {"command": cmd})
            with (OUT / (name + ".log")).open("w") as log:
                print("STAGE_START", name, flush=True)
                process = subprocess.Popen(
                    cmd,
                    cwd=ROOT,
                    env=env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                )
                state["child_pid"] = process.pid
                dump(OUT / "state.json", state)
                for line in process.stdout:
                    log.write(line)
                    log.flush()
                    print(line, end="", flush=True)
                return process.wait()

        env = os.environ.copy()
        env.update(
            HF_HUB_OFFLINE="1",
            USE_HUB_KERNELS="0",
            USE_TF="0",
            USE_FLAX="0",
            MAX_PIXELS="196608",
            IMAGE_MAX_TOKEN_NUM="192",
            OMP_NUM_THREADS="2",
            OPENBLAS_NUM_THREADS="2",
            TOKENIZERS_PARALLELISM="false",
            GGA_MORE_PROGRESS=str(OUT / "probe-progress.json"),
            GGA_MORE_BUDGET_S="300",
            GGA_EXAMPLES_PER_STEP="2",
        )
        probe = common | {
            "max_steps": 2,
            "gradient_accumulation_steps": 1,
            "num_train_epochs": 1,
            "save_strategy": "no",
            "eval_strategy": "no",
            "do_eval": False,
            "warmup_ratio": 0,
        }
        code = run(
            "batch2-probe",
            command(probe, ROOT / "data/probe.jsonl", OUT / "probe"),
            env,
        )
        if code:
            log = (OUT / "batch2-probe.log").read_text()
            if not any(x in log for x in ["CUDA out of memory", "OutOfMemoryError"]):
                raise RuntimeError("batch2 probe failed; inspect log")
            common.update(per_device_train_batch_size=1, gradient_accumulation_steps=8)
            state["batch_probe"] = "batch2_oom_fallback_batch1"
        else:
            probe_progress = json.loads((OUT / "probe-progress.json").read_text())
            if probe_progress["step"] != 2:
                raise RuntimeError("batch probe did not complete exactly two updates")
            state["batch_probe"] = "batch2_two_updates_passed"
        env.update(
            GGA_MORE_PROGRESS=str(OUT / "progress.json"),
            GGA_MORE_BUDGET_S="4500",
            GGA_EXAMPLES_PER_STEP="8",
        )
        assert (
            sha(ROOT / "model/adapter/adapter_model.safetensors")
            == state["parent_sha256"]
        )
        code = run(
            "sft",
            command(
                common,
                ROOT / "data/mixed/train.jsonl",
                OUT / "sft",
                ROOT / "data/validation.jsonl",
            ),
            env,
        )
        if code:
            raise RuntimeError(f"SFT exit {code}")
        ck = list((OUT / "sft").rglob("checkpoint-*/adapter_model.safetensors"))
        if not ck:
            raise RuntimeError("no SFT checkpoint")
        adapter = max(ck, key=lambda p: int(p.parent.name.split("-")[-1])).parent
        state.update(
            sft_completed=True,
            adapter=str(adapter),
            adapter_sha256=sha(adapter / "adapter_model.safetensors"),
        )
        progress = json.loads((OUT / "progress.json").read_text())
        state["sft_progress"] = progress
        if progress["step"] < 2 or state["adapter_sha256"] == state["parent_sha256"]:
            raise RuntimeError("no meaningful weight updates")
        eval_env = env | {"GGA_EVAL_FLA": "1"}
        code = run(
            "evaluation",
            [
                sys.executable,
                "-m",
                "training.graph_sft_reevaluate",
                "--parent",
                str(ROOT / "model/adapter"),
                "--adapter",
                str(adapter),
                "--model",
                model,
                "--prior-router",
                str(ROOT / "model/router.json"),
                "--output",
                str(OUT / "evaluation"),
            ],
            eval_env,
        )
        if code:
            raise RuntimeError(f"evaluation exit {code}")
        state.update(status="complete", phase="complete", finished_unix=time.time())
    except BaseException as exc:
        state.update(status="failed", error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        dump(OUT / "state.json", state)


if __name__ == "__main__":
    main()
