"""Process-local QLoRA compatibility, progress and bounded additional training."""

import json
import math
import os
import signal
import time
from pathlib import Path

import torch
from swift.callbacks import TrainerCallback, callbacks_map

from training.graph_fast_attention import install
from training.qwen_compat import install_qwen35_position_compat
from training.qwen_performance import install_sparse_logits_compat

torch.cuda.set_per_process_memory_fraction(0.94, 0)
install_qwen35_position_compat()
install_sparse_logits_compat()
print("MORE_KERNELS", install(), flush=True)


class MoreProgress(TrainerCallback):
    def on_train_begin(self, args, state, control, **kwargs):
        self.started = time.time()
        self.interrupted = False
        self.budget = float(os.environ.get("GGA_MORE_BUDGET_S", "4500"))
        self.path = Path(os.environ["GGA_MORE_PROGRESS"])
        self.cast = []
        # Keep frozen large weights at their original BF16 precision. Standard
        # k-bit preparation may promote these to FP32; norms/LoRA stay FP32.
        for name, parameter in kwargs["model"].named_parameters():
            if (
                not parameter.requires_grad
                and parameter.dtype == torch.float32
                and parameter.numel() > 1_000_000
            ):
                parameter.data = parameter.data.to(device="cpu", dtype=torch.bfloat16)
                torch.cuda.empty_cache()
                parameter.data = parameter.data.to(device="cuda:0")
                self.cast.append(name)

        def stop(sig, frame):
            self.interrupted = True

        signal.signal(signal.SIGTERM, stop)
        self.write(state, False)

    def write(self, state, stopping):
        data = {
            "step": state.global_step,
            "epoch": state.epoch,
            "elapsed_s": time.time() - self.started,
            "budget_s": self.budget,
            "budget_stopped": stopping,
            "examples_seen": state.global_step
            * int(os.environ.get("GGA_EXAMPLES_PER_STEP", "8")),
            "peak_reserved_gib": torch.cuda.max_memory_reserved() / 1024**3,
            "large_frozen_weights_kept_bf16": self.cast,
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        p = self.path.with_suffix(".json.tmp")
        p.write_text(json.dumps(data, indent=2))
        p.replace(self.path)
        print("MORE_PROGRESS", json.dumps(data), flush=True)

    def on_step_end(self, args, state, control, **kwargs):
        stop = self.interrupted or time.time() - self.started >= self.budget
        if stop:
            control.should_training_stop = True
            control.should_save = True
            control.should_evaluate = True
        self.write(state, stop)
        return control

    def on_log(self, args, state, control, logs=None, **kwargs):
        for key in ["loss", "grad_norm", "eval_loss"]:
            if key in (logs or {}) and not math.isfinite(float(logs[key])):
                raise FloatingPointError(f"nonfinite {key}")
        return control


callbacks_map["gga_graph_more"] = MoreProgress
