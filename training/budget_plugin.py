"""Opt-in bounded training callback and the validated Qwen optimizations."""

from __future__ import annotations

import json
import os
import pathlib
import signal
import time

import torch
import torch.distributed as dist
from swift.callbacks import TrainerCallback, callbacks_map
from swift.trainers import Seq2SeqTrainer

from training.qwen_compat import install_qwen35_position_compat
from training.qwen_performance import install_sparse_logits_compat
from training.token_batches import install_token_budget_sampler

install_qwen35_position_compat()
install_sparse_logits_compat()
install_token_budget_sampler()
PENDING = [0, 0, 0]
original = Seq2SeqTrainer.get_batch_samples


def batches(self, *a, **kw):
    result = original(self, *a, **kw)
    for row in result[0]:
        labels = row.get("labels")
        if labels is None:
            continue
        PENDING[0] += int(labels.shape[0])
        PENDING[1] += int((labels != -100).sum())
        PENDING[2] += int((labels == 248046).sum())
    return result


Seq2SeqTrainer.get_batch_samples = batches


class WallBudget(TrainerCallback):
    def on_train_begin(self, args, state, control, **kw):
        self.started = time.time()
        self.total = [0, 0, 0]
        self.previous_elapsed = 0.0
        resume = os.environ.get("GGA_RESUME_PATH")
        if resume and (pathlib.Path(resume) / "budget-counts.json").exists():
            old = json.loads((pathlib.Path(resume) / "budget-counts.json").read_text())
            self.total = [
                old["examples_seen"],
                old["supervised_tokens"],
                old["supervised_responses"],
            ]
            self.previous_elapsed = old["elapsed_s"]
        self.stopping = False
        self.deadline = float(os.environ.get("GGA_DEADLINE_UNIX", "0"))
        self.interrupted = False
        self.output = pathlib.Path(args.output_dir)

        def stop(sig, frame):
            self.interrupted = True

        signal.signal(signal.SIGTERM, stop)
        signal.signal(signal.SIGINT, stop)

    def on_step_end(self, args, state, control, **kw):
        device = args.device
        packet = torch.tensor(
            [
                *PENDING,
                int(
                    self.interrupted
                    or (self.deadline > 0 and time.time() >= self.deadline - 300)
                ),
            ],
            dtype=torch.long,
            device=device,
        )
        if dist.is_initialized():
            dist.all_reduce(packet, op=dist.ReduceOp.SUM)
        values = packet.tolist()
        PENDING[:] = [0, 0, 0]
        for i in range(3):
            self.total[i] += values[i]
        if state.global_step == 10:
            control.should_save = True
        if values[3] > 0:
            self.stopping = True
            control.should_training_stop = True
            control.should_save = True
            control.should_evaluate = False
        if state.is_world_process_zero and (
            state.global_step % 10 == 0 or self.stopping
        ):
            self.save(state)
        return control

    def save(self, state):
        elapsed = self.previous_elapsed + time.time() - self.started
        report = {
            "global_step": state.global_step,
            "epoch": state.epoch,
            "elapsed_s": elapsed,
            "deadline_unix": self.deadline,
            "remaining_wall_s": max(0, self.deadline - time.time())
            if self.deadline
            else None,
            "examples_seen": self.total[0],
            "supervised_tokens": self.total[1],
            "supervised_responses": self.total[2],
            "response_targets_per_s": self.total[2] / max(1, elapsed),
            "stopping": self.stopping,
        }
        p = self.output / "budget-progress.json"
        tmp = p.with_suffix(".json.part")
        tmp.write_text(json.dumps(report, indent=2))
        tmp.replace(p)

    def on_save(self, args, state, control, **kw):
        if state.is_world_process_zero:
            self.save(state)
            p = (
                self.output
                / ("checkpoint-" + str(state.global_step))
                / "budget-counts.json"
            )
            p.write_text((self.output / "budget-progress.json").read_text())

    def on_train_end(self, args, state, control, **kw):
        if state.is_world_process_zero:
            self.save(state)


callbacks_map["gga_wall_budget"] = WallBudget

# Load immutable Arrow tables that contain messages, paths and lengths, not pixels.
from datasets import load_from_disk
from swift.dataset import DatasetMeta, register_dataset
from swift.dataset.dataset_meta import BaseDatasetLoader
from swift.pipelines.train.sft import SwiftSft

from training import full_corpus as fc

_CHECKED = set()


class CachedBudgetLoader(BaseDatasetLoader):
    def __init__(self, **kw):
        self.options = kw

    def load(self, dataset_syntax=None, dataset_meta=None, *, use_hf=None):
        root = pathlib.Path(os.environ["GGA_BUDGET_DATA"])
        manifest = fc.load(root / "manifest.json")
        if (
            manifest["status"] != "ready"
            or fc.sha256(root / "cache.json") != manifest["cache_sha256"]
        ):
            raise ValueError("Cached corpus not ready/changed")
        if str(root) not in _CHECKED:
            cache = fc.load(root / "cache.json")
            for relative, expected in cache["files"].items():
                path = (root / "cached" / relative).resolve()
                if (
                    not path.is_relative_to((root / "cached").resolve())
                    or fc.sha256(path) != expected
                ):
                    raise ValueError("Cached length dataset changed")
            _CHECKED.add(str(root))
        name = (
            "train" if dataset_meta.dataset_name == "gga-budget-train" else "validation"
        )
        if os.environ.get("GGA_BUDGET_SMOKE") == "1":
            name = "smoke_" + name
        dataset = load_from_disk(str(root / "cached" / name))
        if "lengths" not in dataset.column_names:
            raise ValueError("Precomputed lengths absent")
        return dataset.remove_columns(
            [x for x in dataset.column_names if x.startswith("_gga_")]
        )


for _name in ["gga-budget-train", "gga-budget-validation"]:
    register_dataset(
        DatasetMeta(dataset_name=_name, hf_dataset_id=_name, loader=CachedBudgetLoader),
        exist_ok=True,
    )
_original_encode = SwiftSft._encode_dataset


def cached_encode(self, train_dataset, val_dataset, pre_process=True):
    datasets = [train_dataset, val_dataset]
    if os.environ.get("GGA_BUDGET_DATA"):
        if any(x is not None and "lengths" not in x.column_names for x in datasets):
            raise ValueError("Unexpected uncached budget dataset")
        self._save_val_dataset(val_dataset)
        return datasets
    return _original_encode(self, train_dataset, val_dataset, pre_process)


SwiftSft._encode_dataset = cached_encode
