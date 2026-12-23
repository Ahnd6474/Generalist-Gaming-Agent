"""Standalone, resumable QLoRA SFT. Run directly or with torchrun (1/2 GPUs).

Only the assistant JSON target is supervised. Policy71 remains frozen; old-round
KL is an early-stop target. No PPO, game execution, or school-specific kernels.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import hashlib
import json
import math
import os
import random
import shutil
import signal
import time
from pathlib import Path


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write_json(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".partial")
    temp.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temp.replace(path)


def inside(root, name):
    path = (Path(root) / name).resolve()
    if not path.is_relative_to(Path(root).resolve()) or not path.is_file():
        raise ValueError("missing file or path outside bundle: " + str(name))
    return path


def load_data(root):
    root = Path(root).resolve()
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if manifest["schema"] not in {"gga-rendered-sft-v1", "gga-rendered-sft-v2"}:
        raise ValueError("export the rendered Kaggle dataset first")
    for name, digest in manifest["files_sha256"].items():
        if sha(inside(root, name)) != digest:
            raise ValueError("data SHA mismatch: " + name)
    if "train.jsonl" not in manifest["files_sha256"]:
        raise ValueError("training rows must be pinned")
    rows = [
        json.loads(s)
        for s in (root / "train.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    if not rows or len(rows) != manifest["rows"]:
        raise ValueError("invalid dataset row count")
    for row in rows:
        replay = row.get("supervision", {})
        verified_replay = (
            replay.get("kind") == "public_tool_replay"
            and replay.get("tool_call_verified") is True
            and replay.get("source_native_event_verified") is True
        )
        if row["split"] != "train" or not (
            row.get("native_event_verified") is True or verified_replay
        ):
            raise ValueError("non-training or unverified row")
        if not isinstance(row["target"], dict):
            raise TypeError("one JSON target required")
        for message in row["messages"]:
            if message["role"] == "assistant":
                raise ValueError("target must not already be in the prompt")
            if isinstance(message["content"], list):
                for part in message["content"]:
                    if part["type"] == "image":
                        name = part["path"]
                        if name not in manifest["files_sha256"]:
                            raise ValueError("unhashed image")
                        inside(root, name)
                    elif part["type"] != "text":
                        raise ValueError("unsupported multimodal component")
    return rows, sha(root / "manifest.json")


def epoch_batches(count, batch_size, seed, epoch):
    ids = list(range(count))
    random.Random(seed + epoch).shuffle(ids)
    return [ids[i : i + batch_size] for i in range(0, count, batch_size)]


def curriculum_batches(rows, cfg, epoch):
    """Visit every label, then repeat smaller games to equal game exposure."""
    if cfg.get("sampling", "shuffle") == "shuffle":
        return epoch_batches(len(rows), cfg["global_batch_size"], cfg["seed"], epoch)
    if cfg["sampling"] != "game_balanced":
        raise ValueError("unknown game sampling strategy")
    from collections import defaultdict

    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[row["game"]].append(i)
    rng = random.Random(cfg["seed"] + epoch)
    target = max(map(len, groups.values()))
    if cfg.get("balance_target") is not None:
        target = min(target, max(1, int(cfg["balance_target"])))
    order = []
    for game in sorted(groups):
        pool = groups[game]
        expanded = []
        replay_target = cfg.get("balance_targets", {}).get(game, target)
        count = max(replay_target, len(pool))  # Always visit originals; cap replay only.
        while len(expanded) < count:
            cycle = list(pool)
            rng.shuffle(cycle)
            expanded.extend(cycle[: count - len(expanded)])
        order.extend(expanded)
    rng.shuffle(order)
    batch = cfg["global_batch_size"]
    return [order[i : i + batch] for i in range(0, len(order), batch)]


def adapter_dir(path):
    path = Path(path).resolve()
    return path / "adapter" if (path / "adapter/adapter_config.json").exists() else path


def reference_path(cfg, resume=None):
    if cfg.get("reference_base"):
        if (
            cfg["reference_policy_version"] != "base"
            or cfg.get("reference_adapter_sha256") is not None
        ):
            raise ValueError(
                "base reference must be explicitly labelled; it is not policy71"
            )
        return None
    value = cfg.get("reference_checkpoint")
    path = (
        adapter_dir(value)
        if value
        else (Path(resume) / "frozen/policy71" if resume else None)
    )
    if (
        path is None
        or not (path / "adapter_model.safetensors").is_file()
        or not (path / "adapter_config.json").is_file()
    ):
        raise FileNotFoundError(
            "policy71 adapter is required; logs/digests are not weights. Set reference_checkpoint or attach a Kaggle checkpoint containing frozen/policy71."
        )
    if (
        cfg["reference_policy_version"] != 71
        or sha(path / "adapter_model.safetensors") != cfg["reference_adapter_sha256"]
    ):
        raise ValueError("fixed policy71 reference file differs")
    return path


def verify_checkpoint(path):
    path = Path(path).resolve()
    cert = json.loads((path / "checkpoint.json").read_text(encoding="utf-8"))
    if cert["schema"] != "gga-kaggle-checkpoint-v1":
        raise ValueError("not a resumable Kaggle checkpoint")
    required = {
        "metadata.json",
        "training.pt",
        "old_round.safetensors",
        "adapter/adapter_model.safetensors",
        "adapter/adapter_config.json",
    }
    if not required <= cert["files_sha256"].keys():
        raise ValueError("checkpoint certificate is missing required files")
    for name, digest in cert["files_sha256"].items():
        if sha(inside(path, name)) != digest:
            raise ValueError("incomplete/changed checkpoint: " + name)
    return cert


def training_identity(cfg, data_sha, world, dtype):
    keys = [
        "model",
        "revision",
        "epochs",
        "global_batch_size",
        "learning_rate",
        "temperature",
        "kl_beta",
        "target_kl",
        "max_grad_norm",
        "max_pixels",
        "max_sequence_length",
        "max_response_tokens",
        "lora_rank",
        "seed",
        "reference_adapter_sha256",
        "reference_policy_version",
    ]
    return {
        **{k: cfg[k] for k in keys},
        "data_manifest_sha256": data_sha,
        "world_size": world,
        "dtype": dtype,
        "trainer_sha256": sha(__file__),
        "sampling": cfg.get("sampling", "shuffle"),
    }


def publish_checkpoint(out, step, writer, metadata, keep=2):
    """Publish only after all files and SHA certificates exist; keep prior saves."""
    out = Path(out).resolve()
    name = f"checkpoint-{step:08d}-e{metadata['epoch']}-b{metadata['batch']}"
    final = out / name
    if final.exists():
        verify_checkpoint(final)
        write_json(out / "latest.json", {"checkpoint": name})
        return final
    temp = out / (name + ".partial")
    if temp.exists():
        raise FileExistsError(
            "incomplete save exists; keep it and use a new output directory: "
            + str(temp)
        )
    temp.mkdir(parents=True)
    writer(temp)
    write_json(temp / "metadata.json", metadata)
    files = {
        p.relative_to(temp).as_posix(): sha(p)
        for p in sorted(temp.rglob("*"))
        if p.is_file()
    }
    write_json(
        temp / "checkpoint.json",
        {"schema": "gga-kaggle-checkpoint-v1", "files_sha256": files},
    )
    temp.replace(final)
    write_json(out / "latest.json", {"checkpoint": name})
    # Delete only complete checkpoints created in this output directory.
    saves = sorted(
        [
            p
            for p in out.glob("checkpoint-*")
            if p.is_dir() and (p / "checkpoint.json").is_file()
        ],
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    for p in saves[max(2, keep) :]:
        if p.resolve().parent != out or p.is_symlink() or p == final:
            raise ValueError("checkpoint retention path rejected")
        shutil.rmtree(p)
    return final


def validate_config(cfg):
    if cfg["schema"] != "gga-kaggle-sft-v1" or cfg["initialization"] not in {
        "checkpoint",
        "fresh",
    }:
        raise ValueError("invalid Kaggle configuration")
    for key in [
        "epochs",
        "global_batch_size",
        "save_every_steps",
        "keep_checkpoints",
        "max_sequence_length",
        "max_response_tokens",
        "lora_rank",
        "max_pixels",
    ]:
        if type(cfg[key]) is not int or cfg[key] < 1:
            raise ValueError("positive integer required: " + key)
    for key in [
        "learning_rate",
        "temperature",
        "kl_beta",
        "target_kl",
        "max_grad_norm",
        "max_seconds",
        "save_reserve_seconds",
    ]:
        if not math.isfinite(cfg[key]) or cfg[key] <= 0:
            raise ValueError("positive finite value required: " + key)
    if cfg["save_reserve_seconds"] >= cfg["max_seconds"]:
        raise ValueError("time budget must leave a training window")
    if cfg["precision"] not in {"auto", "fp16", "bf16"}:
        raise ValueError("precision must be auto/fp16/bf16")
    if (
        cfg["initialization"] == "checkpoint"
        and not cfg.get("initial_checkpoint")
        and not cfg.get("resume")
    ):
        raise FileNotFoundError(
            "no trained weights: attach an actual initial_checkpoint or --resume; --fresh explicitly starts over from Qwen, not policy1474"
        )


def encode_rows(rows, root, processor, cfg):
    import torch
    from PIL import Image

    values = []
    eos = processor.tokenizer.convert_tokens_to_ids("<|im_end|>")
    if eos is None or eos == processor.tokenizer.unk_token_id:
        raise ValueError("Qwen assistant end token not found")
    for row in rows:
        messages = copy.deepcopy(row["messages"])
        for m in messages:
            if isinstance(m["content"], list):
                for part in m["content"]:
                    if part["type"] == "image":
                        with Image.open(inside(root, part.pop("path"))) as image:
                            part["image"] = image.convert("RGB")
        inputs = processor.apply_chat_template(
            messages,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            add_generation_prompt=True,
            enable_thinking=False,
        )
        if cfg.get("close_thinking"):
            from structured_actions import close_thinking

            inputs, _ = close_thinking(inputs, processor.tokenizer, torch)
        ids = processor.tokenizer.encode(
            json.dumps(row["target"], ensure_ascii=False, separators=(",", ":")),
            add_special_tokens=False,
        ) + [eos]
        prompt = inputs["input_ids"].shape[-1]
        if (
            len(ids) > cfg["max_response_tokens"]
            or prompt + len(ids) > cfg["max_sequence_length"]
        ):
            raise ValueError(
                "row exceeds token budget; no silent truncation: " + row["id"]
            )
        values.append(
            ({k: v.cpu() for k, v in inputs.items()}, torch.tensor(ids), row["role"])
        )
    return values


def token_objective(logd, ref, old, tokens, beta):
    """Sum over assistant positions only. Caller normalizes across both ranks."""
    ce = -logd.gather(-1, tokens[:, None]).sum()
    ref_kl = (logd.exp() * (logd - ref)).sum()
    old_kl = (old.exp() * (old - logd.detach())).sum()
    return ce + beta * ref_kl, ce.detach(), ref_kl.detach(), old_kl


def train(cfg, rows, data_sha, root):
    # Imports are deliberately lazy: --check works without GPU/model libraries.
    import datetime

    import torch
    import torch.distributed as dist
    from peft import (
        LoraConfig,
        PeftModel,
        get_peft_model,
        get_peft_model_state_dict,
        set_peft_model_state_dict,
    )
    from safetensors.torch import load_file, save_file
    from transformers import (
        AutoModelForImageTextToText,
        AutoProcessor,
        BitsAndBytesConfig,
    )

    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    local = int(os.environ.get("LOCAL_RANK", "0"))
    if (
        world not in {1, 2}
        or not torch.cuda.is_available()
        or local >= torch.cuda.device_count()
    ):
        raise RuntimeError("one or two CUDA GPUs required")
    torch.cuda.set_device(local)
    device = torch.device("cuda", local)
    required_gpu = cfg.get("gpu_name_contains", "")
    if (
        required_gpu
        and required_gpu.casefold() not in torch.cuda.get_device_name(local).casefold()
    ):
        raise RuntimeError(
            "this notebook is configured for "
            + required_gpu
            + "; actual GPU: "
            + torch.cuda.get_device_name(local)
        )
    if world > 1:
        dist.init_process_group("nccl", timeout=datetime.timedelta(minutes=30))

    def reduce(value):
        if world > 1:
            dist.all_reduce(value, op=dist.ReduceOp.SUM)
        return value

    def barrier():
        if world > 1:
            dist.barrier()

    bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
    if cfg["precision"] == "bf16" and not bf16:
        raise ValueError("GPU has no native BF16; use precision=auto or fp16")
    dtype = (
        torch.bfloat16
        if cfg["precision"] == "bf16" or (cfg["precision"] == "auto" and bf16)
        else torch.float16
    )
    identity = training_identity(cfg, data_sha, world, str(dtype))
    resume = Path(cfg["resume"]).resolve() if cfg.get("resume") else None
    if resume:
        verify_checkpoint(resume)
        metadata = json.loads((resume / "metadata.json").read_text(encoding="utf-8"))
        if identity != metadata["identity"]:
            raise ValueError(
                "resume identity differs (data/code/model/world/dtype/hyperparameters); use --initial-checkpoint for explicit weights-only continuation"
            )
    reference = reference_path(cfg, resume)
    initial = resume or (
        Path(cfg["initial_checkpoint"]).resolve()
        if cfg.get("initial_checkpoint")
        else None
    )
    if initial and not (adapter_dir(initial) / "adapter_model.safetensors").is_file():
        raise FileNotFoundError("initial checkpoint needs actual adapter weights")
    out = Path(cfg["output_dir"]).resolve()
    if (
        out == root
        or out.is_relative_to(root)
        or (initial and (out == initial or out.is_relative_to(initial)))
    ):
        raise ValueError(
            "output must be separate from immutable data/initial checkpoint"
        )
    if rank == 0:
        out.mkdir(parents=True, exist_ok=True)
        if (out / "latest.json").exists() and not resume:
            raise FileExistsError(
                "existing output: --resume its latest checkpoint or use a new output directory"
            )
        write_json(out / "config.json", cfg)
        write_json(out / "identity.json", identity)
    barrier()
    # Fresh LoRA must start identically on both replicas.
    random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    torch.cuda.manual_seed(cfg["seed"])
    processor = AutoProcessor.from_pretrained(
        cfg["model"],
        revision=cfg["revision"],
        max_pixels=cfg["max_pixels"],
        min_pixels=3136,
        local_files_only=True,
    )
    samples = encode_rows(rows, root, processor, cfg)
    base = AutoModelForImageTextToText.from_pretrained(
        cfg["model"],
        revision=cfg["revision"],
        dtype=dtype,
        device_map={"": str(device)},
        attn_implementation="sdpa",
        use_kernels=False,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
        ),
        local_files_only=True,
    )
    for p in base.parameters():
        p.requires_grad_(False)
    if initial:
        model = PeftModel.from_pretrained(base, adapter_dir(initial), is_trainable=True)
    else:
        import bitsandbytes as bnb

        targets = [
            n
            for n, m in base.named_modules()
            if ".language_model.layers." in n
            and isinstance(m, (torch.nn.Linear, bnb.nn.Linear4bit))
        ]
        if not targets:
            raise ValueError("no language-only LoRA targets found")
        model = get_peft_model(
            base,
            LoraConfig(
                r=cfg["lora_rank"],
                lora_alpha=2 * cfg["lora_rank"],
                lora_dropout=0,
                target_modules=targets,
                task_type="CAUSAL_LM",
                bias="none",
            ),
        )
    adapter_cfg = model.peft_config["default"]
    if adapter_cfg.r != cfg["lora_rank"] or any(
        "language_model.layers." not in x for x in adapter_cfg.target_modules
    ):
        raise ValueError(
            "only the registered language adapter may train; keep vision/head frozen"
        )
    if reference is not None:
        model.load_adapter(reference, adapter_name="policy71", is_trainable=False)
    model.add_adapter("old_round", copy.deepcopy(model.peft_config["default"]))
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    for m in model.modules():
        if isinstance(m, torch.nn.Dropout):
            m.p = 0

    def activate(name, training=False):
        model.set_adapter(name)
        for n, p in model.named_parameters():
            p.requires_grad_(training and ".default." in n)
        model.train(training)

    activate("default", True)
    params = [p for p in model.parameters() if p.requires_grad]
    # FP32 LoRA gradients permit GradScaler on older FP16 GPUs without casting
    # the huge frozen embedding matrix or vision tower to FP32.
    for p in params:
        p.data = p.data.float()
        if world > 1:
            dist.broadcast(p.data, src=0)
    optimizer = torch.optim.AdamW(params, lr=cfg["learning_rate"], weight_decay=0)
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)
    state = {"epoch": 0, "batch": 0, "optimizer_steps": 0, "overflow_skips": 0}
    if resume:
        saved = torch.load(
            resume / "training.pt", map_location="cpu", weights_only=True
        )
        optimizer.load_state_dict(saved["optimizer"])
        scaler.load_state_dict(saved["scaler"])
        state = saved["state"]
        set_peft_model_state_dict(
            model, load_file(resume / "old_round.safetensors"), adapter_name="old_round"
        )
        torch.set_rng_state(saved["rng"][rank]["cpu"])
        torch.cuda.set_rng_state(saved["rng"][rank]["cuda"], device)
    else:
        set_peft_model_state_dict(
            model,
            get_peft_model_state_dict(model, adapter_name="default"),
            adapter_name="old_round",
        )

    def distribution(sample, name, training=False):
        activate("default" if name == "base" else name, training)
        values, tokens, _ = sample
        inputs = {k: v.to(device) for k, v in values.items()}
        tokens = tokens.to(device)[None]
        n = inputs["input_ids"].shape[-1]
        inputs["input_ids"] = torch.cat([inputs["input_ids"], tokens], -1)
        inputs["attention_mask"] = torch.cat(
            [inputs["attention_mask"], torch.ones_like(tokens)], -1
        )
        if "mm_token_type_ids" in inputs:
            inputs["mm_token_type_ids"] = torch.cat(
                [inputs["mm_token_type_ids"], torch.zeros_like(tokens)], -1
            )
        adapter_context = (
            model.disable_adapter() if name == "base" else contextlib.nullcontext()
        )
        with (
            adapter_context,
            torch.enable_grad() if training else torch.no_grad(),
            torch.autocast("cuda", dtype=dtype),
        ):
            logits = (
                model(
                    **inputs,
                    use_cache=False,
                    logits_to_keep=torch.arange(
                        n - 1, n + tokens.numel() - 1, device=device
                    ),
                )
                .logits[0]
                .float()
            )
            return (logits / cfg["temperature"]).log_softmax(-1)

    def snapshot_old():
        set_peft_model_state_dict(
            model,
            get_peft_model_state_dict(model, adapter_name="default"),
            adapter_name="old_round",
        )

    def save(reason):
        activate("default", True)
        rng = {
            "cpu": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state(device).cpu(),
        }
        rngs = [None] * world
        if world > 1:
            dist.all_gather_object(rngs, rng)
        else:
            rngs = [rng]
        if rank == 0:

            def writer(folder):
                model.save_pretrained(folder / "adapter", selected_adapters=["default"])
                if reference is not None:
                    # Preserve original byte-level policy71 identity rather than
                    # assuming reserialization yields the same safetensors hash.
                    shutil.copytree(reference, folder / "frozen/policy71")
                else:
                    write_json(
                        folder / "reference.json",
                        {
                            "kind": "frozen Qwen base; NOT policy71",
                            "model": cfg["model"],
                            "revision": cfg["revision"],
                        },
                    )
                processor.save_pretrained(folder / "processor")
                old = {
                    k: v.detach().cpu().contiguous()
                    for k, v in get_peft_model_state_dict(
                        model, adapter_name="old_round"
                    ).items()
                }
                save_file(old, folder / "old_round.safetensors")
                torch.save(
                    {
                        "optimizer": optimizer.state_dict(),
                        "scaler": scaler.state_dict(),
                        "state": state,
                        "rng": rngs,
                    },
                    folder / "training.pt",
                )

            path = publish_checkpoint(
                out,
                state["optimizer_steps"],
                writer,
                {
                    **state,
                    "identity": identity,
                    "reason": reason,
                    "initialization": cfg["initialization"],
                    "initial_checkpoint": str(initial) if initial else None,
                },
                cfg["keep_checkpoints"],
            )
            print("SFT_CHECKPOINT", str(path), reason, flush=True)
        barrier()

    stop = {"requested": False}
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stop.update(requested=True))
    started = time.monotonic()
    last_saved = None
    completed = False
    exit_status = "failed"
    try:
        while state["epoch"] < cfg["epochs"]:
            batches = curriculum_batches(rows, cfg, state["epoch"])
            if not 0 <= state["batch"] <= len(batches):
                raise ValueError("resume cursor outside dataset")
            while state["batch"] < len(batches):
                should_stop = (
                    stop["requested"]
                    or time.monotonic() - started
                    >= cfg["max_seconds"] - cfg["save_reserve_seconds"]
                )
                halted = reduce(torch.tensor(int(should_stop), device=device))
                if halted.item():
                    save("signal-or-time-budget")
                    exit_status = "paused"
                    return
                ids = batches[state["batch"]]
                denominator = sum(samples[i][1].numel() for i in ids)
                optimizer.zero_grad(set_to_none=True)
                metrics = torch.zeros(4, device=device, dtype=torch.float64)
                for i in ids[rank::world]:
                    sample = samples[i]
                    ref = distribution(
                        sample, "policy71" if reference is not None else "base"
                    )
                    old = distribution(sample, "old_round")
                    logd = distribution(sample, "default", True)
                    loss, ce, ref_kl, old_kl = token_objective(
                        logd, ref, old, sample[1].to(device), cfg["kl_beta"]
                    )
                    if not torch.isfinite(loss):
                        raise FloatingPointError("non-finite SFT loss")
                    scaler.scale(loss / denominator).backward()
                    metrics += torch.stack(
                        [
                            ce,
                            ref_kl,
                            old_kl,
                            torch.tensor(sample[1].numel(), device=device),
                        ]
                    ).double()
                    del ref, old, logd, loss
                reduce(metrics)
                mean_ce, mean_ref, mean_old = (metrics[:3] / metrics[3]).tolist()
                if mean_old > cfg["target_kl"]:
                    optimizer.zero_grad(set_to_none=True)
                    if rank == 0:
                        print(
                            "SFT_KL_EARLY_STOP",
                            json.dumps({**state, "old_kl": mean_old}),
                            flush=True,
                        )
                    break
                # Every rank has the same parameter order and scale. SUM, since
                # each local loss used the global response-token denominator.
                for p in params:
                    if p.grad is None:
                        p.grad = torch.zeros_like(p)
                    reduce(p.grad)
                scaler.unscale_(optimizer)
                finite = all(torch.isfinite(p.grad).all().item() for p in params)
                if finite:
                    torch.nn.utils.clip_grad_norm_(
                        params, cfg["max_grad_norm"], error_if_nonfinite=True
                    )
                elif not scaler.is_enabled():
                    raise FloatingPointError(
                        "non-finite BF16 gradients; optimizer was not stepped"
                    )
                previous_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale() < previous_scale:
                    state["overflow_skips"] += 1
                    if state["overflow_skips"] > 16:
                        raise FloatingPointError(
                            "too many FP16 overflows; checkpoint retained"
                        )
                    continue
                if not finite:
                    raise FloatingPointError("non-finite unscaled gradients")
                state["optimizer_steps"] += 1
                state["batch"] += 1
                if rank == 0:
                    report = {
                        **state,
                        "ce": mean_ce,
                        "reference_kl": mean_ref,
                        "old_kl_before_step": mean_old,
                        "loss": mean_ce + cfg["kl_beta"] * mean_ref,
                        "tokens": denominator,
                        "world_size": world,
                        "dtype": str(dtype),
                    }
                    with (out / "metrics.jsonl").open("a", encoding="utf-8") as f:
                        f.write(json.dumps(report) + "\n")
                    write_json(out / "status.json", {"status": "running", **report})
                    print("SFT_STEP", json.dumps(report), flush=True)
                if state["optimizer_steps"] % cfg["save_every_steps"] == 0:
                    save("periodic")
                    last_saved = (state["epoch"], state["batch"])
            state["epoch"] += 1
            state["batch"] = 0
            snapshot_old()
            save("round-boundary")
            last_saved = (state["epoch"], state["batch"])
        completed = True
    finally:
        # Hard process termination/OOM may prevent a final save. Periodic atomic
        # checkpoints remain usable and never point at a partial write.
        if rank == 0:
            write_json(
                out / "status.json",
                {
                    "status": "complete" if completed else exit_status,
                    **state,
                    "last_periodic_cursor": last_saved,
                    "game_evaluation": "not_run",
                },
            )
        if world > 1:
            dist.destroy_process_group()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument(
        "--check",
        action="store_true",
        help="verify bundle/checkpoint files without loading a model",
    )
    ap.add_argument(
        "--resume", type=Path, help="Kaggle checkpoint with optimizer/cursor/RNG"
    )
    ap.add_argument(
        "--initial-checkpoint",
        type=Path,
        help="weights-only continuation; resets optimizer and curriculum",
    )
    ap.add_argument("--reference-checkpoint", type=Path)
    ap.add_argument(
        "--fresh",
        action="store_true",
        help="explicit new Qwen adapter; NOT a resumption of policy1474",
    )
    ap.add_argument(
        "--base-reference",
        action="store_true",
        help="explicit fresh-run fallback: frozen Qwen base, NOT policy71; also required when resuming that run",
    )
    ap.add_argument("--output-dir", type=Path)
    ap.add_argument(
        "--model", help="local attached model directory or Hugging Face model ID"
    )
    ap.add_argument("--max-seconds", type=int)
    args = ap.parse_args()
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    os.environ.update(
        HF_HUB_OFFLINE="1",
        HF_DATASETS_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        PIP_NO_INDEX="1",
        WANDB_MODE="disabled",
        HF_HUB_DISABLE_TELEMETRY="1",
    )
    if sum(bool(v) for v in [args.resume, args.initial_checkpoint, args.fresh]) > 1:
        ap.error("choose only --resume, --initial-checkpoint, or --fresh")
    cfg["data_dir"] = str((args.config.resolve().parent / cfg["data_dir"]).resolve())
    for name in [
        "resume",
        "initial_checkpoint",
        "reference_checkpoint",
        "output_dir",
        "model",
        "max_seconds",
    ]:
        if getattr(args, name, None) is not None:
            value = getattr(args, name)
            cfg[name] = str(value.resolve()) if isinstance(value, Path) else value
    if args.fresh:
        cfg.update(initialization="fresh", initial_checkpoint=None)
    if args.base_reference:
        if not (args.fresh or args.resume):
            ap.error(
                "--base-reference requires --fresh or --resume; do not silently replace reference71 for an existing school checkpoint"
            )
        cfg.update(
            reference_base=True,
            reference_checkpoint=None,
            reference_policy_version="base",
            reference_adapter_sha256=None,
        )
    validate_config(cfg)
    model_dir = Path(cfg["model"]).resolve()
    if not model_dir.is_dir() or not (model_dir / "config.json").is_file():
        raise FileNotFoundError(
            "offline training requires an attached local Qwen model directory; set MODEL_DIR"
        )
    if not (
        any(model_dir.glob("*.safetensors"))
        or (model_dir / "model.safetensors.index.json").is_file()
    ):
        raise FileNotFoundError("local model directory has no model weights")
    cfg["model"] = str(model_dir)
    root = Path(cfg["data_dir"])
    rows, data_sha = load_data(root)
    reference = reference_path(cfg, cfg.get("resume"))
    if cfg.get("resume"):
        verify_checkpoint(cfg["resume"])
    elif cfg.get("initial_checkpoint"):
        initial = adapter_dir(cfg["initial_checkpoint"])
        if not (initial / "adapter_model.safetensors").exists():
            raise FileNotFoundError("initial adapter weights missing")
    if args.check:
        print(
            json.dumps(
                {
                    "status": "checked",
                    "rows": len(rows),
                    "data_manifest_sha256": data_sha,
                    "reference": str(reference)
                    if reference is not None
                    else "frozen Qwen base; NOT policy71",
                    "initialization": cfg["initialization"],
                    "resume": cfg.get("resume"),
                    "gpu_tested": False,
                },
                indent=2,
            )
        )
        return
    os.environ.setdefault("USE_TF", "0")
    os.environ.setdefault("USE_FLAX", "0")
    os.environ.setdefault("USE_HUB_KERNELS", "0")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    train(cfg, rows, data_sha, root)


if __name__ == "__main__":
    main()
