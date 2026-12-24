"""Offline NF4 shared actor and streaming CE/PPO updates for native game cycles."""

from __future__ import annotations

import copy
import json
import math
import re
from pathlib import Path

from pipeline_common import mixed_order, sha


class LoRAScopeError(ValueError):
    def __init__(self, message, detail):
        super().__init__(message)
        self.detail = detail


def language_lora_targets(base, linear_types):
    """Register actual decoder-layer objects before PEFT replaces any modules."""
    language = getattr(getattr(base, "model", None), "language_model", None)
    layers = getattr(language, "layers", None)
    if layers is None:
        raise LoRAScopeError(
            "Qwen language decoder layers not found",
            {"model_class": type(base).__name__},
        )
    identities = {
        id(module)
        for layer in layers
        for module in layer.modules()
        if isinstance(module, linear_types)
    }
    targets = [
        name for name, module in base.named_modules() if id(module) in identities
    ]
    if not targets:
        raise LoRAScopeError(
            "no language-only LoRA modules", {"model_class": type(base).__name__}
        )
    return targets


def exact_lora_targets(names):
    return "^(?:" + "|".join(re.escape(name) for name in sorted(names)) + ")$"


def audit_language_lora(
    model, registered, *, adapter="default", rank=8, require_all=True
):
    """Check actual adapter placement/trainable tensors, not PEFT's compact labels."""
    from peft.tuners.lora import LoraLayer

    cfg = model.peft_config[adapter]
    configured = cfg.target_modules
    labels = [configured] if isinstance(configured, str) else sorted(configured or [])
    detail = {
        "rank": cfg.r,
        "required_rank": rank,
        "target_config_examples": labels[:6],
    }
    if cfg.r != rank:
        raise LoRAScopeError("LoRA rank differs from registered policy", detail)
    placed, expected_parameters = set(), set()
    for name, module in model.get_base_model().named_modules():
        if not isinstance(module, LoraLayer) or adapter not in module.lora_A:
            continue
        placed.add(name)
        if module.r[adapter] != rank or adapter not in module.lora_B:
            raise LoRAScopeError(
                "LoRA layer rank/weights differ", {**detail, "module": name}
            )
        for part in [module.lora_A[adapter], module.lora_B[adapter]]:
            expected_parameters.update(id(parameter) for parameter in part.parameters())
    allowed = set(registered)
    unexpected, missing = placed - allowed, allowed - placed
    if not placed or unexpected or (require_all and missing):
        raise LoRAScopeError(
            "LoRA adapters differ from registered decoder modules",
            {
                **detail,
                "unexpected_modules": sorted(unexpected)[:12],
                "missing_modules": sorted(missing)[:12],
                "registered_modules": len(allowed),
                "adapted_modules": len(placed),
            },
        )
    trainable = {
        id(parameter): name
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }
    if set(trainable) != expected_parameters:
        raise LoRAScopeError(
            "only registered language LoRA A/B tensors may train",
            {
                **detail,
                "unexpected_trainable": [
                    trainable[key] for key in set(trainable) - expected_parameters
                ][:12],
                "missing_trainable_tensors": len(expected_parameters - set(trainable)),
            },
        )
    report = {
        **detail,
        "language_only": True,
        "registered_modules": len(allowed),
        "adapted_modules": len(placed),
        "trainable_tensors": len(trainable),
        "trainable_parameters": sum(
            p.numel() for p in model.parameters() if p.requires_grad
        ),
        "module_examples": sorted(placed)[:6],
    }
    return sorted(placed), report


def make_policy(cfg, device, checkpoint=None, resume=False):
    import torch
    from peft import (
        LoraConfig,
        PeftModel,
        get_peft_model,
        get_peft_model_state_dict,
        set_peft_model_state_dict,
    )
    from transformers import (
        AutoModelForImageTextToText,
        AutoProcessor,
        BitsAndBytesConfig,
    )

    from training.joint_policy import JointQwenPolicy

    class Policy(JointQwenPolicy):
        supports_tool_ppo = True

        def __init__(self):
            model_path = Path(cfg["model"]).resolve()
            if not (model_path / "config.json").is_file():
                raise FileNotFoundError("attach the local Qwen model; no Hub downloads")
            self.torch = torch
            self.version, self.next_id = 0, 0
            self.baselines, self.samples, self.calls = {}, [], []
            self.temperature = cfg["temperature"]
            self.processor = AutoProcessor.from_pretrained(
                model_path,
                local_files_only=True,
                max_pixels=cfg["max_pixels"],
                min_pixels=3136,
            )
            base = AutoModelForImageTextToText.from_pretrained(
                model_path,
                local_files_only=True,
                dtype=torch.bfloat16,
                device_map={"": str(device)},
                attn_implementation="sdpa",
                use_kernels=False,
                quantization_config=BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_compute_dtype=torch.bfloat16,
                ),
            )
            for p in base.parameters():
                p.requires_grad_(False)
            import bitsandbytes as bnb

            registered = language_lora_targets(
                base, (torch.nn.Linear, bnb.nn.Linear4bit)
            )
            if checkpoint:
                self.model = PeftModel.from_pretrained(
                    base,
                    Path(checkpoint) / "adapter",
                    is_trainable=True,
                    local_files_only=True,
                )
            else:
                self.model = get_peft_model(
                    base,
                    LoraConfig(
                        r=8,
                        lora_alpha=16,
                        lora_dropout=0,
                        target_modules=registered,
                        task_type="CAUSAL_LM",
                        bias="none",
                    ),
                )
            self.lora_targets, lora_scope = audit_language_lora(
                self.model, registered, require_all=not checkpoint
            )
            print("LANGUAGE_LORA_SCOPE_OK", json.dumps(lora_scope), flush=True)
            self.names = {
                n for n, p in self.model.named_parameters() if p.requires_grad
            }
            for n, p in self.model.named_parameters():
                if n in self.names:
                    p.data = p.data.float()
            self.model.enable_input_require_grads()
            self.model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
            for m in self.model.modules():
                if isinstance(m, torch.nn.Dropout):
                    m.p = 0
            self.optimizer = torch.optim.AdamW(
                [p for p in self.model.parameters() if p.requires_grad],
                lr=cfg["learning_rate"],
                weight_decay=0,
            )
            self.stats = {
                "model": str(model_path),
                "revision": cfg["model_revision"],
                "rank": 8,
                "temperature": self.temperature,
                "max_pixels": cfg["max_pixels"],
                "shared_roles": True,
                "agent_harness": cfg.get("agent_harness", "legacy"),
                "quantization": "nf4",
                "top_k": 0,
                "top_p": 1,
                "point_head": "not recovered; public-pixel guard and JSON coordinates only",
                "lora_scope": lora_scope,
            }
            if checkpoint and (Path(checkpoint) / "policy.json").exists():
                self.version = json.loads(
                    (Path(checkpoint) / "policy.json").read_text()
                )["policy_version"]
            if resume:
                state = torch.load(
                    Path(checkpoint) / "learner.pt",
                    map_location="cpu",
                    weights_only=True,
                )
                self.optimizer.load_state_dict(state["optimizer"])
                self.version = state["version"]
                self.baselines = state["baselines"]
                self.restored_distributed_rng = state.get("distributed_rng")
            self.reference = FrozenView(
                self, cfg["reference_kind"], cfg.get("reference_checkpoint")
            )
            self.anchor = FrozenView(self, "anchor")
            self.reference.activate_default()

        def encode(self, request):
            from context_budget import encode_with_budget
            return encode_with_budget(request,super().encode,cfg['max_sequence_length'])

        def complete(self, request):
            if not cfg.get("structured_decoding", False):
                return super().complete(request)
            from structured_actions import complete

            return complete(self, request)

        def log_distribution(self, sample, *, training=True):
            from masked_policy import mask_distribution

            return mask_distribution(self, sample, super().log_distribution(sample, training=training))

    class FrozenView:
        def __init__(self, policy, kind, source=None):
            self.policy, self.kind = policy, kind
            self.name = "policy71" if kind == "policy71" else "fixed_reference" if kind == "checkpoint" else "cycle_old"
            if kind in {"policy71", "checkpoint"}:
                source = Path(source)
                source = source / "adapter" if (source / "adapter").is_dir() else source
                if (
                    sha(source / "adapter_model.safetensors")
                    != cfg["reference71_sha256" if kind == "policy71" else "reference_sha256"]
                ):
                    raise ValueError("fixed reference weights differ")
                policy.model.load_adapter(
                    source,
                    adapter_name=self.name,
                    is_trainable=False,
                    local_files_only=True,
                )
            elif kind == "anchor":
                anchor_config = copy.deepcopy(policy.model.peft_config["default"])
                anchor_config.target_modules = exact_lora_targets(policy.lora_targets)
                policy.model.add_adapter(self.name, anchor_config)
                self.snapshot()
            elif kind != "base":
                raise ValueError(kind)
            self.activate_default()
            if kind != "anchor":
                policy.stats["kl_reference"] = {
                    "policy_version": 71 if kind == "policy71" else cfg["reference_policy_version"] if kind == "checkpoint" else "base",
                    "frozen": True,
                    "source": str(source) if source else "original Qwen; not policy71",
                }

        def activate_default(self):
            self.policy.model.set_adapter("default")
            for n, p in self.policy.model.named_parameters():
                p.requires_grad_(n in self.policy.names)
            self.policy.model.eval()

        def snapshot(self):
            values = get_peft_model_state_dict(
                self.policy.model, adapter_name="default"
            )
            set_peft_model_state_dict(self.policy.model, values, adapter_name=self.name)
            self.activate_default()

        def distribution(self, sample, training=False):
            model = self.policy.model
            try:
                for p in model.parameters():
                    p.requires_grad_(False)
                if self.kind == "base":
                    with model.disable_adapter(), torch.no_grad():
                        return self.policy.log_distribution(
                            sample, training=False
                        ).detach()
                model.set_adapter(self.name)
                for p in model.parameters():
                    p.requires_grad_(False)
                with torch.enable_grad() if training else torch.no_grad():
                    return self.policy.log_distribution(
                        sample, training=training
                    ).detach()
            finally:
                self.activate_default()

        def verify(self):
            optimizer_ids = {
                id(p)
                for group in self.policy.optimizer.param_groups
                for p in group["params"]
            }
            expected = {
                id(p)
                for n, p in self.policy.model.named_parameters()
                if n in self.policy.names
            }
            if optimizer_ids != expected:
                raise ValueError("optimizer includes frozen parameters")
            for n, p in self.policy.model.named_parameters():
                if n not in self.policy.names and (
                    p.requires_grad or p.grad is not None
                ):
                    raise ValueError("frozen parameter has gradient: " + n)
            return {"frozen": True, "kind": self.kind}

    return Policy()


def surrogate(logps, old_logps, advantage, weight, epsilon):
    """Weighted token PPO-Clip, both signs. Caller divides by batch weight mass."""
    import torch

    ratio = (logps - old_logps).exp()
    return (
        -weight
        * torch.minimum(
            ratio * advantage, ratio.clamp(1 - epsilon, 1 + epsilon) * advantage
        ).sum()
    )


def stream_update(policy, ctx, records, cfg, *, supervised=False, should_stop=None):
    """All-game shared update. No full-vocabulary CPU/disk cache."""
    import torch

    from training.distributed_context import within_parallel_target
    from training.joint_kl import KLStats, cpu_copy
    from masked_policy import categorical_kl
    from training.joint_policy import parameter_digest

    params = [p for p in policy.model.parameters() if p.requires_grad]
    version = policy.version

    def validate_records():
        for record in records:
            sample = record["sample"]
            if not supervised and (record.get('ppo_eligible') is False
                or record.get('experience_origin', '').startswith('forced')
                or getattr(sample, 'collection_origin', None) in {'forced', 'auxiliary', 'counterfactual-continuation'}):
                raise ValueError('forced/auxiliary counterfactual is not factual PPO actor experience')
            if (
                sample.version != version
                or not sample.inputs
                or sample.tokens.numel() < 1
            ):
                raise ValueError("stale or empty model experience")
            if not math.isfinite(record["weight"]) or record["weight"] <= 0:
                raise ValueError("positive finite sample weight required")
            if not supervised and (
                not math.isfinite(record["advantage"])
                or sample.old_logps is None
                or sample.old_logps.shape != sample.tokens.shape
                or not torch.isfinite(sample.old_logps).all()
            ):
                raise ValueError("invalid PPO behavior probabilities/advantage")
            if not supervised and cfg.get("structured_decoding") and not getattr(sample, "response_schema", None):
                raise ValueError("masked PPO sample lacks its behavior schema")

    ctx.stage("validate-model-experience", validate_records)
    before = ctx.same("mixed-update-parent", parameter_digest(policy.model))
    snapshot = (
        [p.detach().cpu().clone() for p in params],
        cpu_copy(policy.optimizer.state_dict()),
        torch.get_rng_state(),
        torch.cuda.get_rng_state_all(),
    )
    if not supervised:
        policy.anchor.snapshot()
    for group in policy.optimizer.param_groups:
        group["lr"] = cfg["learning_rate"]
    updates, reports = 0, []
    order = mixed_order(records, cfg["sampling_seed"] + policy.version)
    # Equal number of synchronized minibatches, with no duplicate-padding labels.
    orders = ctx.gather(len(order))
    size = cfg["minibatch_calls_per_rank"]
    try:
        for epoch in range(1 if supervised else cfg["ppo_epochs"]):
            for offset in range(0, max(orders, default=0), size):
                if should_stop and should_stop():
                    raise InterruptedError(
                        "rollback incomplete all-game update at time/signal boundary"
                    )
                chosen = [records[i] for i in order[offset : offset + size]]
                mass = sum(r["weight"] * r["sample"].tokens.numel() for r in chosen)
                denominator = sum(ctx.gather(mass))
                if denominator <= 0:
                    continue
                policy.optimizer.zero_grad(set_to_none=True)

                def backward(chosen=chosen, denominator=denominator):
                    old_stats, ref_stats = KLStats(), KLStats()
                    losses = []
                    supervised_stats = []
                    for record in chosen:
                        sample = record["sample"]
                        if not supervised:
                            old = policy.anchor.distribution(sample, training=True)
                            ref = policy.reference.distribution(sample)
                            measured = (
                                old.gather(-1, sample.tokens.to(old.device)[:, None])
                                .squeeze(-1)
                                .cpu()
                            )
                            delta = (measured - sample.old_logps).abs()
                            if delta.mean().item() > 0.15 or delta.max().item() > 1:
                                raise ValueError(
                                    "rollout probability parity failed; rollback entire mixed update"
                                )
                        current = policy.log_distribution(sample, training=True)
                        if supervised:
                            # log_distribution uses sampling temperature. Undo that
                            # normalization for ordinary teacher-forced CE.
                            temperature = getattr(policy, "temperature", 1.0)
                            if temperature != 1.0:
                                current = (current * temperature).log_softmax(-1)
                        else:
                            old_stats.add(
                                sample.role,
                                categorical_kl(
                                    old.to(current.device), current.detach()
                                ),
                            )
                            ref_kl = categorical_kl(current, ref.to(current.device))
                            ref_stats.add(sample.role, ref_kl.detach())
                        logps = current.gather(
                            -1, sample.tokens.to(current.device)[:, None]
                        ).squeeze(-1)
                        if supervised:
                            from sft_loss import terms

                            row_loss, field_stats = terms(logps,
                                getattr(sample, 'sft_fields', None), cfg.get('sft_loss_weights'))
                            supervised_stats.append(field_stats)
                            primary = record['weight'] * logps.numel() * row_loss
                        else:
                            primary = surrogate(
                                logps,
                                sample.old_logps.to(logps.device),
                                record["advantage"],
                                record["weight"],
                                cfg["clip_ratio"],
                            )
                        loss = (
                            primary
                            if supervised
                            else primary
                            + cfg["kl_beta"] * record["weight"] * ref_kl.sum()
                        ) / denominator
                        if not torch.isfinite(loss):
                            raise FloatingPointError("non-finite CE/PPO objective")
                        loss.backward()
                        losses.append(float(loss.detach()))
                        del current, loss
                        if not supervised:
                            del old, ref, ref_kl
                    from sft_loss import merge_stats

                    return old_stats, ref_stats, sum(losses), merge_stats(supervised_stats)

                local, _ = ctx.stage("stream-mixed-backward", backward)
                old_kl = ctx.kl_stats(local[0])
                ref_kl = ctx.kl_stats(local[1])
                if not supervised and not within_parallel_target(
                    old_kl, cfg["target_kl"]
                ):
                    policy.optimizer.zero_grad(set_to_none=True)
                    reports.append(
                        {"epoch": epoch, "early_stop": True, "old_kl": old_kl}
                    )
                    break
                ctx.gradients(params)
                ctx.stage(
                    "mixed-gradient-finite",
                    lambda: (
                        torch.nn.utils.clip_grad_norm_(
                            params, 1, error_if_nonfinite=True
                        )
                        if ctx.rank == 0
                        else None
                    ),
                )
                ctx.broadcast_gradients(params)
                ctx.stage("mixed-optimizer-step", policy.optimizer.step)
                updates += 1
                ctx.same("mixed-step-replicas", parameter_digest(policy.model))
                reports.append(
                    {
                        "epoch": epoch,
                        "step": updates,
                        "loss": sum(ctx.gather(local[2])),
                        "old_kl": old_kl,
                        "reference_kl": ref_kl,
                    }
                )
                if supervised:
                    from sft_loss import summarize

                    reports[-1]['loss_fields'] = summarize(ctx.gather(local[3]))
                    reports[-1]['loss_reduction'] = 'field_mean' if cfg.get('sft_loss_weights') is not None else 'row_mean_token_ce'
                if ctx.rank == 0:
                    print(
                        "MIXED_SFT_STEP" if supervised else "MIXED_PPO_STEP",
                        updates,
                        flush=True,
                    )
            if reports and reports[-1].get("early_stop"):
                break
        policy.version += int(updates > 0)
        policy.reference.verify()
        return {
            "updated": bool(updates),
            "optimizer_steps": updates,
            "policy_version": policy.version,
            "objective": "supervised CE"
            if supervised
            else "actual-token PPO-Clip + native global/owned-local advantages",
            "kl_controls_applied": not supervised,
            "games": sorted({r["game"] for r in records}),
            "ranks": ctx.gather(
                {"calls": len(records), "games": sorted({r["game"] for r in records})}
            ),
            "before": before,
            "after": ctx.same(
                "mixed-committed-replicas", parameter_digest(policy.model)
            ),
            "minibatches": reports,
        }
    except BaseException:
        with torch.no_grad():
            for p, value in zip(params, snapshot[0]):
                p.copy_(value.to(p.device))
        policy.optimizer.load_state_dict(snapshot[1])
        policy.version = version
        torch.set_rng_state(snapshot[2])
        torch.cuda.set_rng_state_all(snapshot[3])
        raise
    finally:
        policy.optimizer.zero_grad(set_to_none=True)
        policy.reference.activate_default()
