"""Shared Qwen policy for main/sub-agent REINFORCE and token PPO-Clip.

One LoRA, no separate router or value head. Algorithm-specific updates live in
joint_distributed/joint_ppo. Rollout weights stay fixed throughout gameplay.
"""

from __future__ import annotations

import base64
import hashlib
import io
import math
import time
from collections import Counter
from dataclasses import dataclass

REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"


@dataclass
class Sample:
    id: int
    version: int
    role: str
    inputs: dict
    tokens: object
    old_logps: object


def discounted_returns(rewards, durations, gamma_per_second=0.997):
    if len(rewards) != len(durations):
        raise ValueError("reward/duration length mismatch")
    if not 0 < gamma_per_second <= 1:
        raise ValueError("invalid discount")
    running = 0.0
    out = [None] * len(rewards)
    for i in reversed(range(len(rewards))):
        dt = durations[i]
        if not math.isfinite(dt) or dt < 0:
            raise ValueError("invalid duration")
        if rewards[i] is None:
            running = 0.0  # Never propagate through unmeasured intervals.
            continue
        if not math.isfinite(rewards[i]):
            raise ValueError("nonfinite reward")
        running = rewards[i] + gamma_per_second**dt * running
        out[i] = running
    return out


def policy_loss(logps, advantage, denominator):
    # Sum all response tokens: this is the log probability of the sampled call.
    # The denominator is shared across the rollout, not a per-role token mean.
    return -float(advantage) * logps.sum() / denominator


def parameter_digest(model):
    h = hashlib.sha256()
    for name, p in model.named_parameters():
        if p.requires_grad:
            h.update(name.encode())
            h.update(p.detach().float().cpu().numpy().tobytes())
    return h.hexdigest()


def update_policy(policy, samples, returns, *, lr=None, max_grad_norm=1.0):
    """One on-policy update; baselines change only AFTER the gradient is built."""
    torch = policy.torch
    if len(samples) != len(returns):
        raise ValueError("sample/return length mismatch")
    if any(s.version != policy.version for s in samples):
        raise ValueError("stale rollout policy version")
    selected = [(s, r) for s, r in zip(samples, returns) if r is not None]
    if not selected:
        return {"updated": False, "reason": "no measured reward interval"}
    if any(not math.isfinite(r) for _, r in selected):
        raise ValueError("nonfinite return")
    if lr is not None:
        if not 0 < lr <= 0.001:
            raise ValueError("invalid learning rate")
        for group in policy.optimizer.param_groups:
            group["lr"] = lr
    frozen_baseline = dict(policy.baselines)
    before = parameter_digest(policy.model)
    policy.optimizer.zero_grad(set_to_none=True)
    denominator = sum(int(s.tokens.numel()) for s, _ in selected)
    if denominator < 1:
        raise ValueError("empty sampled output")
    roles = Counter()
    losses = []
    return_by_role = {}
    parity = []
    role_gradient_norms = {}
    try:
        for sample, reward_return in selected:
            logps = policy.score(sample)
            if not torch.isfinite(logps).all():
                raise ValueError("nonfinite generated-token log probability")
            delta = (logps.detach().cpu() - sample.old_logps).abs()
            # Cached rollout and full-sequence recomputation can differ in BF16.
            # Reject a distribution mismatch before taking any optimizer step.
            parity.append({"mean": float(delta.mean()), "max": float(delta.max())})
            if float(delta.mean()) > 0.15 or float(delta.max()) > 1.0:
                raise ValueError("sampling/recomputation probability mismatch")
            advantage = reward_return - frozen_baseline.get(sample.role, 0.0)
            loss = policy_loss(logps, advantage, denominator)
            norms = []
            hooks = [
                p.register_hook(
                    lambda g, norms=norms: norms.append(g.detach().float().norm())
                )
                for p in policy.model.parameters()
                if p.requires_grad
            ]
            try:
                loss.backward()
                call_norm = float(torch.stack(norms).norm()) if norms else 0.0
            finally:
                for hook in hooks:
                    hook.remove()
            role_gradient_norms.setdefault(sample.role, []).append(call_norm)
            print(
                "JOINT_BACKWARD",
                sample.id,
                sample.role,
                int(sample.tokens.numel()),
                "gradient_norm",
                call_norm,
                flush=True,
            )
            losses.append(float(loss.detach()))
            roles[sample.role] += 1
            return_by_role.setdefault(sample.role, []).append(reward_return)
        params = [p for p in policy.model.parameters() if p.requires_grad]
        grad_norm = torch.nn.utils.clip_grad_norm_(
            params, max_grad_norm, error_if_nonfinite=True
        )
        if not float(grad_norm) > 0:
            return {
                "updated": False,
                "reason": "zero policy gradient",
                "roles": dict(roles),
            }
        policy.optimizer.step()
    finally:
        policy.optimizer.zero_grad(set_to_none=True)
        policy.model.eval()
    policy.version += 1
    for role, values in return_by_role.items():
        mean = sum(values) / len(values)
        policy.baselines[role] = 0.9 * frozen_baseline.get(role, 0.0) + 0.1 * mean
    after = parameter_digest(policy.model)
    return {
        "updated": True,
        "algorithm": "on-policy-token-REINFORCE-role-EMA",
        "policy_version": policy.version,
        "samples": len(selected),
        "response_tokens": denominator,
        "roles": dict(roles),
        "per_call_gradient_norms": role_gradient_norms,
        "loss": sum(losses),
        "grad_norm": float(grad_norm),
        "baseline_before": frozen_baseline,
        "baseline_after": dict(policy.baselines),
        "probability_parity": parity,
        "weights_before": before,
        "weights_after": after,
        "weights_changed": before != after,
    }


class JointQwenPolicy:
    def __init__(
        self,
        model_path,
        *,
        revision=None,
        max_pixels=65536,
        temperature=0.8,
        lr=1e-6,
        rank=8,
    ):
        import torch
        from peft import LoraConfig, get_peft_model
        from transformers import (
            AutoModelForImageTextToText,
            AutoProcessor,
            BitsAndBytesConfig,
        )

        from .graph_fast_attention import install

        if not 0 < temperature <= 2 or not 0 < lr <= 0.001 or rank < 1:
            raise ValueError("invalid policy hyperparameters")
        self.torch = torch
        self.version = 0
        self.baselines = {}
        self.samples = []
        self.calls = []
        self.next_id = 0
        self.temperature = temperature
        fast = install()
        self.processor = AutoProcessor.from_pretrained(
            model_path, revision=revision, max_pixels=max_pixels, min_pixels=3136
        )
        base = AutoModelForImageTextToText.from_pretrained(
            model_path,
            revision=revision,
            dtype=torch.bfloat16,
            device_map={"": "cuda:0"},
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
        targets = [
            n
            for n, m in base.named_modules()
            if ".language_model.layers." in n
            and isinstance(
                m, (torch.nn.Linear, __import__("bitsandbytes").nn.Linear4bit)
            )
        ]
        if not targets:
            raise RuntimeError("no language-only LoRA targets")
        self.model = get_peft_model(
            base,
            LoraConfig(
                r=rank,
                lora_alpha=2 * rank,
                lora_dropout=0.0,
                target_modules=targets,
                task_type="CAUSAL_LM",
                bias="none",
            ),
        )
        # No prepare_model_for_kbit_training: avoid promoting the huge embedding
        # table to FP32. Only the fresh language LoRA is trainable.
        self.model.enable_input_require_grads()
        self.model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        for m in self.model.modules():
            if isinstance(m, torch.nn.Dropout):
                m.p = 0.0
        self.optimizer = torch.optim.AdamW(
            [p for p in self.model.parameters() if p.requires_grad],
            lr=lr,
            weight_decay=0.0,
        )
        self.model.eval()
        self.stats = {
            "model": str(model_path),
            "revision": revision,
            "quantization": "nf4",
            "temperature": temperature,
            "top_k": 0,
            "top_p": 1,
            "shared_roles": True,
            "rank": rank,
            "initial_adapter": "fresh-zero-B-language-only",
            "fast_attention": fast,
            "max_pixels": max_pixels,
            "trainable_parameters": sum(
                p.numel() for p in self.model.parameters() if p.requires_grad
            ),
        }

    def encode(self, request):
        from PIL import Image

        messages = []
        for m in request["messages"]:
            content = m["content"]
            if isinstance(content, list):
                parts = []
                for item in content:
                    if item["type"] == "image_url":
                        data = item["image_url"]["url"]
                        if not data.startswith("data:image/"):
                            raise ValueError("inline public screenshots required")
                        im = Image.open(
                            io.BytesIO(base64.b64decode(data.split(",", 1)[1]))
                        ).convert("RGB")
                        parts.append({"type": "image", "image": im})
                    elif item["type"] == "text":
                        parts.append(item)
                content = parts
            messages.append({"role": m["role"], "content": content})
        return self.processor.apply_chat_template(
            messages,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            add_generation_prompt=True,
            enable_thinking=False,
        )

    def complete(self, request):
        from transformers import (
            GenerationConfig,
            StoppingCriteria,
            StoppingCriteriaList,
        )

        from submission.json_boundary import complete_json_object

        torch = self.torch
        started = time.monotonic()
        inputs = self.encode(request)
        cpu_inputs = {k: v.detach().cpu().clone() for k, v in inputs.items()}
        inputs = inputs.to(self.model.device)
        n = inputs["input_ids"].shape[1]
        processor = self.processor

        class JsonBoundary(StoppingCriteria):
            def __call__(self, ids, scores, **kwargs):
                return torch.tensor(
                    [
                        complete_json_object(
                            processor.decode(row[n:], skip_special_tokens=True)
                        )
                        for row in ids
                    ],
                    dtype=torch.bool,
                    device=ids.device,
                )

        # Explicit distribution, without inherited top-k/penalties/forced tokens.
        gen = GenerationConfig(
            max_new_tokens=request.get("max_tokens", 96),
            do_sample=True,
            temperature=self.temperature,
            top_k=0,
            top_p=1.0,
            repetition_penalty=1.0,
            no_repeat_ngram_size=0,
            eos_token_id=self.model.generation_config.eos_token_id,
            pad_token_id=self.model.generation_config.pad_token_id,
            use_cache=True,
            return_dict_in_generate=True,
            output_scores=True,
            disable_compile=True,
        )
        self.model.eval()
        with torch.inference_mode():
            result = self.model.generate(
                **inputs,
                generation_config=gen,
                stopping_criteria=StoppingCriteriaList([JsonBoundary()]),
            )
        tokens = result.sequences[0, n:].detach().cpu().clone()
        if not len(tokens):
            raise ValueError("empty generated response")
        logps = torch.stack(
            [
                score[0].float().log_softmax(-1)[int(token)].detach().cpu()
                for score, token in zip(result.scores, tokens)
            ]
        )
        text = self.processor.decode(tokens, skip_special_tokens=True)
        self.next_id += 1
        role = request.get("metadata", {}).get("agent_role", "main")
        sample = Sample(self.next_id, self.version, role, cpu_inputs, tokens, logps)
        self.samples.append(sample)
        response = {
            "_sample_id": sample.id,
            "choices": [
                {
                    "message": {"content": text},
                    "finish_reason": "stop"
                    if complete_json_object(text) or len(tokens) < gen.max_new_tokens
                    else "length",
                }
            ],
            "usage": {"completion_tokens": len(tokens), "prompt_tokens": n},
        }
        self.calls.append(
            {
                "request": request,
                "response": response,
                "sample_id": sample.id,
                "policy_version": self.version,
                "role": role,
                "generated_token_ids": tokens.tolist(),
                "behavior_logps": logps.tolist(),
                "latency_s": time.monotonic() - started,
            }
        )
        del result, inputs
        return response

    def log_distribution(self, sample, *, training=True):
        torch = self.torch
        inputs = {k: v.to(self.model.device) for k, v in sample.inputs.items()}
        n = inputs["input_ids"].shape[1]
        tokens = sample.tokens.to(self.model.device).unsqueeze(0)
        inputs["input_ids"] = torch.cat([inputs["input_ids"], tokens], 1)
        inputs["attention_mask"] = torch.cat(
            [inputs["attention_mask"], torch.ones_like(tokens)], 1
        )
        if "mm_token_type_ids" in inputs:
            inputs["mm_token_type_ids"] = torch.cat(
                [inputs["mm_token_type_ids"], torch.zeros_like(tokens)], 1
            )
        self.model.train(training)
        logits = (
            self.model(
                **inputs,
                use_cache=False,
                logits_to_keep=torch.arange(
                    n - 1, n + tokens.shape[1] - 1, device=tokens.device
                ),
            )
            .logits[0]
            .float()
            / self.temperature
        )
        return logits.log_softmax(-1)

    def score(self, sample):
        logd = self.log_distribution(sample, training=True)
        return logd.gather(-1, sample.tokens.to(logd.device)[:, None]).squeeze(-1)

    def restore(self, path, *, allow_resolution_change=False):
        import json
        from pathlib import Path

        from peft import get_peft_model_state_dict, set_peft_model_state_dict
        from safetensors.torch import load_file

        path = Path(path)
        metadata = json.loads((path / "policy.json").read_text())
        for key in ["rank", "temperature", "max_pixels"]:
            if key == "max_pixels" and allow_resolution_change:
                continue  # Input preprocessing only; adapter layout/digest still checked.
            if metadata.get(key) != self.stats[key]:
                raise ValueError("resume hyperparameter mismatch: " + key)
        tensors = load_file(path / "adapter/adapter_model.safetensors")
        expected = get_peft_model_state_dict(self.model)
        if tensors.keys() != expected.keys() or any(
            tensors[k].shape != expected[k].shape for k in expected
        ):
            raise ValueError("incompatible adapter tensors")
        set_peft_model_state_dict(self.model, tensors)
        state = self.torch.load(
            path / "learner.pt", map_location="cpu", weights_only=True
        )
        self.optimizer.load_state_dict(state["optimizer"])
        self.restored_distributed_rng = state.get("distributed_rng")
        self.version = state["version"]
        self.baselines = state["baselines"]
        self.stats["resumed_from"] = {
            "checkpoint": str(path),
            "policy_version": self.version,
            "trainable_sha256": metadata["trainable_sha256"],
        }
        self.torch.set_rng_state(state["torch_rng"])
        self.torch.cuda.set_rng_state_all(state["cuda_rng"])
        if parameter_digest(self.model) != metadata["trainable_sha256"]:
            raise ValueError("resume adapter digest mismatch")

    def save(self, path, extra=None):
        from pathlib import Path

        from .graph_workflow import dump

        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(path / "adapter", selected_adapters=["default"])
        self.processor.save_pretrained(path / "processor")
        self.torch.save(
            {
                "optimizer": self.optimizer.state_dict(),
                "version": self.version,
                "baselines": self.baselines,
                "torch_rng": self.torch.get_rng_state(),
                "cuda_rng": self.torch.cuda.get_rng_state_all(),
                "distributed_rng": getattr(self, "distributed_rng_states", None),
            },
            path / "learner.pt",
        )
        dump(
            path / "policy.json",
            {
                **self.stats,
                "policy_version": self.version,
                "baselines": self.baselines,
                "trainable_sha256": parameter_digest(self.model),
                "extra": extra or {},
            },
        )
