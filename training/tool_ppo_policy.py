"""Exact sampled-token probabilities with the existing guarded tool runtime."""

from __future__ import annotations

import copy
import json
import time

import torch

from .joint_policy import JointQwenPolicy, Sample
from .point_head import pointer_slots
from .tool_frozen_policy import FastFrozenToolPolicy


class PPOToolPolicy(FastFrozenToolPolicy):
    supports_tool_ppo = True

    def complete(self, request):
        from transformers import (
            GenerationConfig,
            StoppingCriteria,
            StoppingCriteriaList,
        )

        from submission.json_boundary import complete_json_object

        started = time.monotonic()
        raw_inputs = self.encode(request)
        cpu_inputs = {k: v.detach().cpu().clone() for k, v in raw_inputs.items()}
        inputs = raw_inputs.to(self.model.device)
        n = inputs["input_ids"].shape[1]
        processor = self.processor
        tokenizer = processor.tokenizer

        class Boundary(StoppingCriteria):
            def __call__(self, ids, scores, **kwargs):
                result = []
                for row in ids:
                    last = tokenizer.decode([int(row[-1])], skip_special_tokens=True)
                    result.append(
                        "}" in last
                        and complete_json_object(
                            processor.decode(row[n:], skip_special_tokens=True)
                        )
                    )
                return torch.tensor(result, dtype=torch.bool, device=ids.device)

        gen = GenerationConfig(
            max_new_tokens=request.get("max_tokens", 128),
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
                stopping_criteria=StoppingCriteriaList([Boundary()]),
            )
        tokens = result.sequences[0, n:].detach().cpu().clone()
        if not len(tokens):
            raise ValueError("empty inference response")
        if len(result.scores) != len(tokens):
            raise ValueError("generated-token/score mismatch")
        logps = torch.stack(
            [
                score[0].float().log_softmax(-1)[int(token)].detach().cpu()
                for score, token in zip(result.scores, tokens)
            ]
        )
        if not torch.isfinite(logps).all():
            raise ValueError("nonfinite sampling log probability")
        text = processor.decode(tokens, skip_special_tokens=True)
        self.next_id += 1
        role = request.get("metadata", {}).get("agent_role", "main")
        self.samples.append(
            Sample(self.next_id, self.version, role, cpu_inputs, tokens, logps)
        )
        response = {
            "_sample_id": self.next_id,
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
                "sample_id": self.next_id,
                "policy_version": self.version,
                "role": role,
                "generated_token_ids": tokens.tolist(),
                "behavior_logps": logps.tolist(),
                "latency_s": time.monotonic() - started,
                "inference_only": False,
                "behavior_scores_materialized": True,
            }
        )
        if role == "main":
            try:
                action = json.loads(text)
            except ValueError:
                action = {}
            if isinstance(action, dict) and pointer_slots(action):
                self.pointer_request = copy.deepcopy(request)
                self.pointer_call = self.calls[-1]
                self.pointer_value = {
                    "op": "act",
                    "tool": action.get("tool"),
                    "params": action.get("params"),
                }
        del result, inputs, raw_inputs
        return response

    def log_distribution(self, sample, *, training=True):
        return JointQwenPolicy.log_distribution(self, sample, training=training)
