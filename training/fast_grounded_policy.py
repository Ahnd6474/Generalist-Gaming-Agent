"""Inference-only Qwen backend: no PPO behavior-score materialization, guarded late pointing."""

from __future__ import annotations

import base64
import copy
import json
import time

import torch

from submission.visual_motor import pointer_guard

from .grounded_policy import GroundedQwenPolicy
from .joint_policy import Sample
from .point_head import at_path, pack_features, pointer_slots, viewport


class FastGroundedPolicy(GroundedQwenPolicy):
    def complete(self, request):
        from transformers import (
            GenerationConfig,
            StoppingCriteria,
            StoppingCriteriaList,
        )

        from submission.json_boundary import complete_json_object

        started = time.monotonic()
        inputs = self.encode(request).to(self.model.device)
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
            output_scores=False,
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
        text = processor.decode(tokens, skip_special_tokens=True)
        self.next_id += 1
        role = request.get("metadata", {}).get("agent_role", "main")
        # IDs/tokens are retained for the audit, but this class cannot produce PPO rollouts.
        self.samples.append(Sample(self.next_id, self.version, role, {}, tokens, None))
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
                "behavior_logps": None,
                "latency_s": time.monotonic() - started,
                "inference_only": True,
                "behavior_scores_materialized": False,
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
        return response

    def refine(self, action, obs):
        if not self.point_enabled or not self.point_trained:
            return action
        value = {
            "op": "act",
            "tool": action.tool,
            "params": copy.deepcopy(action.params),
        }
        slots = pointer_slots(value)
        if (
            not slots
            or not hasattr(self, "pointer_request")
            or value != self.pointer_value
        ):
            return action
        call = self.pointer_call
        request = copy.deepcopy(self.pointer_request)
        for message in request["messages"]:
            if isinstance(message.get("content"), list):
                for part in message["content"]:
                    if part.get("type") == "image_url":
                        part["image_url"] = {
                            "url": "data:image/jpeg;base64,"
                            + base64.b64encode(obs.image).decode()
                        }
        size = viewport(request)
        decisions = []
        for slot in slots:
            params = at_path(value, slot[0])
            raw = [params[key] for key in slot[1:]]
            features = self.features(request, value, slot)
            self.point_head.eval()
            with torch.no_grad():
                xy, probabilities = self.point_head(
                    *pack_features([features], self.model.device)
                )
            proposed = (xy[0].cpu() * torch.tensor([size[0] - 1, size[1] - 1])).tolist()
            confidence = float(probabilities.max())
            accepted, reason = pointer_guard(
                raw,
                proposed,
                confidence=confidence,
                size=size,
                max_shift_px=8 if action.tool == "click" else 16,
            )
            for key, number in zip(slot[1:], accepted):
                params[key] = number
            decisions.append(
                {
                    "raw_xy": raw,
                    "proposed_xy": proposed,
                    "final_xy": list(accepted),
                    "confidence": confidence,
                    "reason": reason,
                    "public_frame": obs.frame,
                }
            )
        call["guarded_coordinate_head"] = decisions
        action.params.update(value["params"])
        action.meta["guarded_coordinate_head"] = decisions
        return action

    def log_distribution(self, *args, **kwargs):
        raise RuntimeError(
            "FastGroundedPolicy is inference-only; no behavior log probabilities for PPO/SFT"
        )
