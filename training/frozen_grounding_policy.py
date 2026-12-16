"""Token PPO with a fixed observation/semantic-action -> coordinate mapping.

A dedicated frozen copy of the parent's LoRA handles grounding features.
Freezing only the MLP would be insufficient when the language LoRA changes.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch
from safetensors.torch import load_file

from .grounded_policy import GroundedQwenPolicy
from .joint_policy import JointQwenPolicy
from .point_head import state_digest


class FrozenGroundingPolicy(GroundedQwenPolicy):
    grounding_name = "grounding827"

    def configure_grounding(self, checkpoint):
        checkpoint = Path(checkpoint).resolve()
        meta = json.loads((checkpoint / "point_head.json").read_text())
        if (
            meta["pixels"] != self.point_pixels
            or meta["language_pixels"] != self.stats["max_pixels"]
        ):
            raise ValueError("frozen grounding preprocessing mismatch")
        source = checkpoint / "adapter/adapter_model.safetensors"
        self.grounding_source = checkpoint
        self.grounding_pins = {
            str(source): hashlib.sha256(source.read_bytes()).hexdigest(),
            str(checkpoint / "point_head.safetensors"): meta["file_sha256"],
        }
        trainable = {n for n, p in self.model.named_parameters() if p.requires_grad}
        rng = torch.get_rng_state()
        cuda_rng = torch.cuda.get_rng_state_all()
        try:
            self.model.load_adapter(
                checkpoint / "adapter",
                adapter_name=self.grounding_name,
                is_trainable=False,
            )
        finally:
            self.model.set_adapter("default")
            for n, p in self.model.named_parameters():
                p.requires_grad_(n in trainable)
            torch.set_rng_state(rng)
            torch.cuda.set_rng_state_all(cuda_rng)
        self.point_head.load_state_dict(
            load_file(checkpoint / "point_head.safetensors")
        )
        self.point_head.requires_grad_(False)
        self.point_head.eval()
        self.point_trained = meta["trained"]
        self.point_updates = meta["updates"]
        self.point_enabled = True
        self.expected_grounding_trunk = meta["trunk_sha256"]
        self.expected_grounding_head = meta["head_sha256"]
        self.verify_grounding()
        self.stats.update(
            coordinate_mapping="frozen-parent-LoRA+frozen-MSE-head",
            coordinate_head_rl_trainable=False,
            token_ppo_compatible=True,
            grounding_checkpoint=str(checkpoint),
            grounding_trunk_sha256=self.expected_grounding_trunk,
            grounding_head_sha256=self.expected_grounding_head,
        )

    def grounding_digest(self):
        h = hashlib.sha256()
        for n, p in self.model.named_parameters():
            if f".{self.grounding_name}." in n:
                if p.requires_grad or p.grad is not None:
                    raise ValueError("grounding adapter became trainable")
                h.update(n.replace(f".{self.grounding_name}.", ".default.").encode())
                h.update(p.detach().float().cpu().contiguous().numpy().tobytes())
        return h.hexdigest()

    def verify_grounding(self):
        for path, digest in self.grounding_pins.items():
            with Path(path).open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                    raise ValueError("frozen grounding source changed")
        if self.grounding_digest() != self.expected_grounding_trunk:
            raise ValueError("frozen grounding trunk changed")
        if any(
            p.requires_grad or p.grad is not None for p in self.point_head.parameters()
        ):
            raise ValueError("grounding head became trainable")
        if state_digest(self.point_head) != self.expected_grounding_head:
            raise ValueError("frozen grounding head changed")
        return {
            "trunk": self.expected_grounding_trunk,
            "head": self.expected_grounding_head,
            "frozen": True,
        }

    def features(self, request, action, slot):
        active = self.model.active_adapter
        trainable = {n for n, p in self.model.named_parameters() if p.requires_grad}
        try:
            self.model.set_adapter(self.grounding_name)
            for p in self.model.parameters():
                p.requires_grad_(False)
            return super().features(request, action, slot)
        finally:
            self.model.set_adapter(active)
            for n, p in self.model.named_parameters():
                p.requires_grad_(n in trainable)
            self.model.eval()

    def log_distribution(self, sample, *, training=True):
        # The complete physical action is a deterministic, FIXED pushforward of
        # sampled text plus the public context. Its latent text probability is
        # valid for PPO; no changing unscored coordinate predictor is hidden here.
        return JointQwenPolicy.log_distribution(self, sample, training=training)

    def complete(self, request):
        response = super().complete(request)
        if self.calls and self.calls[-1].get("coordinate_head"):
            self.calls[-1]["coordinate_head"]["physical_action_probability"] = (
                "sampled text with frozen grounding pushforward"
            )
        return response

    def save(self, path, extra=None):
        self.verify_grounding()
        JointQwenPolicy.save(self, path, extra)
        (Path(path) / "frozen_grounding.json").write_text(
            json.dumps(
                {
                    "format": "frozen-grounding-v1",
                    "checkpoint": str(self.grounding_source),
                    "pins": self.grounding_pins,
                    "trunk_sha256": self.expected_grounding_trunk,
                    "head_sha256": self.expected_grounding_head,
                },
                indent=2,
            )
        )
