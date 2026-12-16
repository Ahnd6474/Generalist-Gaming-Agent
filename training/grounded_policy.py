"""Qwen main actor plus an independently checkpointed, differentiable pointer head."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import torch
from transformers import AutoProcessor

from .joint_policy import JointQwenPolicy, parameter_digest
from .point_head import (
    PointHead,
    apply_point,
    feature_request,
    pack_features,
    pointer_slots,
    state_digest,
    viewport,
)


class GroundedQwenPolicy(JointQwenPolicy):
    def __init__(self, *args, point_pixels=262144, **kwargs):
        super().__init__(*args, **kwargs)
        cfg = self.model.config
        hidden = cfg.text_config.hidden_size
        self.point_head = PointHead(hidden).to(self.model.device)
        self.point_processor = AutoProcessor.from_pretrained(
            self.stats["model"],
            max_pixels=point_pixels,
            min_pixels=3136,
            local_files_only=True,
        )
        self.point_pixels = point_pixels
        self.point_enabled = False
        self.point_trained = False
        self.point_updates = 0
        self.stats.update(
            point_architecture="visual-attention-offset-v1",
            point_pixels=point_pixels,
            point_hidden_size=hidden,
        )

    def features(self, request, action, slot):
        default = self.processor
        try:
            self.processor = self.point_processor
            inputs = self.encode(feature_request(request, action, slot)).to(
                self.model.device
            )
        finally:
            self.processor = default
        self.model.eval()
        with torch.no_grad():
            result = self.model(
                **inputs, use_cache=False, output_hidden_states=True, logits_to_keep=1
            )
            hidden = result.hidden_states[-1][0]
            ids = inputs["input_ids"][0]
            image_mask = ids == self.model.config.image_token_id
            visual = hidden[image_mask]
            grid = inputs["image_grid_thw"]
            if len(grid) != 1 or int(grid[0, 0]) != 1:
                raise ValueError("one still public screenshot required")
            merge = self.point_processor.image_processor.merge_size
            rows, cols = int(grid[0, 1]) // merge, int(grid[0, 2]) // merge
            if visual.shape[0] != rows * cols:
                raise ValueError("visual token/grid mismatch")
            y, x = torch.meshgrid(
                (torch.arange(rows, device=hidden.device) + 0.5) / rows,
                (torch.arange(cols, device=hidden.device) + 0.5) / cols,
                indexing="ij",
            )
            feature = {
                "visual": visual.detach().half().cpu(),
                "query": hidden[-1].detach().half().cpu(),
                "positions": torch.stack([x.flatten(), y.flatten()], -1).cpu(),
                "cell_size": torch.tensor([1 / cols, 1 / rows]),
            }
        del result, inputs
        return feature

    def complete(self, request):
        started = time.monotonic()
        response = super().complete(request)
        if (
            not self.point_enabled
            or request.get("metadata", {}).get("agent_role", "main") != "main"
        ):
            return response
        if not self.point_trained:
            raise RuntimeError("untrained pointer head cannot control the game")
        try:
            action = json.loads(response["choices"][0]["message"]["content"])
        except ValueError:
            return response
        if not isinstance(action, dict):
            return response
        predictions = []
        original = json.loads(json.dumps(action))
        size = viewport(request)
        self.point_head.eval()
        for slot in pointer_slots(original):
            features = self.features(request, original, slot)
            with torch.no_grad():
                args = pack_features([features], self.model.device)
                xy, probabilities = self.point_head(*args)
            uv = xy[0].cpu().tolist()
            action = apply_point(action, slot, uv, size)
            predictions.append(
                {
                    "path": list(slot[0]),
                    "keys": list(slot[1:]),
                    "normalized_xy": uv,
                    "max_patch_probability": float(probabilities.max()),
                }
            )
        if predictions:
            response["choices"][0]["message"]["content"] = json.dumps(
                action, separators=(",", ":")
            )
            response["_coordinate_head"] = predictions
            self.calls[-1]["coordinate_head"] = {
                "raw_action": original,
                "predictions": predictions,
                "physical_action_probability": "deterministic head; not token-PPO compatible",
            }
            self.calls[-1]["latency_s"] = time.monotonic() - started
        return response

    def log_distribution(self, sample, *, training=True):
        if self.point_enabled:
            raise RuntimeError(
                "token PPO/CE cannot account for a deterministic coordinate head; disable for token-only SFT"
            )
        return super().log_distribution(sample, training=training)

    def save_grounded(self, path, extra=None, head_optimizer=None):
        from safetensors.torch import save_file

        from .graph_workflow import dump

        path = Path(path)
        self.stats.update(
            algorithm="main-post-return-CE+coordinate-head-MSE",
            coordinate_head_trained=self.point_trained,
            coordinate_head_updates=self.point_updates,
            token_ppo_compatible=False,
        )
        super().save(path, extra)
        tensors = {
            k: v.detach().cpu().contiguous()
            for k, v in self.point_head.state_dict().items()
        }
        save_file(tensors, path / "point_head.safetensors")
        dump(
            path / "point_head.json",
            {
                "format": "gga-point-head-v1",
                "hidden_size": self.point_head.hidden_size,
                "width": self.point_head.width,
                "pixels": self.point_pixels,
                "trained": self.point_trained,
                "updates": self.point_updates,
                "head_sha256": state_digest(self.point_head),
                "file_sha256": hashlib.sha256(
                    (path / "point_head.safetensors").read_bytes()
                ).hexdigest(),
                "trunk_sha256": parameter_digest(self.model),
                "language_pixels": self.stats["max_pixels"],
                "label_units": "x/(original_width-1),y/(original_height-1)",
            },
        )
        if head_optimizer is not None:
            torch.save(head_optimizer.state_dict(), path / "point_optimizer.pt")

    def load_head(self, path):
        from safetensors.torch import load_file

        path = Path(path)
        meta = json.loads((path / "point_head.json").read_text())
        if (
            meta["format"] != "gga-point-head-v1"
            or meta["pixels"] != self.point_pixels
            or meta["language_pixels"] != self.stats["max_pixels"]
            or meta["trunk_sha256"] != parameter_digest(self.model)
        ):
            raise ValueError("head/trunk/preprocessing checkpoint mismatch")
        if (
            hashlib.sha256((path / "point_head.safetensors").read_bytes()).hexdigest()
            != meta["file_sha256"]
        ):
            raise ValueError("pointer checkpoint file changed")
        self.point_head.load_state_dict(load_file(path / "point_head.safetensors"))
        if state_digest(self.point_head) != meta["head_sha256"]:
            raise ValueError("pointer weights changed")
        self.point_trained, self.point_updates = meta["trained"], meta["updates"]
        return meta
