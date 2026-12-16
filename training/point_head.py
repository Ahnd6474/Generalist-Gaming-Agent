"""Differentiable pointer grounding. Labels never enter the feature request."""

from __future__ import annotations

import copy
import hashlib
import json

import torch
from torch import nn
from torch.nn import functional as F


def pointer_slots(action):
    if action.get("op") != "act":
        return []
    params = action.get("params") or {}
    if not isinstance(params, dict):
        return []
    result = []
    if action.get("tool") == "sequence":
        steps = params.get("steps") or []
        if not isinstance(steps, list):
            return []
        for i, step in enumerate(steps):
            if not isinstance(step, dict):
                continue
            if step.get("x") is not None and step.get("y") is not None:
                result.append((("params", "steps", i), "x", "y"))
    elif action.get("tool") in {"click", "move", "drag", "scroll"}:
        if params.get("x") is not None and params.get("y") is not None:
            result.append((("params",), "x", "y"))
        if (
            action.get("tool") == "drag"
            and params.get("x2") is not None
            and params.get("y2") is not None
        ):
            result.append((("params",), "x2", "y2"))
    return result


def at_path(value, path):
    for key in path:
        value = value[key]
    return value


def sanitize_action(action):
    value = copy.deepcopy(action)
    for path, xkey, ykey in pointer_slots(value):
        params = at_path(value, path)
        params.pop(xkey)
        params.pop(ykey)
    return value


def feature_request(request, action, slot):
    value = copy.deepcopy(request)
    # Public request and action semantics only. No teacher xy, box or image mask.
    value["messages"][-1]["content"].append(
        {
            "type": "text",
            "text": json.dumps(
                {
                    "pointer_grounding": {
                        "action_without_coordinates": sanitize_action(action),
                        "slot_path": list(slot[0]),
                        "keys": list(slot[1:]),
                        "instruction": "Locate the intended visible target for this pointer action.",
                    }
                },
                separators=(",", ":"),
            ),
        }
    )
    return value


def viewport(request):
    for message in request["messages"]:
        if message["role"] != "user" or not isinstance(message["content"], list):
            continue
        for part in message["content"]:
            if part.get("type") != "text":
                continue
            for line in part["text"].splitlines():
                try:
                    game = json.loads(line).get("game", {})
                    if game.get("width") and game.get("height"):
                        return int(game["width"]), int(game["height"])
                except (ValueError, TypeError, AttributeError):
                    continue
    raise ValueError("public original viewport missing")


def apply_point(action, slot, xy, size):
    value = copy.deepcopy(action)
    params = at_path(value, slot[0])
    for key, v, limit in zip(slot[1:], xy, size):
        if not __import__("math").isfinite(float(v)) or limit < 2:
            raise ValueError("invalid coordinate prediction")
        params[key] = round(max(0.0, min(1.0, float(v))) * (limit - 1))
    return value


def state_digest(module):
    h = hashlib.sha256()
    for name, value in sorted(module.state_dict().items()):
        h.update(name.encode())
        h.update(value.detach().float().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


class PointHead(nn.Module):
    """Instruction-conditioned spatial attention plus bounded subpatch offset."""

    def __init__(self, hidden_size, width=128):
        super().__init__()
        self.hidden_size, self.width = hidden_size, width
        self.norm = nn.LayerNorm(hidden_size, elementwise_affine=False)
        self.key = nn.Linear(hidden_size, width)
        self.query = nn.Linear(hidden_size, width)
        self.position = nn.Sequential(nn.Linear(2, width), nn.Tanh())
        self.score = nn.Linear(width, 1)
        self.offset = nn.Linear(width, 2)
        nn.init.zeros_(self.offset.weight)
        nn.init.zeros_(self.offset.bias)

    def forward(self, visual, query, positions, mask, cell_size):
        feature = torch.tanh(
            self.key(self.norm(visual.float()))
            + self.query(self.norm(query.float()))[:, None]
            + self.position(positions.float())
        )
        logits = self.score(feature).squeeze(-1).masked_fill(~mask, -1e9)
        probabilities = logits.softmax(-1)
        center = (probabilities[..., None] * positions).sum(1)
        pooled = (probabilities[..., None] * feature).sum(1)
        offset = self.offset(pooled).tanh() * cell_size * 0.5
        return (center + offset).clamp(0, 1), probabilities


def pack_features(records, device):
    n = max(len(x["visual"]) for x in records)
    hidden = records[0]["query"].numel()
    visual = torch.zeros(len(records), n, hidden, device=device)
    positions = torch.zeros(len(records), n, 2, device=device)
    mask = torch.zeros(len(records), n, dtype=torch.bool, device=device)
    for i, item in enumerate(records):
        k = len(item["visual"])
        visual[i, :k] = item["visual"].to(device).float()
        positions[i, :k] = item["positions"].to(device).float()
        mask[i, :k] = True
    return (
        visual,
        torch.stack([x["query"] for x in records]).to(device).float(),
        positions,
        mask,
        torch.stack([x["cell_size"] for x in records]).to(device).float(),
    )


def point_loss(xy, probabilities, positions, target, valid, *, heatmap_weight=0.02):
    """MSE is on continuous predictions, never parsed/discrete JSON tokens."""
    valid = valid.bool()
    if not valid.any():
        zero = xy.sum() * 0
        return zero, {"mse": 0.0, "heatmap_ce": 0.0, "labelled": 0}
    mse = F.mse_loss(xy[valid], target[valid])
    distance = ((positions[valid] - target[valid, None]) ** 2).sum(-1)
    distance = distance.masked_fill((positions[valid] == 0).all(-1), float("inf"))
    nearest = distance.argmin(-1)
    heatmap = F.nll_loss(probabilities[valid].clamp_min(1e-12).log(), nearest)
    return mse + heatmap_weight * heatmap, {
        "mse": float(mse.detach()),
        "heatmap_ce": float(heatmap.detach()),
        "labelled": int(valid.sum()),
    }


def boxed_point_loss(
    xy,
    probabilities,
    positions,
    target,
    valid,
    boxes,
    *,
    heatmap_weight=0.05,
    box_weight=0.02,
):
    """Continuous regression plus a target-size-normalized penalty outside visible boxes."""
    loss, metrics = point_loss(
        xy, probabilities, positions, target, valid, heatmap_weight=heatmap_weight
    )
    labelled = valid.bool() & torch.isfinite(boxes).all(-1)
    if labelled.any():
        b = boxes[labelled]
        extent = (b[:, 2:] - b[:, :2]).clamp_min(0.008)
        outside = (
            F.relu(b[:, :2] - xy[labelled]) + F.relu(xy[labelled] - b[:, 2:])
        ) / extent
        box_loss = F.smooth_l1_loss(outside, torch.zeros_like(outside))
        loss = loss + box_weight * box_loss
        metrics["box_loss"] = float(box_loss.detach())
        metrics["box_labelled"] = int(labelled.sum())
    else:
        metrics.update(box_loss=0.0, box_labelled=0)
    return loss, metrics
