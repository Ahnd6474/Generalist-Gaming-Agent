"""Use a trained checkpoint through the same pixel-only Agent.step contract."""

from __future__ import annotations

import os
from pathlib import Path

import torch

from .learner import Learner
from .replay import context_features, image_tensor


class CheckpointAgent:
    def __init__(
        self,
        checkpoint: Path | None = None,
        *,
        learner=None,
        device="auto",
        deterministic=True,
    ):
        if learner is None:
            value = checkpoint or os.environ.get("GGA_POLICY_CHECKPOINT")
            if not value:
                raise ValueError("set GGA_POLICY_CHECKPOINT to a trained checkpoint")
            learner = Learner.load(
                Path(value), device=device, optimizer=False, restore_rng=False
            )
        self.learner = learner
        self.deterministic = deterministic
        self.previous = None
        self.last_elapsed = float("inf")

    def state(self, observation):
        new_game = observation.elapsed_s < self.last_elapsed or (
            observation.elapsed_s == self.last_elapsed and not observation.last_action
        )
        restarted = any(
            item.get("code") in {"reload", "relaunch"}
            for item in observation.last_action.get("dropped", [])
        )
        previous = (
            observation.image
            if new_game or restarted or self.previous is None
            else self.previous
        )
        images = (
            torch.cat((image_tensor(previous), image_tensor(observation.image)))
            .float()
            .div_(255)
            .unsqueeze(0)
        )
        context = torch.tensor([context_features(observation)], dtype=torch.float32)
        return images, context

    def step(self, observation, tools):
        images, context = self.state(observation)
        names = {tool.name for tool in tools}
        allowed = [
            index
            for index, entry in enumerate(self.learner.catalog.entries)
            if entry["tool"] in names
        ]
        index = int(
            self.learner.choose(
                images, context, deterministic=self.deterministic, allowed=allowed
            ).item()
        )
        self.previous = observation.image
        self.last_elapsed = observation.elapsed_s
        action = self.learner.catalog.decode(
            index, observation.info["width"], observation.info["height"]
        )
        action.meta = {
            "source": "trained_policy",
            "action_id": index,
            "learner_updates": self.learner.updates,
        }
        return action
