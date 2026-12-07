"""Bounded replay with lazy JPEG decoding and explicit reward/action masks."""

from __future__ import annotations

import hashlib
import io
import math
import random
import re
from dataclasses import dataclass
from pathlib import Path

import torch
from gga.protocol import Action
from PIL import Image, ImageOps

from .actions import ActionCatalog
from .dataset import iter_sequences

CONTEXT_SIZE = 112
IMAGE_SIZE = 64


def context_features(observation) -> list[float]:
    """Only actor-visible fields; never score, reward or privileged reader details."""
    info = observation.info if hasattr(observation, "info") else observation["info"]
    get = (
        (lambda name, default: getattr(observation, name, default))
        if hasattr(observation, "info")
        else observation.get
    )
    features = [0.0] * CONTEXT_SIZE
    words = re.findall(
        r"[a-z0-9_]+",
        str(info.get("description", "")).lower()
        + " "
        + str(info.get("controls", "")).lower(),
    )
    for word in words:
        code = int.from_bytes(
            hashlib.blake2b(word.encode(), digest_size=4).digest(), "little"
        )
        features[code % 64] += 1 / max(1, math.sqrt(len(words)))
    held = get("held", {})
    for key in held.get("keys", []):
        code = int.from_bytes(
            hashlib.blake2b(key.encode(), digest_size=4).digest(), "little"
        )
        features[64 + code % 32] = 1
    for index, button in enumerate(("left", "middle", "right")):
        features[96 + index] = float(button in held.get("buttons", []))
    pointer = held.get("pointer") or [0, 0]
    features[99:107] = [
        min(1, get("elapsed_s", 0) / 600),
        min(1, info.get("remaining_s", 600) / 600),
        info.get("width", 640) / 1920,
        info.get("height", 640) / 1080,
        min(1, get("program_left_s", 0) / 10),
        pointer[0] / max(1, info.get("width", 640) - 1),
        pointer[1] / max(1, info.get("height", 640) - 1),
        float(get("last_action", {}).get("ok", True)),
    ]
    return features


def image_tensor(source: bytes | str | Path) -> torch.Tensor:
    stream = io.BytesIO(source) if isinstance(source, bytes) else source
    with Image.open(stream) as image:
        image = ImageOps.pad(
            image.convert("RGB"),
            (IMAGE_SIZE, IMAGE_SIZE),
            method=Image.Resampling.BILINEAR,
        )
        pixels = torch.frombuffer(bytearray(image.tobytes()), dtype=torch.uint8)
        return pixels.reshape(IMAGE_SIZE, IMAGE_SIZE, 3).permute(2, 0, 1).clone()


@dataclass(frozen=True)
class Transition:
    previous: bytes | str
    current: bytes | str
    following: bytes | str
    context: list[float]
    next_context: list[float]
    action: int
    reward: float | None
    terminated: bool
    truncated: bool
    accepted: bool
    dt: float
    terminal_valid: bool = True


class ReplayBuffer:
    def __init__(self, capacity=10000, seed=0):
        if type(capacity) is not int or capacity < 1:
            raise ValueError("replay capacity must be a positive integer")
        self.capacity = capacity
        self.random = random.Random(seed)
        self.items: list[Transition] = []
        self.position = 0
        self.seen = 0

    def __len__(self):
        return len(self.items)

    def add(self, transition: Transition, *, reservoir=False):
        self.seen += 1
        if len(self.items) < self.capacity:
            self.items.append(transition)
        elif reservoir:
            index = self.random.randrange(self.seen)
            if index < self.capacity:
                self.items[index] = transition
        else:
            self.items[self.position] = transition
            self.position = (self.position + 1) % self.capacity

    def sample(self, batch_size: int, device="cpu") -> dict[str, torch.Tensor]:
        if not self.items or batch_size < 1:
            raise ValueError(
                "sampling requires a nonempty replay and positive batch size"
            )
        samples = self.random.choices(self.items, k=batch_size)
        cache = {}

        def pixels(source):
            if source not in cache:
                cache[source] = image_tensor(source)
            return cache[source]

        states = [
            torch.cat((pixels(item.previous), pixels(item.current))) for item in samples
        ]
        next_states = [
            torch.cat((pixels(item.current), pixels(item.following)))
            for item in samples
        ]
        batch = {
            "images": torch.stack(states),
            "next_images": torch.stack(next_states),
            "context": torch.tensor(
                [item.context for item in samples], dtype=torch.float32
            ),
            "next_context": torch.tensor(
                [item.next_context for item in samples], dtype=torch.float32
            ),
            "actions": torch.tensor(
                [item.action for item in samples], dtype=torch.long
            ),
            "rewards": torch.tensor(
                [item.reward if item.reward is not None else 0 for item in samples],
                dtype=torch.float32,
            ),
            "reward_valid": torch.tensor(
                [item.reward is not None for item in samples], dtype=torch.bool
            ),
            "terminated": torch.tensor(
                [item.terminated for item in samples], dtype=torch.bool
            ),
            "truncated": torch.tensor(
                [item.truncated for item in samples], dtype=torch.bool
            ),
            "accepted": torch.tensor(
                [item.accepted for item in samples], dtype=torch.bool
            ),
            "terminal_valid": torch.tensor(
                [item.terminal_valid for item in samples], dtype=torch.bool
            ),
            "dt": torch.tensor([item.dt for item in samples], dtype=torch.float32),
        }
        batch["images"] = batch["images"].float().div_(255)
        batch["next_images"] = batch["next_images"].float().div_(255)
        return {key: value.to(device) for key, value in batch.items()}


def load_replay(
    root: Path, catalog: ActionCatalog, buffer: ReplayBuffer, *, split="train"
) -> dict:
    stats = {
        "transitions": 0,
        "loaded": 0,
        "unsupported_actions": 0,
        "rejected_actions": 0,
    }
    previous_episode = None
    previous_image = None
    for sequence in iter_sequences(root, 1, split=split):
        row = sequence["transitions"][0]
        current, following = sequence["images"]
        if sequence["episode"] != previous_episode:
            previous_image = current
        previous_episode = sequence["episode"]
        observation = row["observation"]
        info = observation["info"]
        action = Action(row["action"]["tool"], row["action"]["params"])
        index = catalog.encode(action, info["width"], info["height"])
        stats["transitions"] += 1
        if index is None:
            stats["unsupported_actions"] += 1
        else:
            dt = row["next_observation"]["elapsed_s"] - observation["elapsed_s"]
            if not math.isfinite(dt) or dt <= 0:
                raise ValueError("training transitions must advance game time")
            reward = row["reward"] if row["reward_valid"] else None
            if reward is not None and (
                isinstance(reward, bool)
                or not isinstance(reward, (int, float))
                or not math.isfinite(reward)
            ):
                raise ValueError("valid rewards must be finite numbers")
            buffer.add(
                Transition(
                    previous_image,
                    current,
                    following,
                    context_features(observation),
                    context_features(row["next_observation"]),
                    index,
                    reward,
                    row["terminated"],
                    row["truncated"],
                    row["action_accepted"],
                    dt,
                    row.get("info", {}).get("reading", {}).get("state")
                    != "unavailable",
                ),
                reservoir=True,
            )
            stats["loaded"] += 1
            stats["rejected_actions"] += int(not row["action_accepted"])
        previous_image = current
    stats["coverage"] = stats["loaded"] / max(1, stats["transitions"])
    return stats
