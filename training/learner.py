"""Discrete IQL plus pixel reconstruction and one-step latent dynamics.

Policy improvement uses real replay transitions. The world model is an auxiliary
learner, not an imagined-rollout Dreamer implementation.
"""

from __future__ import annotations

import math
import random
from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch.nn import functional as F

from .actions import ActionCatalog
from .model import GamingModel


@dataclass(frozen=True)
class LearnerConfig:
    latent_size: int = 128
    learning_rate: float = 3e-4
    gamma: float = 0.99
    expectile: float = 0.7
    advantage_beta: float = 3.0
    max_advantage_weight: float = 100.0
    target_tau: float = 0.005
    reward_scale: float = 1.0
    world_weight: float = 1.0
    grad_clip: float = 10.0
    cpu_threads: int = 1
    seed: int = 0

    def __post_init__(self):
        if type(self.latent_size) is not int or not 16 <= self.latent_size <= 1024:
            raise ValueError("latent_size must be in [16, 1024]")
        if type(self.cpu_threads) is not int or self.cpu_threads < 1:
            raise ValueError("cpu_threads must be positive")
        for name in (
            "learning_rate",
            "advantage_beta",
            "max_advantage_weight",
            "reward_scale",
            "grad_clip",
        ):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive and finite")
        for name in ("gamma", "expectile", "target_tau"):
            value = getattr(self, name)
            if not math.isfinite(value) or not 0 < value < 1:
                raise ValueError(f"{name} must be in (0, 1)")
        if not math.isfinite(self.world_weight) or self.world_weight < 0:
            raise ValueError("world_weight must be nonnegative and finite")


def expectile_loss(difference, expectile):
    return torch.where(difference > 0, expectile, 1 - expectile) * difference.square()


def discounted_target(rewards, terminated, dt, next_value, gamma):
    # Time limits bootstrap; true terminal states do not. Discount is per 0.2 s.
    return rewards + (~terminated).float() * gamma ** (dt / 0.2) * next_value


def _masked_mean(values, mask):
    weight = mask.to(values.dtype)
    return (values * weight).sum() / weight.sum().clamp_min(1)


class Learner:
    def __init__(
        self,
        catalog: ActionCatalog,
        config: LearnerConfig | None = None,
        *,
        device="auto",
    ):
        if len(catalog) < 1:
            raise ValueError("learner needs a nonempty action vocabulary")
        self.catalog = catalog
        self.config = config or LearnerConfig()
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA is unavailable in this PyTorch installation")
        torch.set_num_threads(self.config.cpu_threads)
        torch.manual_seed(self.config.seed)
        random.seed(self.config.seed)
        self.model = GamingModel(len(catalog), self.config.latent_size).to(self.device)
        self.target = deepcopy(self.model).requires_grad_(False).eval()
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=self.config.learning_rate
        )
        self.updates = 0

    def update(self, batch):
        cfg = self.config
        batch = {key: value.to(self.device) for key, value in batch.items()}
        self.model.train()
        latent = self.model.encode(batch["images"], batch["context"])
        actions = batch["actions"]
        accepted = batch["accepted"]
        valid = accepted & batch["reward_valid"]
        rewards = batch["rewards"] * cfg.reward_scale
        with torch.no_grad():
            target_latent = self.target.encode(batch["images"], batch["context"])
            target_next = self.target.encode(
                batch["next_images"], batch["next_context"]
            )
            q_reference = (
                torch.minimum(
                    self.target.q1(target_latent), self.target.q2(target_latent)
                )
                .gather(1, actions[:, None])
                .squeeze(1)
            )
            next_latent = self.model.encode(batch["next_images"], batch["next_context"])
            next_value = self.model.value(next_latent).squeeze(1)
            td_target = discounted_target(
                rewards, batch["terminated"], batch["dt"], next_value, cfg.gamma
            )
        values = self.model.value(latent).squeeze(1)
        value_loss = _masked_mean(
            expectile_loss(q_reference - values, cfg.expectile), valid
        )
        q1 = self.model.q1(latent).gather(1, actions[:, None]).squeeze(1)
        q2 = self.model.q2(latent).gather(1, actions[:, None]).squeeze(1)
        q_loss = _masked_mean(
            (q1 - td_target).square() + (q2 - td_target).square(), valid
        )
        with torch.no_grad():
            advantage = torch.where(valid, q_reference - values.detach(), 0)
            weights = (
                (cfg.advantage_beta * advantage)
                .clamp(-20, math.log(cfg.max_advantage_weight))
                .exp()
            )
        actor_loss = _masked_mean(
            F.cross_entropy(self.model.actor(latent), actions, reduction="none")
            * weights,
            accepted,
        )
        predicted, reward_pred, terminal_pred = self.model.predict(
            latent, actions, batch["dt"]
        )
        dynamics_loss = _masked_mean(
            F.smooth_l1_loss(predicted, target_next, reduction="none").mean(1), accepted
        )
        reconstruction_loss = F.mse_loss(
            self.model.reconstruct(latent), batch["images"][:, 3:]
        )
        prediction_pixels_loss = _masked_mean(
            (self.model.reconstruct(predicted) - batch["next_images"][:, 3:])
            .square()
            .mean((1, 2, 3)),
            accepted,
        )
        reward_target = rewards.sign() * rewards.abs().log1p()
        reward_loss = _masked_mean(
            F.smooth_l1_loss(reward_pred, reward_target, reduction="none"), valid
        )
        termination_loss = _masked_mean(
            F.binary_cross_entropy_with_logits(
                terminal_pred, batch["terminated"].float(), reduction="none"
            ),
            accepted & batch["terminal_valid"],
        )
        world_loss = (
            dynamics_loss
            + reconstruction_loss
            + prediction_pixels_loss
            + reward_loss
            + 0.1 * termination_loss
        )
        loss = actor_loss + q_loss + value_loss + cfg.world_weight * world_loss
        if not torch.isfinite(loss):
            raise FloatingPointError(
                "nonfinite learner loss; check rewards and learning rate"
            )
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), cfg.grad_clip)
        if not torch.isfinite(norm):
            self.optimizer.zero_grad(set_to_none=True)
            raise FloatingPointError("nonfinite learner gradients")
        self.optimizer.step()
        with torch.no_grad():
            for target, current in zip(
                self.target.parameters(), self.model.parameters(), strict=True
            ):
                target.lerp_(current, cfg.target_tau)
        self.updates += 1
        return {
            "update": self.updates,
            "loss": loss.item(),
            "actor_loss": actor_loss.item(),
            "q_loss": q_loss.item(),
            "value_loss": value_loss.item(),
            "world_loss": world_loss.item(),
            "dynamics_loss": dynamics_loss.item(),
            "reconstruction_loss": reconstruction_loss.item(),
            "prediction_pixels_loss": prediction_pixels_loss.item(),
            "reward_loss": reward_loss.item(),
            "termination_loss": termination_loss.item(),
            "valid_rewards": int(valid.sum()),
            "accepted_actions": int(accepted.sum()),
            "grad_norm": norm.item(),
        }

    @torch.no_grad()
    def choose(self, images, context, *, deterministic=False, allowed=None):
        self.model.eval()
        latent = self.model.encode(images.to(self.device), context.to(self.device))
        logits = self.model.actor(latent)
        if allowed is not None:
            mask = torch.zeros_like(logits, dtype=torch.bool)
            mask[:, allowed] = True
            if not mask.any():
                raise ValueError(
                    "no vocabulary action is available in this environment"
                )
            logits = logits.masked_fill(~mask, -torch.inf)
        if deterministic:
            return logits.argmax(-1)
        return torch.distributions.Categorical(logits=logits).sample()

    def save(self, path: Path, *, metadata=None):
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        checkpoint = {
            "version": 1,
            "algorithm": "discrete-iql-aux-world-model",
            "torch_version": str(torch.__version__),
            "config": asdict(self.config),
            "catalog": self.catalog.to_dict(),
            "model": self.model.state_dict(),
            "target": self.target.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "updates": self.updates,
            "torch_rng": torch.get_rng_state(),
            "python_rng": random.getstate(),
            "metadata": metadata or {},
        }
        if self.device.type == "cuda":
            checkpoint["cuda_rng"] = torch.cuda.get_rng_state(self.device)
        torch.save(checkpoint, temporary)
        temporary.replace(path)

    @classmethod
    def load(cls, path: Path, *, device="auto", optimizer=True, restore_rng=True):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if (
            checkpoint.get("version") != 1
            or checkpoint.get("algorithm") != "discrete-iql-aux-world-model"
        ):
            raise ValueError("unsupported learner checkpoint")
        learner = cls(
            ActionCatalog.from_dict(checkpoint["catalog"]),
            LearnerConfig(**checkpoint["config"]),
            device=device,
        )
        learner.model.load_state_dict(checkpoint["model"])
        learner.target.load_state_dict(checkpoint["target"])
        if optimizer:
            learner.optimizer.load_state_dict(checkpoint["optimizer"])
        learner.updates = checkpoint["updates"]
        if restore_rng:
            torch.set_rng_state(checkpoint["torch_rng"])
            random.setstate(checkpoint["python_rng"])
            if learner.device.type == "cuda" and "cuda_rng" in checkpoint:
                torch.cuda.set_rng_state(checkpoint["cuda_rng"], learner.device)
        return learner
