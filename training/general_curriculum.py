"""Validated, ability-balanced sampling and non-reset-farmable training reward."""

from __future__ import annotations

import hashlib
import json
import math
import random

from . import ROOT
from .general_games import GAMES
from .registry import get_game

ABILITIES = {
    "continuous": ["general_pong_v1", "general_breakout_v1"],
    "combat": ["general_invaders_v1"],
    "timing": ["general_gravity_v1"],
    "planning": ["general_maze_v1", "general_laser_v1"],
    "memory": ["general_memory_v1"],
    "pointing": ["general_target_v1"],
    "resources": ["general_dive_v1", "general_tower_v2"],
    "strategy": ["external_2048_v2", "general_mines_v1"],
    "official_rehearsal": ["off_line", "asteroid_capitalist", "blarglike"],
}


def scheduled_game(index, seed=123):
    """Exactly 24 external and 8 rehearsal episodes in every 32-episode block."""
    if type(index) is not int or index < 0:
        raise ValueError("nonnegative episode index required")
    block, offset = divmod(index, 32)
    groups = [g for g in ABILITIES if g != "official_rehearsal" for _ in range(3)]
    groups += ["official_rehearsal"] * 8
    random.Random(seed + block * 1009).shuffle(groups)
    group = groups[offset]
    n = 8 if group == "official_rehearsal" else 3
    occurrence = groups[:offset].count(group)
    games = ABILITIES[group]
    return group, games[(block * n + occurrence) % len(games)]


def file_sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def validate_config(cfg, *, require_ready=True):
    if cfg.get("schema") != "general-game-training-v1":
        raise ValueError("wrong general curriculum schema")
    if cfg.get("abilities") != ABILITIES:
        raise ValueError("ability membership differs from reviewed curriculum")
    train = {g for games in ABILITIES.values() for g in games}
    if set(cfg["heldout_games"]) & train:
        raise ValueError("heldout game leaked into training")
    if cfg["heldout_games"] != ["cavebots"]:
        raise ValueError("official heldout must remain cavebots")
    a, b = cfg["train_seed_start"], cfg["train_seed_stop"]
    if type(a) is not int or type(b) is not int or not 0 <= a < b:
        raise ValueError("invalid finite training seed range")
    if not cfg["eval_seeds"] or any(a <= s < b for s in cfg["eval_seeds"]):
        raise ValueError("training and evaluation seeds overlap")
    if cfg["episodes"] < 1 or cfg["episodes"] > b - a:
        raise ValueError("episode cap exceeds unique train seed range")
    for k in ["seconds", "lr", "lr_final", "budget_hours", "minimum_free_gib"]:
        if not math.isfinite(cfg[k]) or cfg[k] <= 0:
            raise ValueError("invalid " + k)
    if not 0 < cfg["lr_final"] <= cfg["lr"] <= 1e-4 or cfg["seconds"] > 600:
        raise ValueError("unsafe learning rate or episode duration")
    if (
        cfg["rollout_mode"] != "fixed-step"
        or cfg["grounding_mode"] != "frozen-parent-branch"
    ):
        raise ValueError("explicit clock and grounding modes required")
    if (
        cfg["episodes"] % cfg["world_size"]
        or cfg["eval_every"] % cfg["world_size"]
        or cfg["save_every"] < 1
    ):
        raise ValueError("episode/evaluation periods must fit the GPU world size")
    calibration = cfg["reward_calibration"]
    path = ROOT / calibration["path"]
    if file_sha(path) != calibration["sha256"]:
        raise ValueError("reward calibration changed")
    controls = json.loads(path.read_text())
    if any(not a <= r["seed"] < b for r in controls["episodes"]):
        raise ValueError("reward floor must be calibrated on training seeds")
    if cfg["reward_floors"].get("general_gravity_v1") != controls["training_floor"]:
        raise ValueError("calibrated idle floor differs")
    if cfg["world_size"] != 2:
        raise ValueError("this preparation targets the two authorized GPUs")
    if (
        cfg["kl"]["reference_policy_version"] != 71
        or cfg["kl"]["mode"] != "penalty_only"
    ):
        raise ValueError("pinned policy71 reference penalty required")
    if cfg["kl"]["beta"] != 0.02:
        raise ValueError("reference penalty changed")
    from .joint_ppo import validate_ppo

    validate_ppo(cfg["ppo"])
    parent = ROOT / cfg["parent"]
    for file, digest in cfg["parent_pins"].items():
        if file_sha(parent / file) != digest:
            raise ValueError("parent checkpoint changed")
    for game_id in sorted(train):
        game = get_game(game_id)
        if (
            game_id not in {"off_line", "asteroid_capitalist", "blarglike"}
            and game.split != "train"
        ):
            raise ValueError("external game is not train split")
    if require_ready:
        p = ROOT / cfg["readiness"]
        report = json.loads(p.read_text())
        expected = set(GAMES) | {"external_2048_v2"}
        passed = {x["game"] for x in report["games"] if x.get("passed")}
        if report.get("status") != "ready" or passed != expected:
            raise ValueError("12-game GGA conformance is not ready")
        for game_id, pins in report["game_pins"].items():
            game = get_game(game_id)
            if (
                game.provenance.get("content_id") != pins["content_id"]
                or game.provenance.get("reader_sha256") != pins["reader_sha256"]
            ):
                raise ValueError("game differs from verified assets/reader")
    return cfg


class GeneralReward:
    """Per-episode best potential, once-only terminal cost, capped startup bonus.

    A reset cannot re-earn a prior metric. Death/restart is not an achievement.
    Native score/details stay on this private training side.
    """

    def __init__(self, reference, *, floor=0.0, terminal_penalty=0.02, metric_key=None):
        if not math.isfinite(reference) or reference <= floor:
            raise ValueError("reward bounds")
        self.reference, self.floor = reference, floor
        self.metric_key = metric_key
        self.best = 0.0
        self.was_playing = False
        self.start_paid = False
        self.terminal_paid = False
        self.terminal_penalty = terminal_penalty

    def update(self, reading, *, calls=0, tokens=0, invalid=False):
        if reading.get("state") == "menu":
            self.last_state = "menu"
            cost = 0.00001 * calls + 0.0000001 * tokens + 0.001 * bool(invalid)
            return -0.0005 - cost, {
                "valid": True,
                "progress": 0.0,
                "startup": 0.0,
                "terminal": 0.0,
                "menu_wait": -0.0005,
                "cost": cost,
                "potential": self.best,
            }
        if not reading.get("metric_valid") or not math.isfinite(
            reading.get("value", float("nan"))
        ):
            return None, {"valid": False}
        raw = (
            reading.get("details", {}).get(self.metric_key)
            if self.metric_key
            else reading["value"]
        )
        if not isinstance(raw, (int, float)) or not math.isfinite(raw):
            return None, {"valid": False, "missing_metric": self.metric_key}
        potential = min(
            1.0, max(0.0, (raw - self.floor) / (self.reference - self.floor))
        )
        progress = max(0.0, potential - self.best)
        self.best = max(self.best, potential)
        playing = reading["state"] == "playing"
        startup = 0.0
        if playing and not self.start_paid:
            # No reward for naturally auto-starting environments; only menu->play.
            startup = 0.002 if getattr(self, "last_state", None) == "menu" else 0.0
            self.start_paid = True
        terminal = 0.0
        if reading["state"] == "terminal" and not self.terminal_paid:
            if not reading.get("details", {}).get("won", False):
                terminal = -self.terminal_penalty
            self.terminal_paid = True
        cost = 0.00001 * calls + 0.0000001 * tokens + 0.001 * bool(invalid)
        self.last_state = reading["state"]
        return progress + startup + terminal - cost, {
            "valid": True,
            "raw": raw,
            "progress": progress,
            "startup": startup,
            "terminal": terminal,
            "cost": cost,
            "potential": self.best,
        }
