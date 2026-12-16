"""Privileged training-only lifecycle reward, separate from the game score."""

from __future__ import annotations

import math


def validate_startup(cfg):
    for key in ["wait_cost_per_second", "success_bonus", "failure_penalty"]:
        if not math.isfinite(cfg[key]) or cfg[key] <= 0:
            raise ValueError(
                "positive finite startup reward parameter required: " + key
            )
    return cfg


class StartupReward:
    def __init__(self, cfg):
        self.cfg = validate_startup(cfg)
        self.started = False
        self.saw_menu = False
        self.wait_s = 0.0
        self.success_paid = False
        self.failed = False
        self.start_latency_s = None

    def initialize(self, reading):
        state = reading.get("state")
        self.saw_menu |= state == "menu"
        # An already running/auto-starting game earns no agent startup bonus.
        self.started |= state in {"playing", "terminal"} and bool(
            reading.get("metric_valid")
        )

    def transition(self, before, after, duration_s, elapsed_s, *, final=False):
        if not math.isfinite(duration_s) or duration_s < 0:
            raise ValueError("invalid startup interval")
        a, b = before.get("state"), after.get("state")
        self.saw_menu |= a == "menu" or b == "menu"
        value = None
        events = []
        if a == "menu" and b == "menu" and not self.started:
            self.wait_s += duration_s
            value = -self.cfg["wait_cost_per_second"] * duration_s
            events.append("waiting_in_menu")
        if (
            a == "menu"
            and b in {"playing", "terminal"}
            and after.get("metric_valid")
            and not self.started
        ):
            self.started = True
            self.start_latency_s = elapsed_s
            self.success_paid = True
            self.wait_s += duration_s
            value = (
                self.cfg["success_bonus"]
                - self.cfg["wait_cost_per_second"] * duration_s
            )
            events.append("first_menu_to_play")
        elif b == "playing" and after.get("metric_valid"):
            self.started = True
        # Unknown/loading/unavailable states never become invented game rewards.
        if (
            final
            and self.saw_menu
            and not self.started
            and not self.failed
            and b == "menu"
        ):
            value = (value or 0.0) - self.cfg["failure_penalty"]
            self.failed = True
            events.append("episode_ended_before_start")
        return value, events

    def summary(self):
        return {
            "started": self.started,
            "saw_menu": self.saw_menu,
            "wait_seconds": self.wait_s,
            "success_bonus_paid": self.success_paid,
            "failed_to_start": self.failed,
            "start_latency_s": self.start_latency_s,
            "training_only": True,
        }
