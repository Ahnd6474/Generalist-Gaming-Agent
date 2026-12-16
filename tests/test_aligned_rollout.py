"""Execution/credit alignment, reward scale and public-only loop feedback tests."""

import io
import json
import tempfile
import unittest
from collections import deque
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from PIL import Image

from training import ROOT
from training.aligned_rollout import (
    close_interval,
    fresh_after_effect,
    play_aligned_episode,
    reward_boundary,
)
from training.behavior_feedback import feedback_text, image_change, repeated_count
from training.joint_online import BestScoreReward
from training.joint_policy import Sample

Action = __import__("gga.protocol", fromlist=["Action"]).Action


def config():
    return {
        "train_games": ["asteroid_capitalist"],
        "heldout_games": ["cavebots"],
        "train_seeds": [913099],
        "eval_seeds": [914001],
        "seconds": 10,
        "max_decisions": 3,
        "gamma_per_second": 0.997,
        "save_rollout_tensors": False,
        "runtime": {},
        "call_cost": 1e-5,
        "token_cost": 1e-7,
        "time_cost": 1e-6,
        "invalid_cost": 1e-4,
        "settle_frames": 4,
        "startup_reward": {
            "success_bonus": 0.005,
            "wait_cost_per_second": 0.00005,
            "failure_penalty": 0.01,
        },
        "reward_balance": {
            "progress_scale": 100,
            "progress_cap": 0.1,
            "stagnation_penalty": 0.00005,
            "stagnation_image_threshold": 0.006,
        },
    }


def image():
    out = io.BytesIO()
    Image.new("RGB", (32, 18), "white").save(out, format="JPEG")
    return out.getvalue()


class FakeClock:
    def __init__(self, owner):
        self.owner = owner

    @property
    def episode_frame(self):
        return round(self.owner.now * 20)


class FakeGame:
    last = None

    def __init__(self, game):
        FakeGame.last = self
        self.now = 0.0
        self.start_at = None
        self.reading = {}
        self.driver_error = None
        self.best_value = None
        self.actions = []
        self._browser = None
        self.stopped = False
        self.render_stats = {"state_s": {}, "hangs": 0, "input_timeouts": 0}

    def initialize(self, cfg):
        self.limit = cfg["minutes"] * 60

    def is_terminal(self):
        return self.now >= self.limit

    def get_score(self):
        playing = self.start_at is not None and self.now >= self.start_at
        self.reading = {
            "state": "playing" if playing else "menu",
            "metric_valid": playing,
            "value": 0,
            "best_value": 0 if playing else None,
        }
        if playing:
            self.best_value = 0
        return 0.0

    def get_observation(self):
        self.now = min(self.limit, self.now + 0.2)
        self.get_score()
        return SimpleNamespace(
            image=image(),
            elapsed_s=self.now,
            frame=round(self.now * 20),
            info={
                "remaining_s": max(0, self.limit - self.now),
                "width": 1600,
                "height": 1000,
                "fps": 20,
                "controls": "Click Play, use arrows and left mouse to fire.",
            },
            held={},
            program=[],
            program_left_s=0.0,
            last_action={},
            history=[],
            frames=[],
        )

    def handle_tool(self, tool, params):
        self.actions.append((tool, params))
        frame = round(self.now * 20)
        if tool == "click" and params.get("x") == 800:
            self.start_at = self.now + 0.1
        return {"ok": True, "frame": frame, "run_frame": frame, "received_frame": frame}

    def tools(self):
        return []

    def stop(self):
        self.get_score()
        self.stopped = True


class ScriptAgent:
    late = 0

    def __init__(self, backend, *args):
        self.backend = backend
        self.recent = deque(maxlen=8)
        self.last_trace = {}
        self.i = 0

    def step(self, obs, tools):
        game = FakeGame.last
        self.i += 1
        game.now += 12.0 if self.i == ScriptAgent.late else 1.4
        action = Action(
            "click",
            {
                "x": 800 if self.i == 1 else 640,
                "y": 650 if self.i == 1 else 540,
                "button": "left",
            },
        )
        self.last_trace = {"status": "complete", "events": []}
        self.recent.append(
            {"requested": {"tool": action.tool, "params": action.params}}
        )
        p = self.backend
        sid = len(p.samples) + 1
        p.samples.append(
            Sample(sid, p.version, "main", {}, torch.tensor([1]), torch.zeros(1))
        )
        p.calls.append(
            {
                "sample_id": sid,
                "role": "main",
                "request": {"messages": [{"role": "system", "content": "public"}]},
                "response": {
                    "usage": {"completion_tokens": 1},
                    "choices": [{"message": {"content": "{}"}}],
                },
            }
        )
        return action


class AlignedTests(unittest.TestCase):
    def play(self, late=0):
        ScriptAgent.late = late
        p = SimpleNamespace(torch=torch, calls=[], samples=[], version=730)
        definition = SimpleNamespace(
            spec=SimpleNamespace(
                scoring={"reference": 100, "floor": 0, "direction": "maximize"}
            ),
            reader=None,
        )
        with tempfile.TemporaryDirectory(dir=ROOT / ".tools") as tmp:
            with (
                patch("training.aligned_rollout.Game", FakeGame),
                patch(
                    "training.aligned_rollout.TrainingBrowser",
                    lambda *a: FakeClock(FakeGame.last),
                ),
                patch("training.aligned_rollout.get_game", lambda x: definition),
                patch("training.aligned_rollout.CorrectedDelegatingAgent", ScriptAgent),
            ):
                row, ss, rr = play_aligned_episode(
                    p,
                    Path(tmp),
                    config(),
                    game_id="asteroid_capitalist",
                    seed=913099,
                    label="case",
                    learn=True,
                )
            records = [
                json.loads(x)
                for x in (Path(tmp) / "case/transitions.jsonl").read_text().splitlines()
            ]
        return row, ss, rr, records

    def test_previous_click_gets_start_success_before_wrong_click_executes(self):
        row, ss, rr, records = self.play()
        self.assertIn("first_menu_to_play", records[0]["startup_events"])
        self.assertGreater(records[0]["startup_reward"], 0)
        self.assertEqual(records[0]["action"]["params"]["x"], 800)
        self.assertNotIn("first_menu_to_play", records[1]["startup_events"])
        self.assertEqual(records[1]["reading_before"]["state"], "playing")
        self.assertEqual(len(ss), len(rr))
        self.assertLessEqual(
            records[0]["reward_end_frame"], records[1]["execution"]["frame"]
        )
        self.assertEqual(row["status"], "complete")

    def test_late_unexecuted_reply_has_no_reward_and_preserves_previous_credit(self):
        _, _ss, rr, records = self.play(late=2)
        self.assertEqual(len(FakeGame.last.actions), 1)
        self.assertGreater(rr[0], 0)
        self.assertIsNone(rr[1])
        self.assertEqual(records[1]["reward_source"], "unexecuted")

    def test_episode_ends_during_first_inference_no_phantom_action_or_start_bonus(self):
        _, _ss, rr, records = self.play(late=1)
        self.assertEqual(FakeGame.last.actions, [])
        self.assertEqual(rr, [None])
        self.assertEqual(records[0]["reward_source"], "unexecuted")

    def test_reward_boundary_reads_physical_clock_without_consuming_policy_picture(
        self,
    ):
        g = FakeGame("x")
        g.initialize({"minutes": 1})
        original = g.get_observation()
        g._browser = FakeClock(g)
        g.now = 3.4
        with patch.object(
            g, "get_observation", side_effect=AssertionError("must not reset handout")
        ):
            boundary = reward_boundary(g, original)
        self.assertEqual(boundary.frame, 68)
        self.assertAlmostEqual(boundary.elapsed_s, 3.4)
        self.assertEqual(original.frame, 4)

    def test_post_effect_frame_is_newer_than_application_picture(self):
        g = FakeGame("x")
        g.initialize({"minutes": 1})
        reply = g.handle_tool("click", {"x": 800, "y": 650})
        obs = fresh_after_effect(g, reply, 4)
        self.assertGreaterEqual(obs.frame, reply["frame"] + 4)
        self.assertEqual(g.reading["state"], "playing")

    def test_progress_is_scaled_without_changing_raw_delta(self):
        cfg = config()
        tracker = BestScoreReward(
            {"reference": 100, "floor": 0, "direction": "maximize"}
        )
        tracker.update({"metric_valid": True, "value": 0})
        pending = {
            "elapsed_s": 1.0,
            "sample_ids": [1],
            "tokens": 1,
            "inference_s": 0.0,
            "invalid": False,
            "reading_before": {"state": "playing"},
        }
        value = close_interval(
            pending,
            SimpleNamespace(elapsed_s=2.0, frame=40),
            {"metric_valid": True, "value": 0.02, "state": "playing"},
            tracker,
            cfg,
        )
        self.assertAlmostEqual(value["score_delta"], 0.0002)
        self.assertAlmostEqual(value["progress_reward"], 0.02)
        self.assertAlmostEqual(
            value["reward"], value["progress_reward"] - value["inference_cost"]
        )

    def test_no_stagnation_penalty_for_productive_repeat(self):
        cfg = config()
        tracker = BestScoreReward(
            {"reference": 100, "floor": 0, "direction": "maximize"}
        )
        tracker.update({"metric_valid": True, "value": 0})
        pending = {
            "elapsed_s": 1.0,
            "sample_ids": [1],
            "tokens": 1,
            "inference_s": 0.0,
            "invalid": False,
            "reading_before": {"state": "playing"},
            "repeat_count": 7,
            "visible_change": 0.0,
        }
        v = close_interval(
            pending,
            SimpleNamespace(elapsed_s=2.0, frame=40),
            {"metric_valid": True, "value": 1, "state": "playing"},
            tracker,
            cfg,
        )
        self.assertEqual(v["stagnation_reward"], 0)

    def test_identical_unproductive_repetition_is_explicit_reward_component(self):
        cfg = config()
        tracker = BestScoreReward(
            {"reference": 100, "floor": 0, "direction": "maximize"}
        )
        tracker.update({"metric_valid": True, "value": 0})
        pending = {
            "elapsed_s": 1.0,
            "sample_ids": [1],
            "tokens": 1,
            "inference_s": 0.0,
            "invalid": False,
            "reading_before": {"state": "playing"},
            "repeat_count": 7,
            "visible_change": 0.0,
        }
        v = close_interval(
            pending,
            SimpleNamespace(elapsed_s=2.0, frame=40),
            {"metric_valid": True, "value": 0, "state": "playing"},
            tracker,
            cfg,
        )
        self.assertEqual(v["stagnation_reward"], -0.00005)

    def test_public_feedback_has_no_privileged_reader_or_teacher_coordinates(self):
        obs = SimpleNamespace(
            info={"width": 1600, "height": 900, "controls": "Click PLAY."},
            last_action={"ok": True},
            program_left_s=0.0,
        )
        recent = [{"requested": {"tool": "click", "params": {"x": 50, "y": 50}}}] * 4
        value = feedback_text(obs, recent)
        self.assertIn("stagnation_review", value)
        self.assertEqual(value["consecutive_same_requests"], 4)
        self.assertFalse(
            set(value)
            & {"reading", "metric_valid", "teacher_box", "startup_reward", "score"}
        )

    def test_repeat_count_uses_parameters_and_resets_on_changed_action(self):
        a = {"requested": {"tool": "press_key", "params": {"key": "Space"}}}
        b = {"requested": {"tool": "press_key", "params": {"key": "ArrowUp"}}}
        self.assertEqual(repeated_count([a, a, a, b]), 1)
        self.assertEqual(repeated_count([a, a, a]), 3)

    def test_image_change_uses_pixels_not_jpeg_file_hash(self):
        self.assertEqual(image_change(image(), image()), 0)


if __name__ == "__main__":
    unittest.main()
