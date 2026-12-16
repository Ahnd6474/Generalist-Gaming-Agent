"""Training-only menu reward: valid failures, one-time success, fault isolation."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from tests.test_joint_rollout import Game, Policy
from training import ROOT
from training.joint_online import BestScoreReward, finalize_interval, play_episode
from training.startup_reward import StartupReward

CFG = {"wait_cost_per_second": 0.001, "success_bonus": 0.05, "failure_penalty": 0.1}
MENU = {"state": "menu", "value": 0, "metric_valid": False}
PLAY = {"state": "playing", "value": 0, "metric_valid": True}
UNKNOWN = {"state": "unavailable", "value": None, "metric_valid": False}


class StartupRewardTests(unittest.TestCase):
    def test_menu_failures_are_negative_even_when_game_metric_is_missing(self):
        p = StartupReward(CFG)
        p.initialize(MENU)
        r, events = p.transition(MENU, MENU, 2, 2)
        self.assertAlmostEqual(r, -0.002)
        self.assertIn("waiting_in_menu", events)
        r, events = p.transition(MENU, MENU, 3, 5, final=True)
        self.assertAlmostEqual(r, -0.103)
        self.assertTrue(p.summary()["failed_to_start"])

    def test_success_bonus_once_and_not_after_restart(self):
        p = StartupReward(CFG)
        p.initialize(MENU)
        reward, _ = p.transition(MENU, PLAY, 2, 2)
        self.assertAlmostEqual(reward, 0.048)
        self.assertEqual(p.summary()["start_latency_s"], 2)
        again, _ = p.transition(MENU, PLAY, 2, 4)
        self.assertIsNone(again)
        self.assertFalse(p.summary()["failed_to_start"])

    def test_auto_start_and_unknown_reader_states_do_not_invent_a_bonus(self):
        p = StartupReward(CFG)
        p.initialize(PLAY)
        self.assertIsNone(p.transition(PLAY, PLAY, 2, 2)[0])
        p = StartupReward(CFG)
        p.initialize(MENU)
        self.assertIsNone(p.transition(MENU, UNKNOWN, 2, 2, final=True)[0])
        self.assertFalse(p.started)

    def test_startup_component_is_separate_from_game_metric(self):
        tracker = BestScoreReward({"reference": 100})
        tracker.startup = StartupReward(CFG)
        tracker.startup.initialize(MENU)
        tracker.update(MENU)
        pending = {
            "elapsed_s": 0,
            "reading_before": MENU,
            "sample_ids": [1],
            "tokens": 2,
            "inference_s": 2,
            "invalid": False,
        }
        cfg = {"call_cost": 0, "token_cost": 0, "time_cost": 0, "invalid_cost": 0}
        row = finalize_interval(
            pending, SimpleNamespace(elapsed_s=2), MENU, tracker, cfg, final=True
        )
        self.assertIsNone(row["score_delta"])
        self.assertFalse(row["game_reward_valid"])
        self.assertEqual(row["reward_source"], "startup")
        self.assertAlmostEqual(row["reward"], -0.102)

    def run_episode(self, game, learn=True):
        cfg = json.loads((ROOT / "config/joint_official_smoke.json").read_text())
        cfg.update(max_decisions=3, save_rollout_tensors=False, startup_reward=CFG)
        p = Policy()
        p.torch = SimpleNamespace(
            manual_seed=lambda _: None,
            cuda=SimpleNamespace(manual_seed_all=lambda _: None),
        )
        with (
            tempfile.TemporaryDirectory(dir=ROOT / ".tools") as td,
            patch("gga.game.Game", game),
        ):
            row, samples, returns = play_episode(
                p,
                Path(td),
                cfg,
                game_id="off_line" if learn else "cavebots",
                seed=4101 if learn else cfg["eval_seeds"][0],
                label="test",
                learn=learn,
                diagnostic=False,
            )
        return row, samples, returns

    def test_real_rollout_menu_failure_produces_trainable_negative_returns(self):
        class MenuGame(Game):
            def get_score(self):
                self.best_value = None
                self.reading = dict(MENU)
                return 0

        row, samples, returns = self.run_episode(MenuGame)
        self.assertEqual(row["status"], "complete")
        self.assertTrue(row["startup"]["failed_to_start"])
        self.assertEqual(len(samples), len(returns))
        self.assertTrue(all(x is not None and x < 0 for x in returns))
        self.assertEqual(row["score"], 0)

    def test_browser_fault_quarantines_startup_rewards_too(self):
        class Fault(Game):
            fail = True

            def get_score(self):
                self.best_value = None
                self.reading = dict(MENU)
                return 0

        row, _, returns = self.run_episode(Fault)
        self.assertEqual(row["status"], "failed")
        self.assertTrue(all(x is None for x in returns))

    def test_start_success_first_call_is_now_credited(self):
        row, _, returns = self.run_episode(Game)
        self.assertTrue(row["startup"]["started"])
        self.assertIsNotNone(returns[0])
        self.assertGreater(returns[0], 0)

    def test_development_evaluation_does_not_receive_startup_shaping(self):
        row, _, returns = self.run_episode(Game, learn=False)
        self.assertNotIn("startup", row)
        self.assertIsNone(returns[0])
        self.assertEqual(row["score"], 0.3)


if __name__ == "__main__":
    unittest.main()
