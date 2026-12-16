"""Exercise the actual rollout loop across menu/score boundaries and driver faults."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "generalist-gaming-agent")]
from gga.protocol import Observation

from training.joint_online import play_episode


class Tokens:
    def numel(self):
        return 1


class Policy:
    version = 0

    def __init__(self):
        self.samples = []
        self.calls = []
        self.coach_requested = False

    def complete(self, request):
        role = request["metadata"]["agent_role"]
        if role == "coach":
            value = {"op": "return", "result": {"summary": "move right"}}
        elif (
            "Protocol-conformance probe" in request["messages"][0]["content"]
            and not self.coach_requested
        ):
            value = {"op": "call", "agent": "coach", "task": "Give advice"}
            self.coach_requested = True
        else:
            value = {"op": "act", "tool": "press_key", "params": {"key": "ArrowRight"}}
        sid = len(self.samples) + 1
        response = {
            "_sample_id": sid,
            "choices": [
                {"message": {"content": json.dumps(value)}, "finish_reason": "stop"}
            ],
            "usage": {"completion_tokens": 1},
        }
        self.samples.append(
            SimpleNamespace(id=sid, version=0, role=role, tokens=Tokens())
        )
        self.calls.append(
            {
                "sample_id": sid,
                "role": role,
                "request": request,
                "response": response,
                "latency_s": 0.01,
            }
        )
        return response


class Game:
    fail = False

    def __init__(self, _):
        self.i = 0
        self.driver_error = None
        self.render_stats = {}
        self.best_value = 0
        self.reading = {}

    def initialize(self, _):
        pass

    def tools(self):
        from gga.protocol import tools

        return tools(640, 480)

    def get_observation(self):
        return Observation(
            image=b"jpeg",
            elapsed_s=self.i + 1,
            frame=(self.i + 1) * 20,
            info={"width": 640, "height": 480, "controls": "Arrows", "remaining_s": 30},
            last_action={} if not self.i else {"ok": True},
        )

    def is_terminal(self):
        return self.i >= 3

    def get_score(self):
        value = [0, 0, 20, 30][min(3, self.i)]
        self.best_value = value
        self.reading = {
            "state": "menu" if not self.i else "playing",
            "value": value,
            "metric_valid": bool(self.i),
        }
        return value / 100

    def handle_tool(self, tool, params):
        self.i += 1
        return {"ok": True}

    def stop(self):
        if self.fail:
            self.driver_error = "controlled-browser-fault"


class RolloutTests(unittest.TestCase):
    def run_episode(self, folder):
        cfg = json.loads((ROOT / "config/joint_official_smoke.json").read_text())
        cfg.update(max_decisions=3, save_rollout_tensors=False)
        p = Policy()
        with patch("gga.game.Game", Game):
            row, samples, returns = play_episode(
                p,
                folder,
                cfg,
                game_id="off_line",
                seed=4101,
                label="test",
                learn=True,
                diagnostic=True,
            )
        return row, samples, returns

    def test_first_unmeasured_interval_excluded_but_later_subagent_gets_game_return(
        self,
    ):
        with tempfile.TemporaryDirectory() as td:
            row, samples, returns = self.run_episode(Path(td))
        self.assertEqual(row["status"], "complete")
        self.assertEqual(samples[0].role, "main")
        self.assertIsNone(returns[0])
        coach = [ret for s, ret in zip(samples, returns) if s.role == "coach"]
        self.assertEqual(len(coach), 1)
        self.assertGreater(coach[0], 0)
        self.assertEqual(len({s.id for s in samples}), len(returns))

    def test_driver_failure_quarantines_all_sampled_calls(self):
        with tempfile.TemporaryDirectory() as td, patch.object(Game, "fail", True):
            row, samples, returns = self.run_episode(Path(td))
        self.assertEqual(row["status"], "failed")
        self.assertTrue(samples)
        self.assertTrue(all(r is None for r in returns))


if __name__ == "__main__":
    unittest.main()
