"""Verify train-only router updates through the real trajectory collection loop."""

import json
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from gga.protocol import Observation, tools

from submission.graph_interface import GraphAgent
from submission.llm_interface import LLMConfig
from training import cli
from training.env import StepResult


class Backend:
    def __init__(self):
        self.requests = []

    def complete(self, request):
        self.requests.append(request)
        return {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "content": json.dumps(
                            {
                                "tool": "press_key",
                                "params": {"key": "Space"},
                                "uncertainty": 0.1,
                            }
                        )
                    },
                }
            ],
            "usage": {"completion_tokens": 10},
        }


def result(frame, reward=None, end=False, accepted=True):
    obs = Observation(
        image=f"jpeg-{frame}".encode(),
        elapsed_s=frame / 20,
        frame=frame,
        info={"width": 640, "height": 480, "grid_frames": 4},
        last_action={"ok": accepted},
    )
    return StepResult(
        obs,
        reward,
        False,
        end,
        {
            "reading": {"state": "playing", "value": frame, "metric_valid": True},
            "normalized_score": frame / 100,
        },
    )


class CollectionTests(unittest.TestCase):
    def run_collection(self, folder, rewards, *, learning=True, split="train"):
        args = SimpleNamespace(
            games="train",
            store=folder / "games",
            episodes=1,
            agent="graph-legacy",
            seed=0,
            output=folder / "episodes",
            seconds=5,
            step_frames=4,
            learn_graph_router=folder / "router.json" if learning else None,
            graph_reward_scale=0.1,
        )
        definition = SimpleNamespace(split=split, provenance={})
        results = [result(0)] + [
            result((i + 1) * 4, reward, i == len(rewards) - 1, accepted)
            for i, (reward, accepted) in enumerate(rewards)
        ]

        class Environment:
            def __init__(self, *_args, **_kwargs):
                self.results = iter(results)

            def __enter__(self):
                return self

            def __exit__(self, *_):
                pass

            def reset(self):
                return next(self.results)

            def step(self, _action):
                return next(self.results)

            def tools(self):
                return tools(640, 480)

        created = []
        real_agent = GraphAgent

        def make_agent(graph_config):
            graph_config = replace(graph_config, max_calls=1)
            agent = real_agent(
                backend=Backend(),
                config=LLMConfig(model="test"),
                graph_config=graph_config,
            )
            created.append(agent)
            return agent

        with (
            patch.object(
                cli, "list_games", return_value=[{"id": "tiny", "split": "train"}]
            ),
            patch.object(cli, "get_game", return_value=definition),
            patch.object(cli, "BrowserEnv", Environment),
            patch("submission.graph_interface.GraphAgent", side_effect=make_agent),
            patch.dict(
                "os.environ", {"GGA_GRAPH_CONFIG": "", "GGA_GRAPH_ROUTER_PATH": ""}
            ),
        ):
            code = cli._collect(args)
        return code, created, args

    def test_real_rewards_update_and_checkpoint_without_inventing_missing_rewards(self):
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            code, agents, args = self.run_collection(
                folder, [(None, True), (2.0, True)]
            )
            self.assertEqual(code, 0)
            self.assertEqual(
                json.loads(args.learn_graph_router.read_text())["updates"], 1
            )
            episode = next(args.output.iterdir())
            rows = [
                json.loads(s)
                for s in (episode / "transitions.jsonl").read_text().splitlines()
            ]
            self.assertIn("skipped", rows[0]["action"]["meta"]["graph_feedback"])
            self.assertAlmostEqual(
                rows[1]["action"]["meta"]["graph_feedback"]["reward"], 0.2
            )
            self.assertTrue(agents[0].graph_config.explore)
            code, _, resumed = self.run_collection(folder, [(1.0, True)])
            self.assertEqual(code, 0)
            self.assertEqual(
                json.loads(resumed.learn_graph_router.read_text())["updates"], 2
            )

    def test_rejected_action_does_not_train_router(self):
        with tempfile.TemporaryDirectory() as td:
            code, agents, args = self.run_collection(Path(td), [(5.0, False)])
            self.assertEqual(code, 0)
            self.assertFalse(args.learn_graph_router.exists())
            self.assertEqual(agents[0].router.updates, 0)

    def test_evaluation_never_learns_or_explores(self):
        with tempfile.TemporaryDirectory() as td:
            code, agents, _ = self.run_collection(
                Path(td), [(1.0, True)], learning=False, split="validation"
            )
            self.assertEqual(code, 0)
            self.assertEqual(agents[0].router.updates, 0)
            self.assertFalse(agents[0].graph_config.explore)

    def test_validation_split_rejected_before_model_or_browser(self):
        with (
            tempfile.TemporaryDirectory() as td,
            self.assertRaisesRegex(ValueError, "train games"),
        ):
            self.run_collection(Path(td), [(1.0, True)], split="validation")


if __name__ == "__main__":
    unittest.main()
