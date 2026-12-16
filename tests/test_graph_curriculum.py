import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from submission.call_graph import FEATURE_DIM, AdaptiveRouter, GraphConfig
from submission.json_boundary import complete_json_object
from training.graph_learning import episode_update
from training.graph_nodes import forbidden, observable_review
from training.graph_teacher import move, propose, verified_spawn


class BoardTests(unittest.TestCase):
    def test_merge_once_and_direction(self):
        b = [[2, 2, 2, 2], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]
        after, gain, moved = move(b, "ArrowLeft")
        self.assertEqual(after[0], [4, 4, 0, 0])
        self.assertEqual(gain, 8)
        self.assertTrue(moved)
        self.assertEqual(b[0], [2, 2, 2, 2])
        self.assertEqual(move(b, "ArrowRight")[0][0], [0, 0, 4, 4])
        self.assertFalse(move(after, "ArrowUp")[2])

    def test_spawn_is_exactly_one_new_tile(self):
        a = [[4, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]
        b = [r[:] for r in a]
        b[2][1] = 2
        self.assertTrue(verified_spawn(a, b))
        b[3][1] = 2
        self.assertFalse(verified_spawn(a, b))
        self.assertFalse(verified_spawn(a, b[:2]))

    def test_teacher_never_selects_noop(self):
        b = [[2, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]
        action, _, _ = propose(b)
        self.assertTrue(move(b, action["params"]["key"])[2])

    def test_review_does_not_assert_unobserved_previous_failure(self):
        value = {
            "summary": "Previous observation/action issue: invalid_model_output. The proposed key is legal on the current visible board. Longer-term optimality is unverified.",
            "uncertainty": 0.5,
        }
        self.assertNotIn("invalid_model_output", observable_review(value)["summary"])
        self.assertIn("invalid_model_output", value["summary"])

    def test_privileged_keys_nested(self):
        self.assertTrue(forbidden({"a": [{"reward": 1}]}))
        self.assertFalse(forbidden({"game": {"description": "maximize visible score"}}))


class EpisodeRouterTests(unittest.TestCase):
    def setUp(self):
        self.router = AdaptiveRouter(GraphConfig(explore=True))
        self.x = (1.0,) + (0.0,) * (FEATURE_DIM - 1)

    def choices(self, n):
        return [self.router.select(self.x) for _ in range(n)]

    def test_future_reward_reaches_earlier_choice(self):
        before = [r[:] for r in self.router.weights]
        result = episode_update(
            self.router,
            self.choices(2),
            [0, 1],
            [0.1, 0],
            [1, 1],
            split="train",
            gamma_per_second=1,
        )
        self.assertEqual(result["returns"], [0.9, 1.0])
        self.assertEqual(self.router.updates, 1)
        self.assertNotEqual(before, self.router.weights)

    def test_missing_breaks_return_and_is_not_zero(self):
        result = episode_update(
            self.router,
            self.choices(3),
            [0, None, 1],
            [0, 0, 0],
            [1, 1, 1],
            split="train",
        )
        self.assertEqual(result["returns"], [0, None, 1])
        self.assertEqual(result["missing"], 1)

    def test_reject_eval_and_stale_and_resume(self):
        choices = self.choices(1)
        with self.assertRaises(ValueError):
            episode_update(self.router, choices, [1], [0], [1], split="sample")
        episode_update(self.router, choices, [1], [0], [1], split="train")
        with self.assertRaises(ValueError):
            episode_update(self.router, choices, [1], [0], [1], split="train")
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "router.json"
            self.router.save(p)
            eval_router = AdaptiveRouter(replace(self.router.config, explore=False))
            eval_router.load(p)
            self.assertEqual(eval_router.weights, self.router.weights)

    def test_no_valid_rewards_does_not_update(self):
        result = episode_update(
            self.router, self.choices(2), [None, None], [0, 0], [1, 1], split="train"
        )
        self.assertEqual(result["used"], 0)
        self.assertEqual(self.router.updates, 0)


class JsonBoundaryTests(unittest.TestCase):
    def test_stops_only_at_complete_object(self):
        self.assertTrue(complete_json_object('{"tool":"wait","params":{}}'))
        self.assertFalse(complete_json_object('{"tool":"wait","params":{'))
        self.assertFalse(complete_json_object('{"x":1} user'))
        self.assertFalse(complete_json_object("[1,2]"))

    def test_quotes_thinking_and_fences(self):
        self.assertTrue(complete_json_object('{"x":"a } brace"}'))
        self.assertFalse(complete_json_object('<think>{"x":1}'))
        self.assertTrue(complete_json_object('<think>done</think>{"x":1}'))
        fence = chr(96) * 3
        self.assertFalse(complete_json_object(fence + 'json\n{"x":1}'))
        self.assertTrue(complete_json_object(fence + 'json\n{"x":1}\n' + fence))


class CriticAugmentationTests(unittest.TestCase):
    def test_synthetic_bad_plan_keeps_executed_actor_target(self):
        import json

        from training.graph_node_augment import negative_plans

        board = [[2, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]
        meta = {
            "episode": "test",
            "step": 1,
            "observation_sha256": "fixture",
            "route": "reviewed",
        }

        def row(target, upstream):
            return {
                "messages": [
                    {"role": "system", "content": "test"},
                    {"role": "user", "content": json.dumps({"upstream": upstream})},
                    {"role": "assistant", "content": json.dumps(target)},
                ],
                "images": [],
            }

        caption = {
            "summary": f"Visible 4x4 board rows: {board}. Legal slide keys: ['ArrowRight','ArrowDown'].",
            "uncertainty": 0.5,
        }
        target = {"tool": "press_key", "params": {"key": "ArrowRight"}}
        critic = row(
            {"summary": "legal", "uncertainty": 0.5},
            {"plan": {"summary": "Press ArrowRight"}},
        )
        actor = row(
            target,
            {"plan": {"summary": "Press ArrowRight"}, "review": {"summary": "legal"}},
        )
        extra = negative_plans(
            [
                ("perceive", row(caption, {}), meta),
                ("review", critic, meta),
                ("action", actor, meta),
            ]
        )
        self.assertEqual(len(extra), 2)
        self.assertIn(
            "Reject the proposed ArrowUp", extra[0][1]["messages"][-1]["content"]
        )
        self.assertEqual(json.loads(extra[1][1]["messages"][-1]["content"]), target)
        self.assertFalse(extra[0][2]["invalid_plan_executed"])
        self.assertNotIn("ArrowUp", critic["messages"][-1]["content"])


if __name__ == "__main__":
    unittest.main()
