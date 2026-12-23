import copy
import unittest

from tests.test_action_delta import call_ledger, maze, reading, row
from training import local_delta
from training.action_delta import RewardIntegrityError


def counter(value, count=0):
    value = copy.deepcopy(value)
    value["details"]["private_delta"]["wall_collisions"] = count
    return value


class OwnedDeltaTests(unittest.TestCase):
    def test_invalid_query_cannot_claim_later_action_or_winning_global_reward(self):
        calls = call_ledger([1, 2])
        calls["calls"][0]["invalid_decision"] = True
        ledger = local_delta.credit(
            [row(0, {}, {}, [1, 2])],
            [{"valid": True, "reward": 1, "local_units": 2}],
            calls,
            {},
        )
        targets = local_delta.targets(ledger, [1, 0, 0, 0], 0, {})
        self.assertLess(targets["1"], 0)
        self.assertGreater(targets["2"], 0)
        self.assertEqual(ledger["samples"]["2"]["partial_return"], 2)

    def test_fallback_control_does_not_claim_old_sample_local_reward(self):
        rows = [row(0, {}, {}, [1]), row(1, {}, {}, [], source="delegating_fallback")]
        events = [{"valid": True, "reward": v, "local_units": v} for v in [1, -20]]
        ledger = local_delta.credit(rows, events, call_ledger([1]), {})
        self.assertEqual(ledger["samples"]["1"]["partial_return"], 1)

    def test_foreign_future_does_not_reverse_correct_action(self):
        rows = [row(0, {}, {}, [10]), row(1, {}, {}, [20])]
        rewards = [
            {"valid": True, "reward": 0.1, "local_units": 1},
            {"valid": True, "reward": -10, "local_units": -10},
        ]
        ledger = local_delta.credit(rows, rewards, call_ledger([10, 20]), {})
        target = local_delta.targets(ledger, [0, 0, 0, 0], 0, {})
        self.assertGreater(target["10"], 0)
        self.assertLess(target["20"], 0)
        self.assertEqual(ledger["samples"]["10"]["partial_return"], 1)

    def test_shared_owner_credit_is_conserved_not_duplicated(self):
        ledger = local_delta.credit(
            [row(0, {}, {}, [1, 2])],
            [{"valid": True, "reward": 1, "local_units": 6}],
            call_ledger([1, 2]),
            {},
        )
        self.assertEqual(
            [s["partial_return"] for s in ledger["samples"].values()], [3, 3]
        )
        self.assertEqual(ledger["owned_local_total"], 6)

    def test_symmetric_trajectory_scale_preserves_loop_even_with_call_splitting(self):
        rows = [row(i, {}, {}) for i in range(3)]
        rewards = [
            {"valid": True, "reward": v, "local_units": v} for v in [100, 100, -200]
        ]
        ledger = local_delta.credit(rows, rewards, call_ledger(range(3)), {})
        self.assertAlmostEqual(
            sum(v["partial_return"] for v in ledger["samples"].values()), 0
        )
        self.assertLess(ledger["local_unit_scale"], 1)

    def test_maze_forward_positive_wall_negative_sequence_and_reset_rejected(self):
        a, b, c = (
            counter(maze([0, 0])),
            counter(maze([1, 0], moves=1)),
            counter(maze([1, 0], moves=1), 2),
        )
        rows = [row(0, a, b, tool="sequence"), row(1, b, c, tool="sequence")]
        rewards = local_delta.events(
            "general_maze_v1",
            rows,
            {"reference": 1, "floor": 0, "direction": "maximize"},
            {},
        )
        self.assertGreater(rewards[0]["local_units"], 0)
        self.assertEqual(rewards[1]["local_units"], -2)
        bad = row(0, c, b)
        with self.assertRaises(RewardIntegrityError):
            local_delta.events("general_maze_v1", [bad], {"reference": 1}, {})

    def test_every_pong_loss_is_penalized_including_last_two(self):
        values = [reading(0, opponent=i) for i in range(11)]
        rewards = local_delta.events(
            "general_pong_v1",
            [row(i, values[i], values[i + 1]) for i in range(10)],
            {"reference": 10, "floor": 0, "direction": "maximize"},
            {},
        )
        for event in rewards:
            self.assertAlmostEqual(event["local_units"], -3)

    def test_deferred_maze_tool_owns_host_sequence_not_previous_hold(self):
        rows = [
            row(0, {}, {}, [1], tool="skip", source="host_tool_maze_yield"),
            row(1, {}, {}, [], tool="sequence", source="host_tool_maze_nav"),
        ]
        rewards = [{"valid": True, "reward": v, "local_units": v} for v in [-5, 1]]
        ledger = local_delta.credit(rows, rewards, call_ledger([1]), {})
        self.assertEqual(ledger["samples"]["1"]["partial_return"], 1)
        self.assertEqual(ledger["unowned_event_count"], 1)


if __name__ == "__main__":
    unittest.main()
