import copy
import tempfile
import unittest
from pathlib import Path

from training import ROOT
from training.success_dataset import native_success, verify_row
from training.success_demonstrations import Planner, slide


class SuccessSFTTests(unittest.TestCase):
    def test_startup_priority_rotates_over_all_games(self):
        import collections
        import random

        from training.success_sft_train import main_action_batch

        games = [str(i) for i in range(12)]
        groups = {}
        for game in games:
            groups[("act", game)] = [
                {"game": game, "source": {"decision": 0}},
                {"game": game, "source": {"decision": 50}},
            ]
        first = [
            r
            for step in range(3)
            for r in main_action_batch(groups, games, step, random.Random(step))
        ]
        self.assertEqual({r["game"] for r in first}, set(games))
        self.assertTrue(all(r["source"]["decision"] == 0 for r in first))
        counts = collections.Counter(
            r["game"]
            for step in range(120)
            for r in main_action_batch(groups, games, step, random.Random(step))
        )
        self.assertEqual(set(counts.values()), {40})

    def test_replay_covers_native_groups_beyond_synthetic_prefix(self):
        import random

        from training.success_sft_train import replay_example

        rows = [{"game": "synthetic_ui", "kind": "button", "id": i} for i in range(400)]
        rows += [
            {"game": "asteroid_capitalist", "kind": "native_start", "id": 401},
            {"game": "asteroid_capitalist", "kind": "native_fire", "id": 402},
            {"game": "off_line", "kind": "native_start", "id": 403},
        ]
        values = [replay_example(rows, step, random.Random(step)) for step in range(4)]
        self.assertEqual(
            {(r["game"], r["kind"]) for r in values},
            {
                ("synthetic_ui", "button"),
                ("asteroid_capitalist", "native_start"),
                ("asteroid_capitalist", "native_fire"),
                ("off_line", "native_start"),
            },
        )

    def test_native_progress_is_not_necessarily_success(self):
        self.assertFalse(
            native_success(
                "general_gravity_v1", {"value": 66, "state": "terminal", "details": {}}
            )
        )
        self.assertTrue(
            native_success(
                "general_gravity_v1", {"value": 120, "state": "playing", "details": {}}
            )
        )
        self.assertFalse(
            native_success("general_pong_v1", {"value": 2, "details": {"opponent": 3}})
        )
        self.assertFalse(
            native_success("general_target_v1", {"value": 600, "details": {"hits": 3}})
        )

    def test_breakout_goal_requires_six_bricks_in_teacher(self):
        planner = object.__new__(Planner)
        planner.game = "general_breakout_v1"
        self.assertFalse(planner.success({"bricks": 45, "score": 150}))
        self.assertTrue(planner.success({"bricks": 44, "score": 152}))

    def test_unverified_calls_wrong_roles_and_escaped_images_rejected(self):
        with tempfile.TemporaryDirectory(dir=ROOT / ".tools") as d:
            folder = Path(d)
            (folder / "images").mkdir()
            (folder / "images/ok.jpg").write_bytes(b"public")
            row = {
                "game": "external_2048_v2",
                "split": "train",
                "role": "main",
                "target": {"op": "act"},
                "images": ["images/ok.jpg"],
                "verification": {"native_event_verified": True},
            }
            verify_row(row, row["game"], row["split"], folder)
            changes = [
                {"verification": {"native_event_verified": False}},
                {"role": "coach"},
                {"images": ["../private.jpg"]},
                {"split": "validation"},
            ]
            for change in changes:
                bad = copy.deepcopy(row)
                bad.update(change)
                with self.assertRaises(ValueError):
                    verify_row(bad, row["game"], row["split"], folder)

    def test_2048_merges_once_and_does_not_mutate_visible_board(self):
        board = [[2, 0, 0, 0], [2, 0, 0, 0], [4, 0, 0, 0], [0, 0, 0, 0]]
        original = copy.deepcopy(board)
        result, gain = slide(board, 3)
        self.assertEqual([result[x][0] for x in range(4)], [4, 4, 0, 0])
        self.assertEqual(gain, 4)
        self.assertEqual(board, original)


if __name__ == "__main__":
    unittest.main()
