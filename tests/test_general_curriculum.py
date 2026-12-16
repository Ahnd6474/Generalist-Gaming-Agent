import unittest
from collections import Counter

from training.general_curriculum import GeneralReward, scheduled_game


def read(value, state="playing", won=False):
    return {
        "metric_valid": state != "menu",
        "value": value,
        "state": state,
        "details": {"won": won},
    }


class GeneralCurriculumTests(unittest.TestCase):
    def test_exact_group_balance_and_rehearsal(self):
        for block in range(4):
            counts = Counter(
                scheduled_game(i)[0] for i in range(block * 32, (block + 1) * 32)
            )
            self.assertEqual(counts["official_rehearsal"], 8)
            self.assertTrue(
                all(v == 3 for k, v in counts.items() if k != "official_rehearsal")
            )
            self.assertEqual(len(counts), 9)

    def test_schedule_has_no_hidden_evaluation_games(self):
        games = {scheduled_game(i)[1] for i in range(320)}
        self.assertEqual(len(games), 15)
        self.assertNotIn("cavebots", games)
        self.assertEqual(scheduled_game(99), scheduled_game(99))

    def test_progress_cannot_be_farmed_by_reset(self):
        r = GeneralReward(100)
        self.assertAlmostEqual(r.update(read(30))[0], 0.3)
        self.assertEqual(r.update(read(0))[0], 0)
        self.assertEqual(r.update(read(30))[0], 0)
        self.assertAlmostEqual(r.update(read(50))[0], 0.2)

    def test_menu_failure_and_tiny_once_only_start_bonus(self):
        r = GeneralReward(100)
        self.assertLess(r.update(read(0, "menu"), calls=1)[0], 0)
        self.assertAlmostEqual(r.update(read(0))[0], 0.002)
        self.assertEqual(r.update(read(0))[0], 0)
        r.update(read(0, "menu"))
        self.assertEqual(r.update(read(0))[0], 0)

    def test_missing_is_not_a_fake_zero(self):
        self.assertIsNone(
            GeneralReward(10).update({"state": "unavailable", "metric_valid": False})[0]
        )

    def test_terminal_only_once_and_win_is_not_death(self):
        r = GeneralReward(100)
        r.update(read(0))
        self.assertEqual(r.update(read(0, "terminal"))[0], -0.02)
        self.assertEqual(r.update(read(0, "terminal"))[0], 0)
        self.assertEqual(GeneralReward(100).update(read(0, "terminal", True))[0], 0)

    def test_idle_floor_and_cap(self):
        r = GeneralReward(500, floor=100)
        self.assertEqual(r.update(read(80))[0], 0)
        self.assertAlmostEqual(r.update(read(200))[0], 0.25)
        self.assertAlmostEqual(r.update(read(10000))[0], 0.75)

    def test_native_wave_bonus_is_not_a_kill_reward(self):
        r = GeneralReward(2000, metric_key="kill_points")
        value = read(50)
        value["details"]["kill_points"] = 0
        self.assertEqual(r.update(value)[0], 0)
        value = read(60)
        value["details"]["kill_points"] = 10
        self.assertAlmostEqual(r.update(value)[0], 0.005)
        self.assertIsNone(r.update(read(70))[0])

    def test_invalid_schedule_index(self):
        for i in [-1, 1.5, True]:
            with self.assertRaises(ValueError):
                scheduled_game(i)


if __name__ == "__main__":
    unittest.main()
