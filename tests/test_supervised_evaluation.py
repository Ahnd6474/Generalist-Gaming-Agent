import unittest

from training.tool_grpo_train import validate_evaluation


class SupervisedEvaluationTest(unittest.TestCase):
    def test_policy_reset_is_retained_without_credit_for_sft_only(self):
        row = {
            "status": "complete",
            "score": 0.8,
            "raw_best": 800,
            "delta_ppo": {"valid": False, "error": "missing or reset Maze"},
        }
        validate_evaluation(row, hybrid=True, supervised_only=True)
        self.assertEqual(row["score"], 0)
        self.assertEqual(row["raw_best"], 800)
        self.assertEqual(row["evaluation_integrity_failure"], row["delta_ppo"])
        with self.assertRaises(ValueError):
            validate_evaluation(row, hybrid=True)

    def test_driver_failure_still_fails_and_valid_score_is_unchanged(self):
        with self.assertRaises(ValueError):
            validate_evaluation({"status": "failed"}, hybrid=True, supervised_only=True)
        row = {"status": "complete", "score": 0.3, "delta_ppo": {"valid": True}}
        validate_evaluation(row, hybrid=True, supervised_only=True)
        self.assertEqual(row["score"], 0.3)
