import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from tests.test_action_delta import call_ledger, reading, row
from training import ROOT, local_delta
from training.action_delta import RewardIntegrityError
from training.ppo_continuation import baseline, validate_optimizer


class MemoryPPOTests(unittest.TestCase):
    def test_pair_gain_trains_executing_call_not_other_future_queries(self):
        a, b = reading(0, pairs=0), reading(1, pairs=1)
        rows = [row(0, a, b, [10], tool="click"), row(1, b, b, [20], tool="skip")]
        events = local_delta.events(
            "general_memory_v1", rows, {"reference": 8, "floor": 0}, {}
        )
        ledger = local_delta.credit(rows, events, call_ledger([10, 20]), {})
        targets = local_delta.targets(ledger, [0.125] * 4, 0, {})
        self.assertAlmostEqual(events[0]["local_units"], 2.5)
        self.assertGreater(targets["10"], 0)
        self.assertLess(targets["20"], 0)

    def test_no_pair_gain_no_local_reward_and_pair_reset_rejected(self):
        a = reading(2, pairs=2)
        events = local_delta.events(
            "general_memory_v1", [row(0, a, a)], {"reference": 8}, {}
        )
        self.assertEqual(events[0]["local_units"], 0)
        with self.assertRaises(RewardIntegrityError):
            local_delta.events(
                "general_memory_v1",
                [row(0, a, reading(1, pairs=1))],
                {"reference": 8},
                {},
            )

    def test_optimizer_continues_only_identical_reward_units(self):
        with tempfile.TemporaryDirectory(dir=ROOT / ".tools") as folder:
            run = Path(folder)
            cfg = {
                "reset_optimizer": False,
                "delta_ppo": {},
                "local_delta": {},
                "kl": {"beta": 0.02},
                "lr": 5e-7,
                "gamma_per_second": 1,
            }
            (run / "config.json").write_text(json.dumps(cfg))
            metadata = {"extra": {"delta_ppo": True}}
            validate_optimizer(cfg, metadata, run / "final")
            bad = {**cfg, "local_delta": {"local_weight": 1}}
            with self.assertRaisesRegex(ValueError, "units/config changed"):
                validate_optimizer(bad, metadata, run / "final")
            with self.assertRaisesRegex(ValueError, "CE warmup"):
                validate_optimizer(
                    {**cfg, "success_warmup": {"epochs": 1}}, metadata, run / "final"
                )

    def test_baseline_reuse_rejects_changed_weights_runtime_or_actor(self):
        with tempfile.TemporaryDirectory(dir=ROOT / ".tools") as folder:
            root = Path(folder)
            old = root / "runs/old"
            old.mkdir(parents=True)
            actor = root / "submission/actor.py"
            actor.parent.mkdir(parents=True)
            actor.write_text("old_actor = True\n")
            cfg = {
                "runtime": {"max_calls": 4},
                "eval_seconds": {"memory": 60},
                "eval_games": ["memory"],
                "eval_seeds": [7, 8],
                "heldout_games": ["memory"],
                "grounding": "fixed",
                "delta_ppo": {},
                "local_delta": {},
                "max_decisions": 512,
                "sampling_seed": 123,
            }
            (old / "config.json").write_text(json.dumps(cfg))
            pins = {
                "submission/actor.py": hashlib.sha256(actor.read_bytes()).hexdigest()
            }
            (old / "protocol.json").write_text(
                json.dumps(
                    {
                        "config_sha256": hashlib.sha256(
                            (old / "config.json").read_bytes()
                        ).hexdigest(),
                        "source_sha256": pins,
                    }
                )
            )
            (old / "owner-state.json").write_text(json.dumps({"status": "complete"}))
            data = {
                "status": "complete",
                "weights_unchanged": True,
                "language_sha256": "weights",
                "source_sha256": pins,
                "episodes": [
                    {
                        "game": "memory",
                        "seed": seed,
                        "status": "complete",
                        "delta_ppo": {"valid": True},
                    }
                    for seed in [7, 8]
                ],
            }
            path = old / "after.json"
            path.write_text(json.dumps(data))
            cfg["baseline_reuse"] = {
                "path": "runs/old/after.json",
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
            value = baseline(cfg, "weights", root=root)
            self.assertEqual(value["episodes"], data["episodes"])
            with self.assertRaisesRegex(ValueError, "different policy"):
                baseline(cfg, "other-weights", root=root)
            bad = copy.deepcopy(cfg)
            bad["runtime"]["max_calls"] = 2
            with self.assertRaisesRegex(ValueError, "runtime option"):
                baseline(bad, "weights", root=root)
            actor.write_text("changed_actor = True\n")
            with self.assertRaisesRegex(ValueError, "inference source differs"):
                baseline(cfg, "weights", root=root)


if __name__ == "__main__":
    unittest.main()
