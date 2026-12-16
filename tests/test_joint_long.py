"""Long-run durability, budget and seed/schedule regression tests; no GPU needed."""

import json
import tempfile
import unittest
from pathlib import Path

from scripts.run_joint_long import budget_times
from training import ROOT
from training.graph_workflow import dump
from training.long_state import CheckpointSlots, fresh_label, scheduled_lr


class FakePolicy:
    version = 71
    fail = False

    def save(self, path, extra):
        path.mkdir(parents=True, exist_ok=True)
        (path / "adapter").mkdir(exist_ok=True)
        (path / "adapter/adapter_model.safetensors").write_bytes(b"new")
        if self.fail:
            raise RuntimeError("simulated interrupted save")
        (path / "learner.pt").write_bytes(b"optimizer")
        dump(
            path / "policy.json",
            {"policy_version": self.version, "trainable_sha256": str(self.version)},
        )


class LongTests(unittest.TestCase):
    def setUp(self):
        (ROOT / ".tools").mkdir(exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=ROOT / ".tools")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_schedule_bounds_and_decay(self):
        self.assertEqual(scheduled_lr(5e-7, 1e-7, -1, 100), 5e-7)
        self.assertAlmostEqual(scheduled_lr(5e-7, 1e-7, 50, 100), 3e-7)
        self.assertEqual(scheduled_lr(5e-7, 1e-7, 200, 100), 1e-7)
        with self.assertRaises(ValueError):
            scheduled_lr(1e-7, 5e-7, 10, 100)

    def test_failed_save_preserves_published_checkpoint_and_cursor(self):
        slots, policy = CheckpointSlots(self.root), FakePolicy()
        first = slots.commit(policy, {"next_episode": 1})
        policy.version, policy.fail = 72, True
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            slots.commit(policy, {"next_episode": 2})
        restored = slots.load()
        self.assertEqual(restored["checkpoint"], first)
        self.assertEqual(restored["policy_version"], 71)
        self.assertEqual(restored["long_state"]["next_episode"], 1)
        policy.fail = False
        second = slots.commit(policy, {"next_episode": 2})
        self.assertNotEqual(first, second)
        self.assertEqual(slots.load()["policy_version"], 72)
        self.assertEqual(slots.load()["long_state"]["next_episode"], 2)

    def test_rejects_tampered_pointer_and_escape(self):
        slots = CheckpointSlots(self.root)
        slots.commit(FakePolicy(), {})
        pointer = json.loads((self.root / "latest.json").read_text())
        pointer["trainable_sha256"] = "wrong"
        dump(self.root / "latest.json", pointer)
        with self.assertRaisesRegex(ValueError, "mismatch"):
            slots.load()
        pointer["path"] = "../other"
        dump(self.root / "latest.json", pointer)
        with self.assertRaisesRegex(ValueError, "outside"):
            slots.load()

    def test_attempt_labels_preserve_original(self):
        (self.root / "episode").mkdir()
        (self.root / "episode-attempt2").mkdir()
        self.assertEqual(fresh_label(self.root, "episode"), "episode-attempt3")
        self.assertEqual(fresh_label(self.root, "new"), "new")

    def test_resume_preserves_deadline_and_rejects_expired_budget(self):
        cfg = {"budget_hours": 72}
        dump(
            self.root / "long-run.json",
            {"config": cfg, "started_unix": 100, "deadline_unix": 200},
        )
        self.assertEqual(budget_times(self.root, cfg, True, 150), (100, 200))
        with self.assertRaisesRegex(ValueError, "expired"):
            budget_times(self.root, cfg, True, 201)
        with self.assertRaises(FileExistsError):
            budget_times(self.root, cfg, False, 150)

    def test_completed_run_cannot_be_silently_restarted(self):
        dump(
            self.root / "long-run.json",
            {"config": {"budget_hours": 72}, "started_unix": 100, "deadline_unix": 200},
        )
        dump(self.root / "summary.json", {"stop_reason": "episode_cap"})
        with self.assertRaisesRegex(ValueError, "already finished"):
            budget_times(self.root, {"budget_hours": 72}, True, 150)

    def test_kl_continuation_keeps_clock_checkpoint_cursor_and_allows_only_kl_change(
        self,
    ):
        from training.long_state import continuation_info

        parent = self.root / "parent"
        cfg = {"budget_hours": 72, "train_seed_start": 8001}
        dump(
            parent / "long-run.json",
            {"config": cfg, "started_unix": 100, "deadline_unix": 200},
        )
        dump(parent / "run-state.json", {"status": "stopped", "training_active": False})
        CheckpointSlots(parent).commit(
            FakePolicy(), {"next_episode": 3, "deadline_unix": 200}
        )
        new = {**cfg, "kl": {"beta": 0.02}}
        info = continuation_info(parent, new, 150)
        self.assertEqual(info["state"]["next_episode"], 3)
        self.assertEqual(
            budget_times(self.root / "new", new, False, 150, parent), (100, 200)
        )
        self.assertEqual(
            info["checkpoint"], CheckpointSlots(parent).load()["checkpoint"]
        )
        with self.assertRaisesRegex(ValueError, "controls only"):
            continuation_info(parent, {**new, "train_seed_start": 1}, 150)
        with self.assertRaisesRegex(ValueError, "expired"):
            continuation_info(parent, new, 201)
        dump(parent / "run-state.json", {"status": "running", "training_active": True})
        with self.assertRaisesRegex(ValueError, "stopped parent"):
            continuation_info(parent, new, 150)

    def test_startup_migration_recovers_failed_checkpoint_and_preserves_kl(self):
        from training.long_state import continuation_info

        parent = self.root / "failed"
        cfg = {"budget_hours": 72, "kl": {"reference": 71, "target": 0.02}}
        dump(
            parent / "long-run.json",
            {"config": cfg, "started_unix": 100, "deadline_unix": 200},
        )
        dump(parent / "run-state.json", {"status": "failed", "training_active": False})
        CheckpointSlots(parent).commit(
            FakePolicy(), {"next_episode": 185, "deadline_unix": 200}
        )
        new = {**cfg, "startup_reward": {"success_bonus": 0.05}}
        self.assertEqual(
            continuation_info(parent, new, 150)["state"]["next_episode"], 185
        )
        with self.assertRaisesRegex(ValueError, "preserve fixed"):
            continuation_info(parent, {**new, "kl": {"target": 1}}, 150)

    def test_ppo_migration_preserves_clock_reference_penalty_and_cursor(self):
        from training.long_state import continuation_info

        parent = self.root / "PPO-parent"
        base = json.loads((ROOT / "config/joint_official_parallel_v1.json").read_text())
        new = json.loads((ROOT / "config/joint_official_ppo_v1.json").read_text())
        dump(
            parent / "long-run.json",
            {"config": base, "started_unix": 100, "deadline_unix": 200},
        )
        dump(parent / "run-state.json", {"status": "stopped", "training_active": False})
        CheckpointSlots(parent).commit(
            FakePolicy(), {"next_episode": 386, "deadline_unix": 200}
        )
        info = continuation_info(parent, new, 150)
        self.assertEqual(info["state"]["next_episode"], 386)
        self.assertEqual(
            budget_times(self.root / "PPO-new", new, False, 150, parent), (100, 200)
        )
        for key, bad in [
            ("reference_policy_version", 72),
            ("beta", 0.001),
            ("trainable_sha256", "other"),
        ]:
            tampered = {**new, "kl": {**new["kl"], key: bad}}
            with self.assertRaisesRegex(ValueError, "preserve policy71"):
                continuation_info(parent, tampered, 150)

    def test_config_seed_stream_excludes_dev_and_prior_training(self):
        cfg = json.loads((ROOT / "config/joint_official_long_v1.json").read_text())
        seeds = set(
            range(cfg["train_seed_start"], cfg["train_seed_start"] + cfg["episodes"])
        )
        self.assertFalse(seeds & set(cfg["eval_seeds"]))
        self.assertFalse(seeds & set(range(7101, 7161)))


if __name__ == "__main__":
    unittest.main()
