"""Long-run budget, immutable checkpoints, outcome metrics and bounded restarts."""

from __future__ import annotations

import copy
import json
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from training import ROOT
from training import tool_grpo_long as life
from training import tool_grpo_long_owner as owner


class LongTests(unittest.TestCase):
    def config(self):
        return json.loads((ROOT / "config/tool_grpo_long_v1.json").read_text())

    def test_registered_configuration_and_seed_rejections(self):
        cfg = self.config()
        self.assertIs(life.validate_long(cfg), cfg)
        for change in ["target", "budget", "overlap", "normalization"]:
            c = copy.deepcopy(cfg)
            if change == "target":
                c["long_run"]["target_updates"] = 0
            if change == "budget":
                c["budget_seconds"] = 72 * 3600 + 1
            if change == "overlap":
                c["train_seeds"].append(c["long_run"]["test_seeds"][0])
            if change == "normalization":
                c["ppo"]["normalize_advantages"] = True
            with self.subTest(change=change), self.assertRaises(ValueError):
                life.validate_long(c)

    def test_budget_target_disk_and_manual_stop(self):
        cfg = self.config()
        progress = {"next_group": 0, "updates": 0}
        with tempfile.TemporaryDirectory(dir=ROOT / ".tools") as tmp:
            self.assertIsNone(
                life.stop_reason(cfg, tmp, progress, 0, now=1, free_gib=100)
            )
            self.assertEqual(
                life.stop_reason(
                    cfg,
                    tmp,
                    progress,
                    0,
                    now=cfg["budget_seconds"]
                    - cfg["long_run"]["final_reserve_seconds"],
                    free_gib=100,
                ),
                "time_budget",
            )
            self.assertEqual(
                life.stop_reason(cfg, tmp, progress, 0, now=1, free_gib=49),
                "disk_reserve",
            )
            self.assertEqual(
                life.stop_reason(
                    cfg, tmp, {**progress, "updates": 300}, 0, now=1, free_gib=100
                ),
                "target_updates",
            )
            self.assertEqual(
                life.stop_reason(
                    cfg,
                    tmp,
                    {**progress, "next_group": len(cfg["groups"])},
                    0,
                    now=1,
                    free_gib=100,
                ),
                "attempt_limit",
            )
            (Path(tmp) / "STOP").touch()
            self.assertEqual(
                life.stop_reason(cfg, tmp, progress, 0, now=1, free_gib=100),
                "stop_requested",
            )

    def test_atomic_checkpoint_pin_and_partial_failure(self):
        class Policy:
            def save(self, path, extra):
                path.mkdir()
                (path / "adapter").mkdir()
                for name in [
                    "learner.pt",
                    "policy.json",
                    "adapter/adapter_model.safetensors",
                    "frozen_grounding.json",
                ]:
                    (path / name).write_text(name)

        class Broken:
            def save(self, path, extra):
                path.mkdir()
                (path / "learner.pt").write_text("incomplete")
                raise RuntimeError("interrupted save")

        with tempfile.TemporaryDirectory(dir=ROOT / ".tools") as tmp:
            run = Path(tmp)
            progress = {"next_group": 3, "updates": 2}
            cp = run / "checkpoint"
            pins = life.atomic_save(Policy(), cp, {"progress": progress})
            life.commit_latest(run, cp, progress, pins)
            self.assertEqual(life.read_latest(run), (cp, progress))
            with self.assertRaises(RuntimeError):
                life.atomic_save(Broken(), run / "failed", {"progress": progress})
            self.assertEqual(life.read_latest(run), (cp, progress))
            self.assertFalse((run / "failed").exists())
            (cp / "learner.pt").write_text("changed")
            with self.assertRaises(ValueError):
                life.read_latest(run)

    def test_private_metric_and_floor(self):
        cfg = self.config()
        row = {"game": "general_tower_v2", "first_playing_observation_s": 1}
        with tempfile.TemporaryDirectory(dir=ROOT / ".tools") as tmp:
            folder = Path(tmp)
            (folder / "transitions.jsonl").write_text(
                json.dumps(
                    {
                        "reading_before": {
                            "metric_valid": True,
                            "details": {"kill_points": 3},
                        },
                        "reading_after": {
                            "metric_valid": True,
                            "details": {"kill_points": 12},
                        },
                    }
                )
                + "\n"
            )
            self.assertAlmostEqual(life.group_score(row, folder, cfg), 12 / 2000)
            (folder / "transitions.jsonl").write_text("{}\n")
            with self.assertRaises(ValueError):
                life.group_score(row, folder, cfg)
            self.assertEqual(
                life.group_score(
                    {"game": "general_gravity_v1", "raw_best": 66}, folder, cfg
                ),
                0,
            )

    def test_owner_resumes_at_most_twice(self):
        for critical in [False, True]:
            with (
                self.subTest(critical=critical),
                tempfile.TemporaryDirectory(dir=ROOT / ".tools") as tmp,
            ):
                run = Path(tmp)
                (run / "protocol.json").write_text(
                    json.dumps({"created_unix": time.time(), "source_sha256": {}})
                )
                (run / "latest.json").write_text("{}")
                calls = []

                def popen(command, calls=calls, run=run, critical=critical, **kw):
                    calls.append(command)
                    if len(calls) == 1:
                        (run / "run-state.json").write_text(
                            json.dumps(
                                {
                                    "error": "registered source changed"
                                    if critical
                                    else "transient browser fault"
                                }
                            )
                        )
                        return SimpleNamespace(pid=42, returncode=1, poll=lambda: 1)
                    (run / "run-state.json").write_text(
                        json.dumps(
                            {
                                "status": "complete",
                                "training_active": False,
                                "updated_groups": 1,
                                "stop_reason": "target_updates",
                            }
                        )
                    )
                    return SimpleNamespace(pid=43, returncode=0, poll=lambda: 0)

                with (
                    patch.object(owner.subprocess, "Popen", popen),
                    patch.object(owner.signal, "signal"),
                ):
                    owner.own(
                        run, {"budget_seconds": 3600, "long_run": {"max_restarts": 2}}
                    )
                state = json.loads((run / "owner-state.json").read_text())
                self.assertEqual(len(calls), 1 if critical else 2)
                self.assertEqual(state["status"], "failed" if critical else "complete")
                if not critical:
                    self.assertEqual(calls[1][-2:], ["--attempt", "1"])

    def test_owner_exhausts_two_restarts(self):
        with tempfile.TemporaryDirectory(dir=ROOT / ".tools") as tmp:
            run = Path(tmp)
            (run / "protocol.json").write_text(
                json.dumps({"created_unix": time.time(), "source_sha256": {}})
            )
            (run / "latest.json").write_text("{}")
            (run / "run-state.json").write_text(
                json.dumps({"error": "transient browser fault"})
            )
            calls = []

            def popen(command, **kw):
                calls.append(command)
                return SimpleNamespace(pid=42, returncode=1, poll=lambda: 1)

            with (
                patch.object(owner.subprocess, "Popen", popen),
                patch.object(owner.signal, "signal"),
            ):
                owner.own(
                    run, {"budget_seconds": 3600, "long_run": {"max_restarts": 2}}
                )
            self.assertEqual(len(calls), 3)
            self.assertEqual(
                json.loads((run / "owner-state.json").read_text())["status"], "failed"
            )

    def test_summary_reads_only_committed_reports(self):
        with tempfile.TemporaryDirectory(dir=ROOT / ".tools") as tmp:
            run = Path(tmp)
            report = {
                "update": {"updated": True, "optimizer_steps": 6, "reward_samples": 4},
                "candidates": [{"eligible_tokens": 10} for _ in range(4)],
            }
            file = run / "group.json"
            file.write_text(json.dumps(report))
            progress = {
                "reports": [{"path": "group.json", "sha256": life.file_sha(file)}]
            }
            result = life.write_summary(run, progress, 0, "target_updates")
            self.assertEqual(result["updated_groups"], 1)
            self.assertEqual(result["eligible_updated_output_tokens"], 40)
            file.write_text("changed")
            with self.assertRaises(ValueError):
                life.write_summary(run, progress, 0, "target_updates")


if __name__ == "__main__":
    unittest.main()
