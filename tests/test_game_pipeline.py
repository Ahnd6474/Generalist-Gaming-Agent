import copy
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "kaggle"))
import offline_dependencies
import pipeline_common as common
import pipeline_policy
from game_pipeline import collection_plan, distributed_lifecycle, evaluation_plan


class PipelineTest(unittest.TestCase):
    def test_evaluation_only_subset_preserves_original_rng_assignment_and_needs_checkpoint(self):
        cfg = self.cfg()
        full = evaluation_plan(cfg)
        cfg.update(training_stage="evaluate", warmup_epochs=0,
                   evaluation_subset=["general_mines_v1", "general_pong_v1", "general_tower_v2"])
        with self.assertRaisesRegex(FileNotFoundError,"checkpoint"):
            common.check_config(cfg)
        cfg.update(initialization="checkpoint",initial_checkpoint="/input/verified-policy258")
        common.check_config(cfg)
        self.assertEqual(evaluation_plan(cfg),[r for r in full if r[0] in cfg["evaluation_subset"]])
        self.assertEqual(len(evaluation_plan(cfg)),6)
        cfg["evaluation_subset"]=["invented_game"]
        with self.assertRaisesRegex(ValueError,"subset"):
            common.check_config(cfg)

    def test_initialization_failure_destroys_owned_distributed_group(self):
        @distributed_lifecycle
        def fail():
            raise ValueError("model initialization failed")

        with (
            patch("torch.distributed.is_initialized", side_effect=[False, True]),
            patch("torch.distributed.destroy_process_group") as destroy,
            self.assertRaisesRegex(ValueError, "initialization failed"),
        ):
            fail()
        destroy.assert_called_once_with()

    def test_distributed_cleanup_preserves_a_preexisting_group(self):
        @distributed_lifecycle
        def fail():
            raise ValueError("foreign group")

        with (
            patch("torch.distributed.is_initialized", return_value=True),
            patch("torch.distributed.destroy_process_group") as destroy,
            self.assertRaisesRegex(ValueError, "foreign group"),
        ):
            fail()
        destroy.assert_not_called()

    def test_already_closed_distributed_group_is_not_destroyed_twice(self):
        @distributed_lifecycle
        def finished():
            return "complete"

        with (
            patch("torch.distributed.is_initialized", side_effect=[False, False]),
            patch("torch.distributed.destroy_process_group") as destroy,
        ):
            self.assertEqual(finished(), "complete")
        destroy.assert_not_called()

    def test_direct_wheel_verifies_file_and_installs_only_that_local_file(self):
        root = self.folder()
        wheel = root / "bitsandbytes-test.whl"
        wheel.write_bytes(b"pinned test wheel")
        spec = {
            "filename": wheel.name,
            "size": wheel.stat().st_size,
            "sha256": hashlib.sha256(wheel.read_bytes()).hexdigest(),
        }
        command = offline_dependencies.pinned_wheel_command(wheel, spec)
        self.assertEqual(command[:4], [sys.executable, "-m", "pip", "install"])
        self.assertIn("--no-index", command)
        self.assertIn("--no-deps", command)
        self.assertEqual(command[-1], str(wheel.resolve()))
        wheel.write_bytes(b"changed test body")
        with self.assertRaisesRegex(ValueError, "SHA256"):
            offline_dependencies.pinned_wheel_command(wheel, spec)

    def test_direct_wheel_skip_when_already_installed_does_not_invoke_pip(self):
        with (
            patch.object(offline_dependencies.meta, "version", return_value="0.51.0"),
            patch.object(offline_dependencies.subprocess, "run") as run,
        ):
            self.assertFalse(
                offline_dependencies.install_bitsandbytes_from_input(
                    self.folder(), {"version": "0.51.0"}
                )
            )
        run.assert_not_called()

    def test_direct_wheel_missing_input_stops_before_install(self):
        with (
            patch.object(
                offline_dependencies.meta,
                "version",
                side_effect=offline_dependencies.meta.PackageNotFoundError,
            ),
            patch.object(offline_dependencies.subprocess, "run") as run,
            self.assertRaisesRegex(FileNotFoundError, "Upload and attach"),
        ):
            offline_dependencies.install_bitsandbytes_from_input(
                self.folder(), {"version": "0.51.0", "filename": "missing.whl"}
            )
        run.assert_not_called()

    def test_dependency_inventory_reports_all_missing_packages(self):
        def version(name):
            if name in {"bitsandbytes", "playwright"}:
                raise offline_dependencies.meta.PackageNotFoundError(name)
            return "1.0"

        with patch.object(offline_dependencies.meta, "version", side_effect=version):
            versions, missing = offline_dependencies.inventory(
                {
                    "bitsandbytes": "bitsandbytes==0.49.2",
                    "playwright": "playwright==1.65.3",
                }
            )
        self.assertEqual(missing, ["bitsandbytes", "playwright"])
        self.assertEqual(versions["torch"], "1.0")

    def test_missing_package_install_uses_current_python_only_local_wheels_and_constraints(
        self,
    ):
        specs = {"bitsandbytes": "bitsandbytes==0.49.2"}
        command = offline_dependencies.install_command(
            specs,
            ["bitsandbytes"],
            ["/kaggle/input/wheels"],
            "/tmp/keep.txt",
            "/kernel/python",
        )
        self.assertEqual(command[:4], ["/kernel/python", "-m", "pip", "install"])
        self.assertIn("--no-index", command)
        self.assertIn("--only-binary=:all:", command)
        self.assertEqual(command[command.index("--constraint") + 1], "/tmp/keep.txt")
        self.assertEqual(command[-1], "bitsandbytes==0.49.2")
        with self.assertRaises(FileNotFoundError):
            offline_dependencies.install_command(
                specs, ["bitsandbytes"], [], "/tmp/keep.txt"
            )
        with self.assertRaises(RuntimeError):
            offline_dependencies.install_command(
                specs, ["torch"], ["/wheels"], "/tmp/keep.txt"
            )

    def cfg(self):
        return json.loads((ROOT / "config/game_pipeline.json").read_text())

    def folder(self):
        value = tempfile.TemporaryDirectory(dir=ROOT / ".tools")
        self.addCleanup(value.cleanup)
        return Path(value.name)

    def test_every_cycle_covers_every_game_before_update_and_no_duplicate_candidates(
        self,
    ):
        cfg = self.cfg()
        for world in [1, 2]:
            plans = [collection_plan(cfg, 0, rank, world) for rank in range(world)]
            combined = [case for p in plans for case in p]
            self.assertEqual(len(combined), 60)
            self.assertEqual(len(set(combined)), 60)
            for game in cfg["train_games"]:
                self.assertEqual(
                    {c for g, _, c in combined if g == game}, set(range(4))
                )
            self.assertEqual({g for g, _, _ in plans[0][:15]}, set(cfg["train_games"]))

    def test_all_game_requirement_seed_split_and_cross_game_groups(self):
        cfg = self.cfg()
        common.check_config(cfg)
        cfg["train_games"].pop()
        with self.assertRaises(ValueError):
            common.check_config(cfg)
        cfg = self.cfg()
        cfg["eval_seeds"] = [cfg["train_seed"]]
        with self.assertRaises(ValueError):
            common.check_config(cfg)
        rows = [
            {
                "game": "pong",
                "seed": 1,
                "candidate": c,
                "valid": True,
                "initial_fingerprint": "a",
            }
            for c in range(4)
        ]
        self.assertEqual(common.check_group(rows, "pong", 1), (True, None))
        rows[-1]["initial_fingerprint"] = "b"
        self.assertFalse(common.check_group(rows, "pong", 1)[0])
        rows[-1]["game"] = "tower"
        with self.assertRaises(ValueError):
            common.check_group(rows, "pong", 1)

    def test_runtime_integrity_and_missing_games_fail_before_model_loading(self):
        root = self.folder()
        (root / "asset").write_bytes(b"native-game")
        cfg = self.cfg()
        cert = {
            "schema": "gga-game-runtime-v1",
            "available_games": list(cfg["eval_games"]),
            "files_sha256": {"asset": common.sha(root / "asset")},
        }
        common.dump(root / "runtime-manifest.json", cert)
        self.assertEqual(common.preflight(root, cfg)["status"], "passed")
        cert["available_games"].pop()
        common.dump(root / "runtime-manifest.json", cert)
        with self.assertRaises(FileNotFoundError):
            common.preflight(root, cfg)

    def test_analysis_requires_matched_cases_and_marks_invalid_rewards(self):
        root = self.folder()
        a = {
            "game": "tower",
            "seed": 1,
            "status": "complete",
            "raw_score": 0,
            "normalized_score": 0,
            "started": True,
            "last_details": {"kill_points": 0},
            "repeated_steps": 4,
            "reward_valid": True,
            "folder": str(root),
        }
        b = {
            **a,
            "raw_score": 150,
            "normalized_score": 0.075,
            "last_details": {"kill_points": 150},
            "repeated_steps": 1,
        }
        result = common.write_analysis(root, [a], [b])
        self.assertEqual(result[0]["normalized_delta"], 0.075)
        self.assertTrue((root / "analysis.html").exists())
        b["reward_valid"] = False
        self.assertIsNone(common.compare([a], [b])[0]["normalized_delta"])
        b["seed"] = 2
        with self.assertRaises(ValueError):
            common.compare([a], [b])

    def test_response_subsampling_retains_roles_and_corrects_inclusion_weights(self):
        samples = [
            SimpleNamespace(id=i, role="main" if i < 20 else "coach") for i in range(22)
        ]
        eligible = set(range(21))
        selected = common.select_experience(samples, eligible, 5, 7)
        self.assertEqual(len(selected), 5)
        self.assertEqual({s.role for s, _ in selected}, {"main", "coach"})
        self.assertEqual(len({s.id for s, _ in selected}), 5)
        self.assertTrue(all(s.id in eligible for s, _ in selected))
        self.assertEqual(sum(w for _, w in selected), len(eligible))
        self.assertEqual(
            [(s.id, w) for s, w in selected],
            [(s.id, w) for s, w in common.select_experience(samples, eligible, 5, 7)],
        )
        self.assertEqual(
            len(common.select_experience(samples, eligible, 30, 7)), len(eligible)
        )
        with self.assertRaises(ValueError):
            common.select_experience(samples, eligible, 1, 7)

    def toy(self):
        import torch

        import training
        from training.joint_kl import KLStats
        from training.joint_policy import Sample

        class Context:
            rank, world_size = 0, 1

            def gather(self, value):
                return [value]

            def same(self, name, value):
                return value

            def stage(self, name, fn):
                return fn(), None

            def gradients(self, params):
                pass

            def broadcast_gradients(self, params):
                pass

            def kl_stats(self, stats):
                n = sum(stats.counts.values())
                mean = sum(stats.sums.values()) / n if n else 0
                return {"mean": mean, "max_role_mean": mean, "max_rank_role_mean": mean}

        class View:
            def __init__(self, p):
                self.p = p
                self.snapshot()

            def snapshot(self):
                self.values = copy.deepcopy(self.p.model.state_dict())

            def distribution(self, sample, training=False):
                return (
                    torch.nn.functional.linear(
                        sample.inputs["x"], self.values["weight"]
                    )
                    .log_softmax(-1)
                    .detach()
                )

            def verify(self):
                return {"frozen": True}

            def activate_default(self):
                self.p.model.eval()

        class Policy:
            def __init__(self):
                self.model = torch.nn.Linear(2, 3, bias=False, dtype=torch.float64)
                self.torch, self.version, self.baselines = torch, 0, {}
                self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=0.01)
                self.reference = View(self)
                self.anchor = View(self)

            def log_distribution(self, sample, training=True):
                return self.model(sample.inputs["x"]).log_softmax(-1)

        torch.manual_seed(2)
        p = Policy()
        records = []
        for i, game in enumerate(["tower", "pong", "memory", "pong"]):
            x = torch.tensor([[1.0, 0.5]], dtype=torch.float64)
            token = torch.tensor([i % 3])
            old = (
                p.log_distribution(SimpleNamespace(inputs={"x": x}))
                .detach()
                .gather(-1, token[:, None])
                .squeeze(-1)
            )
            records.append(
                {
                    "sample": Sample(i, 0, "main", {"x": x}, token, old),
                    "weight": 0.25,
                    "advantage": 1.0,
                    "game": game,
                }
            )
        cfg = {
            "sampling_seed": 1,
            "minibatch_calls_per_rank": 2,
            "ppo_epochs": 2,
            "clip_ratio": 0.2,
            "kl_beta": 0.02,
            "target_kl": 10.0,
            "learning_rate": 0.01,
        }
        _ = training, KLStats
        return p, Context(), records, cfg

    def test_real_optimizer_mixed_ppo_update_and_frozen_reference(self):
        import torch

        p, ctx, records, cfg = self.toy()
        reference = copy.deepcopy(p.reference.values)
        report = pipeline_policy.stream_update(p, ctx, records, cfg)
        self.assertTrue(report["updated"])
        self.assertEqual(report["games"], ["memory", "pong", "tower"])
        self.assertEqual(report["optimizer_steps"], 4)
        self.assertEqual(p.version, 1)
        for key in reference:
            torch.testing.assert_close(
                reference[key], p.reference.values[key], rtol=0, atol=0
            )

    def test_sft_is_temperature_one_ce_without_old_reference_or_kl_stop(self):
        import torch

        p, ctx, records, cfg = self.toy()
        cfg.update(minibatch_calls_per_rank=4, kl_beta=1e6, target_kl=1e-12)
        for record in records:
            record["sample"].old_logps = None
        expected = sum(
            -p.model(r["sample"].inputs["x"])
            .log_softmax(-1)
            .gather(-1, r["sample"].tokens[:, None])
            .sum()
            .item()
            / len(records)
            for r in records
        )
        p.temperature = 0.3
        p.log_distribution = lambda s, training=True: (
            p.model(s.inputs["x"]) / p.temperature
        ).log_softmax(-1)
        weights = copy.deepcopy(p.model.state_dict())
        with (
            patch.object(
                p.anchor,
                "snapshot",
                side_effect=AssertionError("old-policy snapshot during CE"),
            ),
            patch.object(
                p.anchor,
                "distribution",
                side_effect=AssertionError("old-policy forward during CE"),
            ),
            patch.object(
                p.reference,
                "distribution",
                side_effect=AssertionError("reference forward during CE"),
            ),
        ):
            report = pipeline_policy.stream_update(
                p, ctx, records, cfg, supervised=True
            )
        self.assertFalse(report["kl_controls_applied"])
        self.assertEqual(report["optimizer_steps"], 1)
        self.assertAlmostEqual(report["minibatches"][0]["loss"], expected, places=12)
        self.assertFalse(torch.equal(weights["weight"], p.model.weight))

    def test_sft_balanced_epochs_pause_and_exact_optimizer_resume(self):
        import torch
        from sft_stage import run_sft_batches

        root = self.folder()

        def setup():
            p, ctx, records, cfg = self.toy()
            cfg.update(warmup_epochs=2, warmup_lr=0.01, sft_checkpoint_steps=2)
            for record in records:
                record["sample"].old_logps = None
                record["weight"] = 1.0
            return p, ctx, records, cfg

        p, ctx, records, cfg = setup()
        progress, saved = {}, {}

        def save(label):
            saved[label] = copy.deepcopy(
                {
                    "model": p.model.state_dict(),
                    "optimizer": p.optimizer.state_dict(),
                    "version": p.version,
                    "progress": progress,
                }
            )

        # 3 games, maximum 2 labels/game => 6 balanced labels/epoch,
        # 2 labels/step => 6 steps total. Stop after the third committed step.
        self.assertFalse(
            run_sft_batches(
                p, ctx, records, cfg, progress, save, lambda: p.version >= 3, root
            )
        )
        paused = saved["paused-sft-step-3"]
        self.assertEqual(paused["progress"]["sft_steps"], 3)
        self.assertIn("sft-step-2", saved)
        p, ctx, records, cfg = setup()
        p.model.load_state_dict(paused["model"])
        p.optimizer.load_state_dict(paused["optimizer"])
        p.version = paused["version"]
        progress = paused["progress"]
        self.assertTrue(
            run_sft_batches(p, ctx, records, cfg, progress, save, lambda: False, root)
        )
        resumed = copy.deepcopy(p.model.state_dict())
        resumed_optimizer = copy.deepcopy(p.optimizer.state_dict())
        self.assertEqual(progress["sft_steps"], 6)
        self.assertTrue(progress["warmup_done"])
        p, ctx, records, cfg = setup()
        progress = {}
        self.assertTrue(
            run_sft_batches(p, ctx, records, cfg, progress, save, lambda: False, root)
        )
        for key, value in resumed.items():
            torch.testing.assert_close(value, p.model.state_dict()[key], rtol=0, atol=0)
        for index, state in resumed_optimizer["state"].items():
            for key, value in state.items():
                torch.testing.assert_close(
                    value, p.optimizer.state_dict()["state"][index][key], rtol=0, atol=0
                )

    def test_sft_evaluation_reports_fallback_without_fabricating_improvement(self):
        root = self.folder()
        episode = root / "rank-0" / "game"
        episode.mkdir(parents=True)
        common.dump(
            episode / "episode.json",
            {
                "game": "pong",
                "seed": 8,
                "policy_version": 3,
                "status": "complete",
                "raw_best": 0,
                "first_playing_observation_s": None,
            },
        )
        transitions = [
            {
                "action": {"tool": "skip"},
                "execution": {"ok": True},
                "trace": {"status": "fallback", "error": "invalid JSON"},
            },
            {
                "action": {"tool": "skip"},
                "execution": {"ok": True},
                "trace": {"status": "complete"},
            },
            {
                "action": {"tool": "click"},
                "execution": {"ok": True},
                "trace": {"status": "complete"},
            },
        ]
        (episode / "transitions.jsonl").write_text(
            "\n".join(json.dumps(r) for r in transitions)
        )
        row = common.episode_metrics(episode)
        self.assertEqual(row["action_counts"], {"skip": 2, "click": 1})
        self.assertEqual(row["non_skip_steps"], 1)
        self.assertEqual(row["valid_action_steps"], 2)
        self.assertEqual(row["fallback_errors"], {"invalid JSON": 1})
        common.write_evaluation(root, [row])
        report = json.loads((root / "evaluation.json").read_text(encoding="utf-8"))
        self.assertFalse(report["comparison_available"])
        self.assertFalse(report["official_kaggle_score"])
        self.assertNotIn("delta", report)
        self.assertIn(
            "fallback_errors", (root / "analysis.html").read_text(encoding="utf-8")
        )

    def test_partial_update_rolls_back_weights_optimizer_and_version_on_stop(self):
        import torch

        p, ctx, records, cfg = self.toy()
        weights = copy.deepcopy(p.model.state_dict())
        count = 0

        def stop():
            nonlocal count
            count += 1
            return count == 2

        with self.assertRaises(InterruptedError):
            pipeline_policy.stream_update(p, ctx, records, cfg, should_stop=stop)
        for key, value in weights.items():
            torch.testing.assert_close(value, p.model.state_dict()[key], rtol=0, atol=0)
        self.assertEqual(p.optimizer.state, {})
        self.assertEqual(p.version, 0)

    def test_actual_behavior_probability_mismatch_is_rejected(self):
        p, ctx, records, cfg = self.toy()
        for record in records:
            record["sample"].old_logps += 2
        with self.assertRaisesRegex(ValueError, "probability parity"):
            pipeline_policy.stream_update(p, ctx, records, cfg)
        self.assertEqual(p.optimizer.state, {})
        self.assertEqual(p.version, 0)

    def test_ppo_clipping_both_advantage_signs(self):
        import torch

        old = torch.tensor([0.0], dtype=torch.float64)
        new = torch.tensor([2.0], dtype=torch.float64)
        self.assertAlmostEqual(
            pipeline_policy.surrogate(new, old, 1, 1, 0.2).item(), -1.2
        )
        self.assertAlmostEqual(
            pipeline_policy.surrogate(new, old, -1, 1, 0.2).item(),
            torch.exp(new).item(),
        )

    def test_notebook_controller_sources_are_exact_and_all_cells_compile(self):
        p = ROOT / "kaggle/game_learning_pipeline.ipynb"
        if not p.exists():
            self.skipTest("build notebook first")
        import ast

        nb = json.loads(p.read_text(encoding="utf-8"))
        for cell in nb["cells"]:
            if cell["cell_type"] != "code":
                continue
            tree = ast.parse("".join(cell["source"]))
            for node in tree.body:
                if isinstance(node, ast.Assign) and any(
                    isinstance(t, ast.Name) and t.id == "SOURCES" for t in node.targets
                ):
                    sources = ast.literal_eval(node.value)
                    for name, value in sources.items():
                        self.assertEqual(
                            value, (ROOT / "kaggle" / name).read_text(encoding="utf-8")
                        )


if __name__ == "__main__":
    unittest.main()
