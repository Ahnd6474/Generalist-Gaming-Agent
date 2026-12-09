from __future__ import annotations

import hashlib
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from training import ROOT
from training.native_actions import decode, encode, step
from training.native_data import (
    FORMAT,
    Writer,
    atari_frames,
    check_entry,
    iter_coinrun,
    iter_smallworlds,
    normalize,
    observation_key,
    setup_imports,
    verify,
)
from training.qwen_data import MODEL, MODEL_REVISION, sha256, write_json
from training.qwen_sft import main as sft_main
from training.qwen_sft import prepare


class CodecTests(unittest.TestCase):
    def test_all_native_action_spaces_round_trip(self):
        for domain, size in [
            ("atari/pong", 18),
            ("procgen/ninja", 15),
            ("coinrun/procgen", 15),
            ("babyai/go-to", 7),
            ("smallworlds/v2", 6),
        ]:
            for action in range(size):
                self.assertEqual(decode(encode(domain, action), domain), action)
            for invalid in [True, -1, size, 1.0, "1"]:
                with self.assertRaises(ValueError):
                    encode(domain, invalid)

    def test_cross_game_and_actual_environment_bounds(self):
        command = encode("atari/pong", 17)
        with self.assertRaisesRegex(ValueError, "domain"):
            decode(command, "atari/breakout")
        with self.assertRaisesRegex(ValueError, "unavailable"):
            decode(command, "atari/pong", environment_actions=6)

    def test_native_environment_executes_exact_id(self):
        class Env:
            action_space = type("Discrete", (), {"n": 15})()

            def step(self, action):
                return action

        self.assertEqual(step(Env(), encode("procgen/ninja", 8), "procgen/ninja"), 8)

    def test_rgba_stack_keeps_alpha_as_fourth_history_frame(self):
        image = Image.new("RGBA", (84, 84), (11, 22, 33, 44))
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        frames = atari_frames({"bytes": buffer.getvalue()})
        self.assertEqual(len(frames), 4)
        self.assertEqual(
            [frame.getpixel((0, 0)) for frame in frames],
            [(v, v, v) for v in (11, 22, 33, 44)],
        )


class BundleTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.writer = Writer(self.root, self.root)

    def tearDown(self):
        self.writer.close()
        self.temp.cleanup()

    def proof(self, stage, split, source, episode):
        return {
            "stage": stage,
            "split": split,
            "source": source,
            "source_split": "train",
            "episode": episode,
        }

    def fill(self):
        w = self.writer
        w.add(
            "babyai/go-to",
            2,
            {"grid": [0], "goal": "빨간 공"},
            [],
            self.proof("policy", "validation", "jat-project/jat-dataset", "val-baby"),
        )
        w.add(
            "smallworlds/v2",
            1,
            {"goal": 1},
            [Image.new("RGB", (4, 4), c) for c in ("blue", "white")],
            self.proof(
                "inverse",
                "validation",
                "maxmill/small-worlds-pixel-platformer",
                "val-world",
            ),
        )
        w.add(
            "atari/pong",
            3,
            {"game": "pong"},
            [
                Image.new("RGB", (4, 4), c)
                for c in ("black", "gray", "orange", "purple")
            ],
            self.proof("policy", "train", "jat-project/jat-dataset", "train-pong"),
        )
        w.add(
            "coinrun/procgen",
            8,
            {"game": "coinrun"},
            [Image.new("RGB", (4, 4), c) for c in ("red", "green")],
            self.proof("inverse", "train", "p-doom/coinrun-dataset", "train-coin"),
        )

    def publish(self):
        self.writer.close()
        manifest = {
            "version": 1,
            "status": "ready",
            "format": FORMAT,
            "model": MODEL,
            "model_revision": MODEL_REVISION,
            "export_root": str(self.root),
            "images": list(self.writer.images.values()),
            "rows": dict(self.writer.rows),
            "files": {path.name: sha256(path) for path in self.root.glob("*.jsonl")},
        }
        write_json(self.root / "manifest.json", manifest)

    def test_multimodal_and_symbolic_bundle_and_both_launcher_stages(self):
        self.fill()
        self.publish()
        report = verify(self.root)
        self.assertEqual(report["split_overlap"], 0)
        for stage in ("policy", "inverse"):
            plan = prepare(
                self.root,
                self.root / "run",
                ROOT / "config/qwen35_gui_lora.json",
                stage,
            )
            self.assertIn(str(self.root / (stage + ".train.jsonl")), plan["argv"])
            self.assertEqual(
                json.loads(plan["argv"][plan["argv"].index("--model_kwargs") + 1]),
                {"use_kernels": False},
            )
            self.assertEqual(plan["environment_defaults"]["USE_HUB_KERNELS"], "0")

    def test_run_uses_the_current_python_environment_not_a_path_swift(self):
        import sys

        self.fill()
        self.publish()
        with (
            patch("training.qwen_sft.metadata.version", return_value="4.6.2"),
            patch("training.qwen_sft.subprocess.run") as run,
        ):
            sft_main(
                ["--data", str(self.root), "--output", str(self.root / "run"), "--run"]
            )
        self.assertEqual(
            run.call_args.args[0][:3], [sys.executable, "-m", "swift.cli.sft"]
        )

    def test_curriculum_dry_run_never_starts_training(self):
        from training.qwen_curriculum import main

        with (
            patch(
                "training.qwen_curriculum.prepare",
                return_value={"training_started": False},
            ) as prepare_mock,
            patch("training.qwen_curriculum.run_sft") as run,
            redirect_stdout(io.StringIO()) as out,
        ):
            main(["--native", "native", "--gui", "gui"])
        self.assertEqual(prepare_mock.call_count, 3)
        run.assert_not_called()
        self.assertFalse(json.loads(out.getvalue())["training_started"])

    def test_future_images_are_not_policy_inputs_and_random_not_policy(self):
        self.fill()
        self.writer.add(
            "coinrun/procgen",
            1,
            {"game": "coinrun"},
            [Image.new("RGB", (4, 4), "yellow")],
            self.proof("policy", "train", "p-doom/coinrun-dataset", "random-policy"),
        )
        self.publish()
        with self.assertRaisesRegex(ValueError, "random action"):
            verify(self.root)

    def test_cross_stage_validation_image_overlap_is_purged(self):
        self.fill()
        before = sum(self.writer.rows.values())
        self.writer.add(
            "procgen/ninja",
            7,
            {},
            [Image.new("RGB", (4, 4), "blue")],
            self.proof("policy", "train", "EpicPinkPenguin/procgen", "another"),
        )
        self.assertEqual(sum(self.writer.rows.values()), before)
        self.assertEqual(self.writer.excluded["validation_overlap"], 1)

    def test_symbolic_observation_overlap_is_purged(self):
        self.fill()
        self.writer.add(
            "babyai/go-to",
            1,
            {"grid": [0], "goal": "빨간 공"},
            [],
            self.proof(
                "policy", "train", "jat-project/jat-dataset", "different-episode"
            ),
        )
        self.assertEqual(self.writer.excluded["validation_overlap"], 1)

    def test_symbolic_overlap_across_task_names_is_purged(self):
        self.fill()
        self.writer.add(
            "babyai/another-task",
            1,
            {"game": "different-task-name", "grid": [0], "goal": "빨간 공"},
            [],
            self.proof(
                "policy", "train", "jat-project/jat-dataset", "different-episode"
            ),
        )
        self.assertEqual(self.writer.excluded["validation_overlap"], 1)

    def test_legacy_normalization_removes_cross_task_symbolic_overlap(self):
        original = observation_key
        with patch(
            "training.native_data.observation_key",
            side_effect=lambda context, **kwargs: original(context, legacy=True),
        ):
            self.fill()
            self.writer.add(
                "babyai/another-task",
                1,
                {"game": "different-task-name", "grid": [0], "goal": "빨간 공"},
                [],
                self.proof(
                    "policy", "train", "jat-project/jat-dataset", "different-episode"
                ),
            )
        self.publish()
        with tempfile.TemporaryDirectory() as other:
            destination = Path(other) / "normalized"
            report = normalize(self.root, destination)
            self.assertEqual(report["symbolic_overlap_removed"], 1)
            self.assertEqual(verify(destination)["split_overlap"], 0)
        with self.assertRaisesRegex(ValueError, "superseded"):
            verify(self.root)

    def test_modified_image_and_jsonl_are_rejected(self):
        self.fill()
        self.publish()
        image = next((self.root / "images").glob("*/*.png"))
        image.write_bytes(b"bad image")
        with self.assertRaisesRegex(ValueError, "image hash"):
            verify(self.root)
        (self.root / "policy.train.jsonl").write_text("{}\n")
        with self.assertRaisesRegex(ValueError, "export hash"):
            verify(self.root)

    def test_job_relocation_rewrites_paths_and_preserves_originals(self):
        from scripts.prepare_qwen_job import relocate

        self.fill()
        self.publish()
        destination = self.root / "relocated"
        relocate(self.root, destination, destination, native=True)
        self.assertEqual(verify(destination)["split_overlap"], 0)
        manifest = json.loads((destination / "manifest.json").read_text())
        self.assertEqual(
            manifest["relocated_from"]["manifest_sha256"],
            sha256(self.root / "manifest.json"),
        )

    def test_consumed_source_requires_current_audit_and_hash(self):
        path = self.root / "data/raw/source.bin"
        path.parent.mkdir(parents=True)
        path.write_bytes(b"source")
        report = self.root / "data/audit/results/abc.json"
        report.parent.mkdir(parents=True)
        stat = path.stat()
        write_json(
            report,
            {
                "status": "pass",
                "version": 1,
                "size": stat.st_size,
                "mtime_ns": stat.st_mtime_ns,
            },
        )
        overlay = self.root / "data/audit/overlay.gz"
        overlay.write_bytes(b"test-overlay")
        entry = {
            "id": "abc",
            "path": "raw/source.bin",
            "status": "pass",
            "sha256": hashlib.sha256(b"source").hexdigest(),
            "overlay": "audit/overlay.gz",
        }
        self.assertEqual(check_entry(self.root, entry)[0], path)
        path.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "source changed"):
            check_entry(self.root, entry)


class TransitionTests(unittest.TestCase):
    def setUp(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("native binary readers require numpy")
        self.np = np
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.addCleanup(self.temp.cleanup)
        self.entry = {
            "id": "0" * 64,
            "source": "maxmill/small-worlds-pixel-platformer",
            "path": "raw/world.npz",
            "sha256": "0" * 64,
            "revision": "test",
            "split": "train",
            "license": "mit",
            "transition_mask": "mask.npz",
        }

    def test_smallworlds_boundaries_sentinels_and_random_policy(self):
        np = self.np
        (self.root / "data").mkdir()
        mask = np.array([True, True, False, True, True, False])
        np.savez(self.root / "data/mask.npz", valid_transition=mask)
        path = self.root / "world.npz"
        np.savez(
            path,
            frames=np.zeros((6, 4, 4, 3), dtype=np.uint8),
            actions=np.array([1, 2, 255, 3, 4, 255]),
            terminal=np.array([False, False, True, False, False, True]),
            ep_id=np.array([10, 10, 10, 20, 20, 20]),
            rewards=np.zeros(6),
            action_vecs=np.zeros((6, 16)),
            goal=np.zeros(6),
            policies=np.array(["scripted", "random"]),
            action_space_version=2,
            n_actions=6,
        )
        rows = list(
            iter_smallworlds(
                self.root,
                path,
                self.entry,
                {"seed": 1},
                {("policy", "train"): 20, ("inverse", "train"): 20},
            )
        )
        self.assertEqual(len(rows), 6)
        for _, action, _, images, proof in rows:
            self.assertIn(proof["step"], [0, 1, 3, 4])
            self.assertNotEqual(action, 255)
            if proof["stage"] == "policy":
                self.assertEqual(proof["policy"], "scripted")
                self.assertEqual(len(images), 1)
            else:
                self.assertEqual(len(images), 2)
        np.savez(self.root / "data/mask.npz", valid_transition=~mask)
        with self.assertRaisesRegex(ValueError, "mask changed"):
            list(
                iter_smallworlds(
                    self.root,
                    path,
                    self.entry,
                    {"seed": 1},
                    {("policy", "train"): 20, ("inverse", "train"): 20},
                )
            )

    def test_coinrun_never_crosses_chunks_or_trailing_reset(self):
        import pickle

        setup_imports(ROOT)
        try:
            import arrayrecord_portable
        except ImportError:
            self.skipTest("CoinRun reader requires zstandard")
        chunk = {
            "sequence_length": 5,
            "raw_video": bytes(5 * 64 * 64 * 3),
            "actions": [1, 2, 3, 4, 5],
        }
        entry = {**self.entry, "source": "p-doom/coinrun-dataset"}
        with patch.object(
            arrayrecord_portable, "records", return_value=iter([pickle.dumps(chunk)])
        ):
            rows = list(
                iter_coinrun(self.root / "unused", entry, (set(), [], {}), 20, 1)
            )
        self.assertEqual({row[4]["step"] for row in rows}, {0, 1, 2})
        self.assertTrue(all(row[4]["stage"] == "inverse" for row in rows))


if __name__ == "__main__":
    unittest.main()
