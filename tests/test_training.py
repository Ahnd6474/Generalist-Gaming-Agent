"""Registry, score semantics, integrity and trajectory-boundary regressions."""

import hashlib
import io
import json
import os
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from training import ROOT

# isort: split
from gga.protocol import Action, Observation
from gga.state import instrument

from training.dataset import EpisodeWriter, iter_sequences
from training.env import BrowserEnv, RewardTracker, StepResult
from training.readers import CAVEBOTS, READERS
from training.registry import fetch_zip, get_game, import_game, list_games


def sample_result(frame, *, reward=1, terminal=False, truncated=False):
    obs = Observation(
        image=f"jpeg-{frame}".encode(),
        elapsed_s=frame / 20,
        frame=frame,
        info={"grid_frames": 4},
        last_action={"ok": True, "frame": max(0, frame - 4)},
    )
    return StepResult(
        obs,
        reward,
        terminal,
        truncated,
        {
            "reading": {"state": "playing", "value": frame, "metric_valid": True},
            "normalized_score": frame / 100,
            "mode": "fixed_step",
        },
    )


class RegistryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.store = Path(self.temp.name) / "games"

    def register(self, game_id="tiny", **overrides):
        args = {
            "source": ROOT / "examples/tiny_runner/game",
            "game_id": game_id,
            "entry": "index.html",
            "reader_file": ROOT / "examples/tiny_runner/reader.js",
            "description": "Collect points",
            "controls": "ArrowRight",
            "license_name": "MIT",
            "reference": 20,
            "viewport": (320, 240),
            "store": self.store,
        }
        args.update(overrides)
        return import_game(**args)

    def test_import_keeps_provenance_and_verifies_integrity(self):
        folder = self.register(source_url="https://example.org/game")
        definition = get_game("tiny", self.store)
        self.assertEqual(
            definition.provenance["source_url"], "https://example.org/game"
        )
        self.assertEqual(definition.split, "train")
        self.assertTrue(definition.spec.entry_path.is_file())
        self.assertIn("__ggaGroundTruthRead", definition.init_script)
        (folder / "assets/game.js").write_text("changed", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "assets changed"):
            get_game("tiny", self.store)

    def test_changed_score_reader_is_rejected(self):
        folder = self.register()
        (folder / "reader.js").write_text(
            "return {state:'playing',value:9999}", encoding="utf-8"
        )
        with self.assertRaisesRegex(ValueError, "reader changed"):
            get_game("tiny", self.store)

    def test_prevents_split_leakage_and_overwriting(self):
        self.register(family="runner")
        with self.assertRaises(FileExistsError):
            self.register()
        with self.assertRaisesRegex(ValueError, "different splits"):
            self.register("tiny_other", split="validation")
        self.register("tiny_other", split="train", family="runner")
        self.assertEqual(len(list_games(self.store)), 6)

    def test_invalid_imports_do_not_leave_a_registered_game(self):
        for config in (
            {"game_id": "../escape"},
            {"entry": "../../LICENSE"},
            {"game_id": "off_line"},
            {"license_name": ""},
            {"reference": 0},
            {"viewport": (0, 640)},
            {"split": "public"},
        ):
            with self.subTest(config=config), self.assertRaises(ValueError):
                self.register(**config)
        self.assertFalse((self.store / "tiny").exists())

    def test_zip_fetch_verifies_hash_and_rejects_traversal(self):
        for name, expected_error in [("index.html", None), ("../escape.txt", "unsafe")]:
            stream = io.BytesIO()
            with zipfile.ZipFile(stream, "w") as bundle:
                bundle.writestr(name, "test")
            body = stream.getvalue()
            destination = Path(self.temp.name) / (
                "safe" if expected_error is None else "unsafe"
            )
            with patch("training.registry.urlopen", return_value=io.BytesIO(body)):
                if expected_error:
                    with self.assertRaisesRegex(ValueError, expected_error):
                        fetch_zip(
                            "https://example.org/game.zip",
                            destination,
                            hashlib.sha256(body).hexdigest(),
                        )
                else:
                    fetch_zip(
                        "https://example.org/game.zip",
                        destination,
                        hashlib.sha256(body).hexdigest(),
                    )
                    self.assertTrue((destination / "index.html").is_file())
        with (
            patch(
                "training.registry.urlopen",
                return_value=io.BytesIO(b"not the expected archive"),
            ),
            self.assertRaisesRegex(ValueError, "mismatch"),
        ):
            fetch_zip(
                "https://example.org/game.zip",
                Path(self.temp.name) / "bad_hash",
                "0" * 64,
            )


class ScoreTests(unittest.TestCase):
    def test_all_pinned_readers_apply_without_editing_original_assets(self):
        for game_id in READERS:
            definition = get_game(game_id)
            with self.subTest(game=game_id):
                patched = instrument(definition.reader, definition.spec.asset_root)
                self.assertTrue(patched)
                for hook in definition.reader.hooks:
                    original = (definition.spec.asset_root / hook.path).read_bytes()
                    self.assertEqual(hashlib.sha256(original).hexdigest(), hook.sha256)
                    with self.assertRaises(ValueError):
                        hook.apply(original + b"changed")

    def test_rewards_preserve_decreases_and_mask_gaps(self):
        tracker = RewardTracker({"reference": 20, "direction": "maximize"})

        def read(value):
            return tracker.update({"value": value, "metric_valid": True})

        self.assertEqual(read(10), (None, 0.5))
        self.assertEqual(read(8), (-2, 0.5))
        self.assertEqual(tracker.update({"metric_valid": False}), (None, 0.5))
        self.assertEqual(read(9), (None, 0.5))
        self.assertEqual(read(12), (3, 0.6))

    def test_minimize_rewards_and_scores(self):
        tracker = RewardTracker({"reference": 10, "direction": "minimize"})
        tracker.update({"value": 20, "metric_valid": True})
        self.assertEqual(
            tracker.update({"value": 15, "metric_valid": True}), (5, 10 / 15)
        )


class DatasetTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def episode(self, *, split="train", complete=True):
        with EpisodeWriter(
            self.root,
            game_id="tiny",
            provenance={"content_id": "test"},
            split=split,
            seed=1,
            policy="test",
        ) as writer:
            writer.start(sample_result(0, reward=None))
            writer.append(Action("skip"), sample_result(4, reward=None))
            writer.append(Action("skip"), sample_result(8))
            writer.append(Action("skip"), sample_result(12, truncated=complete))
        return writer.path

    def test_sequence_windows_respect_episode_split_and_reward_masks(self):
        self.episode()
        self.episode()
        self.episode(split="validation")
        self.episode(complete=False)
        windows = list(iter_sequences(self.root, 2, split="train", load_images=True))
        self.assertEqual(len(windows), 4)
        self.assertEqual(windows[0]["reward_valid"], [False, True])
        self.assertEqual(len(windows[0]["images"]), 3)
        self.assertEqual(windows[0]["images"][0], b"jpeg-0")
        self.assertEqual(len(list(iter_sequences(self.root, 2, split="validation"))), 2)

    def test_corrupted_images_are_rejected(self):
        episode = self.episode()
        (episode / "frames/000001.jpg").write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "checksum"):
            list(iter_sequences(self.root, 1))

    def test_image_paths_cannot_escape_episode(self):
        episode = self.episode()
        file = episode / "transitions.jsonl"
        rows = [
            json.loads(line) for line in file.read_text(encoding="utf-8").splitlines()
        ]
        rows[0]["observation"]["image"] = "../../outside.jpg"
        file.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "escapes"):
            list(iter_sequences(self.root, 1))

    def test_broken_observation_chain_is_rejected(self):
        episode = self.episode()
        file = episode / "transitions.jsonl"
        rows = [
            json.loads(line) for line in file.read_text(encoding="utf-8").splitlines()
        ]
        rows[1]["observation"]["frame"] = 500
        file.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "chain"):
            list(iter_sequences(self.root, 1))


@unittest.skipUnless(
    os.environ.get("GGA_RUN_BROWSER_TESTS") == "1",
    "set GGA_RUN_BROWSER_TESTS=1 for Chromium integration tests",
)
class BrowserIntegrationTests(unittest.TestCase):
    def test_all_four_games_enter_playing_and_emit_metrics(self):
        openers = {
            "off_line": Action("press_key", {"key": "Space"}),
            "blarglike": Action("press_key", {"key": "Space"}),
            "asteroid_capitalist": Action("click", {"x": 800, "y": 625}),
            "cavebots": Action("click", {"x": 800, "y": 335}),
        }
        for game, opener in openers.items():
            with (
                self.subTest(game=game),
                BrowserEnv(game, max_seconds=10, step_frames=20, seed=42) as env,
            ):
                initial = env.reset()
                self.assertEqual(initial.info["reading"]["state"], "menu")
                result = env.step(opener)
                while (
                    result.info["reading"]["state"] == "menu" and not result.truncated
                ):
                    result = env.step(Action("skip"))
                self.assertEqual(result.info["reading"]["state"], "playing")
                self.assertEqual(
                    result.info["accepted_frame"],
                    result.observation.last_action["frame"],
                )
                result = env.step(Action("skip"))
                self.assertIsNone(result.info["applied_frame"])
                self.assertEqual(result.info["action_schedule"], [])
                self.assertTrue(result.info["reading"]["metric_valid"])
                self.assertIsNotNone(result.reward)
                self.assertNotIn("score", result.observation.info)
                self.assertNotIn("reading", result.observation.info)
                if game in {"off_line", "cavebots"}:
                    self.assertGreater(result.info["reading"]["value"], 0)

    def test_external_import_terminal_reward_and_recording_roundtrip(self):
        with tempfile.TemporaryDirectory() as temp:
            store = Path(temp) / "games"
            import_game(
                ROOT / "examples/tiny_runner/game",
                game_id="tiny",
                entry="index.html",
                reader_file=ROOT / "examples/tiny_runner/reader.js",
                description="Collect 20 points",
                controls="ArrowRight",
                license_name="MIT",
                viewport=(320, 240),
                reference=20,
                store=store,
            )
            game = get_game("tiny", store)
            with (
                BrowserEnv(game, max_seconds=10) as env,
                EpisodeWriter(
                    Path(temp) / "episodes",
                    game_id="tiny",
                    provenance=game.provenance,
                    split=game.split,
                    seed=0,
                    policy="test",
                ) as writer,
            ):
                result = env.reset()
                writer.start(result)
                action = Action("key_down", {"key": "ArrowRight"})
                while not (result.terminated or result.truncated):
                    result = env.step(action)
                    if action.tool == "key_down":
                        self.assertEqual(
                            result.info["action_schedule"][0]["keys"], ["ArrowRight"]
                        )
                        self.assertEqual(result.info["applied_frame"], 0)
                    writer.append(action, result)
                    action = Action("skip")
                self.assertTrue(result.terminated)
                self.assertFalse(result.truncated)
                self.assertEqual(result.info["normalized_score"], 1)
                with self.assertRaises(RuntimeError):
                    env.step(Action("skip"))
            sequences = list(iter_sequences(Path(temp) / "episodes", 2, split="train"))
            self.assertGreater(len(sequences), 0)

    def test_off_line_real_death_and_cavebots_terminal_layout(self):
        with BrowserEnv("off_line", max_seconds=20, step_frames=20) as env:
            env.reset()
            result = env.step(Action("press_key", {"key": "Space"}))
            result = env.step(Action("key_down", {"key": "ArrowLeft"}))
            while not (result.terminated or result.truncated):
                result = env.step(Action("skip"))
            self.assertTrue(result.terminated)
            self.assertLess(result.observation.elapsed_s, 20)
        # Exercise the pinned struct interpretation for defeat and victory as
        # well as the live memory interpretation covered by the four-game test.
        with BrowserEnv("off_line", max_seconds=1) as env:
            env.reset()
            js = """() => {
              const buffer=new ArrayBuffer(2048),d=new DataView(buffer),w=128;
              globalThis.__trainingWasm={exports:{mem:{buffer},__trainingRunner:{value:16n},__trainingScene:{value:5}}};
              d.setBigUint64(32,BigInt(w),true);d.setFloat64(w,1920,true);
              d.setFloat64(w+360,80,true);d.setFloat64(w+376,0.8,true);
              d.setBigUint64(w+240,1000n,true);d.setBigUint64(w+248,0n,true);
            }"""
            env._runner.run(env.browser.page.evaluate(js))
            env._runner.run(env.browser.page.evaluate(CAVEBOTS))
            defeat = env._runner.run(env.browser.read())
            self.assertEqual((defeat["state"], defeat["value"]), ("terminal", 100))
            env._runner.run(
                env.browser.page.evaluate(
                    "new DataView(__trainingWasm.exports.mem.buffer).setUint8(1000,1)"
                )
            )
            victory = env._runner.run(env.browser.read())
            self.assertEqual((victory["state"], victory["value"]), ("terminal", 600))
            env._runner.run(
                env.browser.page.evaluate("__trainingWasm.exports.__trainingScene.value=1")
            )
            menu = env._runner.run(env.browser.read())
            self.assertEqual((menu["state"], menu["value"]), ("menu", 0))


if __name__ == "__main__":
    unittest.main()
