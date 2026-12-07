"""Learning regressions: update effectiveness, masks, boundaries and checkpoints."""

import importlib.util
import json
import math
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from io import BytesIO, StringIO
from pathlib import Path

from training import ROOT

# isort: split
from gga.protocol import Action, Observation, tools

from training.actions import ActionCatalog

TORCH_AVAILABLE = importlib.util.find_spec("torch") is not None
if TORCH_AVAILABLE:
    import torch
    from PIL import Image

    from training.cli import main
    from training.dataset import EpisodeWriter, iter_sequences
    from training.env import StepResult
    from training.learner import (
        Learner,
        LearnerConfig,
        discounted_target,
        expectile_loss,
    )
    from training.policy import CheckpointAgent
    from training.registry import import_game
    from training.replay import (
        CONTEXT_SIZE,
        ReplayBuffer,
        Transition,
        context_features,
        load_replay,
    )


def jpeg(color):
    stream = BytesIO()
    Image.new("RGB", (64, 64), color).save(stream, format="JPEG")
    return stream.getvalue()


class ActionCatalogTests(unittest.TestCase):
    def test_default_actions_roundtrip_across_viewports(self):
        catalog = ActionCatalog.default()
        for width, height in ((640, 640), (1600, 900), (320, 240)):
            for index in range(len(catalog)):
                action = catalog.decode(index, width, height)
                encoded = catalog.encode(action, width, height)
                self.assertIsNotNone(encoded)
                self.assertEqual(catalog.decode(encoded, width, height), action)

    def test_exact_unknown_action_and_relative_pointer(self):
        catalog = ActionCatalog()
        action = Action(
            "drag", {"x": 17, "y": 31, "x2": 420, "y2": 100, "hold_ms": 300}
        )
        catalog.add(action, 640, 480)
        self.assertEqual(catalog.encode(action, 640, 480), 0)
        self.assertIsNone(catalog.encode(Action("click", {"x": 17, "y": 31}), 640, 480))
        restored = ActionCatalog.from_dict(catalog.to_dict())
        self.assertEqual(restored.decode(0, 640, 480).params["x2"], 420)
        self.assertEqual(restored.decode(0, 1279, 959).params["x2"], 840)

    def test_key_aliases_and_equivalent_frame_durations(self):
        catalog = ActionCatalog()
        catalog.add(
            Action("sequence", {"steps": [{"keys": ["up"], "duration_ms": 200}]}),
            640,
            640,
        )
        self.assertEqual(
            catalog.encode(
                Action(
                    "sequence",
                    {
                        "steps": [
                            {"keys": ["ArrowUp"], "buttons": [], "duration_frames": 4}
                        ]
                    },
                ),
                640,
                640,
            ),
            0,
        )

    def test_malformed_vocabularies_and_indices_are_rejected(self):
        for value in (
            {},
            {"version": 1, "coordinates": "relative", "actions": []},
            {
                "version": 1,
                "coordinates": "relative",
                "actions": [{"tool": "click", "params": {"x": 2, "y": 0.5}}],
            },
        ):
            with self.subTest(value=value), self.assertRaises(ValueError):
                ActionCatalog.from_dict(value)
        with self.assertRaises(ValueError):
            ActionCatalog.default().decode(-1, 640, 640)


@unittest.skipUnless(
    TORCH_AVAILABLE, "install optional learner dependencies: uv sync --extra learn"
)
class LearnerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.catalog = ActionCatalog()
        self.catalog.add(Action("press_key", {"key": "ArrowLeft"}), 64, 64)
        self.catalog.add(Action("press_key", {"key": "ArrowRight"}), 64, 64)
        self.red, self.blue = jpeg("red"), jpeg("blue")

    def replay(self, *, reward=None, accepted=True):
        buffer = ReplayBuffer(16, seed=0)
        for image, action in ((self.red, 0), (self.blue, 1)):
            buffer.add(
                Transition(
                    image,
                    image,
                    image,
                    [0.0] * CONTEXT_SIZE,
                    [0.0] * CONTEXT_SIZE,
                    action,
                    reward,
                    False,
                    False,
                    accepted,
                    0.2,
                )
            )
        return buffer

    def test_reward_gaps_and_refused_actions_do_not_supply_rl_targets(self):
        learner = Learner(self.catalog, LearnerConfig(latent_size=32), device="cpu")
        metrics = learner.update(self.replay(reward=None).sample(4))
        self.assertEqual(metrics["valid_rewards"], 0)
        self.assertEqual(metrics["q_loss"], 0)
        self.assertEqual(metrics["value_loss"], 0)
        self.assertEqual(metrics["reward_loss"], 0)
        rejected = learner.update(self.replay(reward=100, accepted=False).sample(4))
        for key in (
            "actor_loss",
            "q_loss",
            "value_loss",
            "reward_loss",
            "dynamics_loss",
        ):
            self.assertEqual(rejected[key], 0)
        self.assertTrue(all(math.isfinite(value) for value in metrics.values()))

    def test_terminal_and_time_limit_bootstrapping(self):
        targets = discounted_target(
            torch.tensor([1.0, 1.0, 1.0]),
            torch.tensor([True, False, False]),
            torch.tensor([0.2, 0.2, 0.4]),
            torch.tensor([10.0, 10.0, 10.0]),
            0.9,
        )
        torch.testing.assert_close(targets, torch.tensor([1.0, 10.0, 9.1]))
        torch.testing.assert_close(
            expectile_loss(torch.tensor([-2.0, 2.0]), 0.7), torch.tensor([1.2, 2.8])
        )

    def test_training_learns_visual_actions_and_updates_target(self):
        learner = Learner(
            self.catalog,
            LearnerConfig(latent_size=32, learning_rate=0.003, world_weight=0.1),
            device="cpu",
        )
        buffer = self.replay()
        batch = buffer.sample(32)
        initial = {
            key: value.detach().clone()
            for key, value in learner.model.state_dict().items()
        }
        for _ in range(50):
            learner.update(batch)
        predicted = learner.choose(
            batch["images"], batch["context"], deterministic=True
        )
        self.assertGreater(float((predicted == batch["actions"]).float().mean()), 0.95)
        self.assertFalse(
            torch.equal(initial["actor.weight"], learner.model.actor.weight)
        )
        self.assertFalse(
            torch.equal(learner.target.actor.weight, learner.model.actor.weight)
        )
        self.assertTrue(
            all(parameter.grad is None for parameter in learner.target.parameters())
        )

    def test_checkpoint_resume_preserves_policy_optimizer_and_update_count(self):
        learner = Learner(self.catalog, LearnerConfig(latent_size=32), device="cpu")
        batch = self.replay(reward=1).sample(4)
        learner.update(batch)
        path = self.root / "checkpoint.pt"
        learner.save(path, metadata={"test": True})
        restored = Learner.load(path, device="cpu")
        self.assertEqual(restored.updates, 1)
        torch.testing.assert_close(
            learner.choose(batch["images"], batch["context"], deterministic=True),
            restored.choose(batch["images"], batch["context"], deterministic=True),
        )
        first = learner.update(batch)
        second = restored.update(batch)
        self.assertAlmostEqual(first["loss"], second["loss"], places=6)
        for key, value in learner.model.state_dict().items():
            torch.testing.assert_close(value, restored.model.state_dict()[key])

    def test_replay_capacity_and_image_tensor_contract(self):
        buffer = ReplayBuffer(3, seed=1)
        for index in range(5):
            buffer.add(
                Transition(
                    self.red,
                    self.red,
                    self.blue,
                    [0.0] * CONTEXT_SIZE,
                    [0.0] * CONTEXT_SIZE,
                    index,
                    None,
                    False,
                    False,
                    True,
                    0.2,
                )
            )
        self.assertEqual({item.action for item in buffer.items}, {2, 3, 4})
        batch = buffer.sample(4)
        self.assertEqual(batch["images"].shape, (4, 6, 64, 64))
        self.assertTrue(torch.all((batch["images"] >= 0) & (batch["images"] <= 1)))
        self.assertFalse(batch["reward_valid"].any())

    def test_policy_context_never_uses_privileged_score(self):
        observation = Observation(
            self.red,
            1,
            info={
                "description": "Reach the exit",
                "controls": "Arrow keys",
                "width": 64,
                "height": 64,
            },
        )
        before = context_features(observation)
        observation.info.update(score=9999, reward=9999, reading={"value": 9999})
        self.assertEqual(before, context_features(observation))
        learner = Learner(self.catalog, LearnerConfig(latent_size=32), device="cpu")
        policy = CheckpointAgent(learner=learner)
        self.assertIn(policy.step(observation, tools(64, 64)).tool, {"press_key"})

    def dataset(self):
        root = self.root / "data"
        images = [self.red, self.blue, self.red]
        results = []
        for index, image in enumerate(images):
            observation = Observation(
                image,
                index * 0.2,
                info={
                    "description": "Move",
                    "controls": "Arrow keys",
                    "width": 64,
                    "height": 64,
                    "grid_frames": 4,
                },
                frame=index * 4,
                last_action={"ok": True, "frame": max(0, index * 4 - 4)},
            )
            results.append(
                StepResult(
                    observation,
                    None if index == 0 else 1,
                    index == 2,
                    False,
                    {
                        "reading": {
                            "state": "terminal" if index == 2 else "playing",
                            "value": index,
                        },
                        "normalized_score": index / 2,
                    },
                )
            )
        with EpisodeWriter(
            root, game_id="fixture", provenance={}, split="train", seed=0, policy="test"
        ) as writer:
            writer.start(results[0])
            writer.append(Action("press_key", {"key": "ArrowLeft"}), results[1])
            writer.append(Action("press_key", {"key": "ArrowRight"}), results[2])
        return root

    def test_offline_loading_preserves_previous_frame_and_masks_unknown_actions(self):
        root = self.dataset()
        buffer = ReplayBuffer(8)
        stats = load_replay(root, self.catalog, buffer)
        self.assertEqual(stats["coverage"], 1)
        self.assertEqual(len(buffer), 2)
        self.assertEqual(buffer.items[0].previous, buffer.items[0].current)
        self.assertEqual(buffer.items[1].previous, buffer.items[0].current)
        self.assertEqual(buffer.items[1].current, buffer.items[0].following)
        unrelated = ActionCatalog()
        unrelated.add(Action("skip"), 64, 64)
        self.assertEqual(
            load_replay(root, unrelated, ReplayBuffer(8))["unsupported_actions"], 2
        )

    def test_offline_cli_and_resume_create_usable_checkpoint(self):
        root = self.dataset()
        output = self.root / "offline"
        with redirect_stdout(StringIO()):
            result = main(
                [
                    "train-offline",
                    "--data",
                    str(root),
                    "--updates",
                    "2",
                    "--batch-size",
                    "2",
                    "--latent-size",
                    "32",
                    "--device",
                    "cpu",
                    "--output",
                    str(output),
                ]
            )
        self.assertEqual(result, 0)
        self.assertTrue((output / "latest.pt").is_file())
        self.assertEqual(
            json.loads((output / "summary.json").read_text())["updates"], 2
        )
        with redirect_stdout(StringIO()):
            main(
                [
                    "train-offline",
                    "--data",
                    str(root),
                    "--updates",
                    "1",
                    "--batch-size",
                    "2",
                    "--device",
                    "cpu",
                    "--resume",
                    str(output / "latest.pt"),
                    "--output",
                    str(output),
                ]
            )
        self.assertEqual(Learner.load(output / "latest.pt", device="cpu").updates, 3)


@unittest.skipUnless(
    TORCH_AVAILABLE and os.environ.get("GGA_RUN_BROWSER_TESTS") == "1",
    "enable Chromium learner integration with GGA_RUN_BROWSER_TESTS=1 and learner dependencies",
)
class OnlineLearnerIntegrationTests(unittest.TestCase):
    def test_online_updates_and_frozen_evaluation_roundtrip(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            store = root / "games"
            import_game(
                ROOT / "examples/tiny_runner/game",
                game_id="tiny",
                entry="index.html",
                reader_file=ROOT / "examples/tiny_runner/reader.js",
                description="Collect points",
                controls="ArrowRight",
                license_name="MIT",
                viewport=(320, 240),
                reference=20,
                store=store,
            )
            catalog = ActionCatalog()
            catalog.add(Action("key_down", {"key": "ArrowRight"}), 320, 240)
            catalog.add(Action("skip"), 320, 240)
            catalog.save(root / "actions.json")
            output = root / "online"
            with redirect_stdout(StringIO()):
                result = main(
                    [
                        "--store",
                        str(store),
                        "train-online",
                        "--games",
                        "tiny",
                        "--steps",
                        "6",
                        "--seconds",
                        "2",
                        "--warmup",
                        "2",
                        "--batch-size",
                        "2",
                        "--latent-size",
                        "32",
                        "--device",
                        "cpu",
                        "--epsilon",
                        "1",
                        "--action-catalog",
                        str(root / "actions.json"),
                        "--output",
                        str(output),
                    ]
                )
            self.assertEqual(result, 0)
            summary = json.loads((output / "summary.json").read_text())
            self.assertEqual(summary["environment_steps"], 6)
            self.assertEqual(summary["updates"], 5)
            self.assertEqual(len(list(iter_sequences(output / "episodes", 1))), 6)
            with redirect_stdout(StringIO()):
                main(
                    [
                        "--store",
                        str(store),
                        "evaluate",
                        "--games",
                        "tiny",
                        "--checkpoint",
                        str(output / "latest.pt"),
                        "--seconds",
                        "1",
                        "--device",
                        "cpu",
                        "--output",
                        str(root / "evaluation"),
                    ]
                )
            report = json.loads((root / "evaluation/evaluation.json").read_text())
            self.assertEqual(report["updates"], 5)
            self.assertEqual(len(report["episodes"]), 1)
            self.assertEqual(
                Learner.load(output / "latest.pt", device="cpu").updates, 5
            )


if __name__ == "__main__":
    unittest.main()
