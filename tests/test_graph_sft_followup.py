"""Control-flow checks: evaluation cannot update the router or enter its train split."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from submission.call_graph import AdaptiveRouter, GraphConfig
from training import ROOT
from training.graph_sft_reevaluate import evaluate


class FakeBackend:
    def __init__(self, *args, **kwargs):
        self.stats = {"quantization": "diagnostic-test-only"}

    def warmup(self, request):
        return None


class FakeEnv:
    def __init__(self, *args, **kwargs):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def reset(self):
        return SimpleNamespace(observation=None)

    def tools(self):
        return []


class GraphFollowupTests(unittest.TestCase):
    def fixture(self, root):
        for name in ["parent", "trained"]:
            p = root / name
            p.mkdir()
            (p / "adapter_model.safetensors").write_bytes(name.encode())
        config = GraphConfig.load(ROOT / "config/graph_curriculum_v1.json")
        router = AdaptiveRouter(config)
        router.updates = 6
        router.save(root / "prior.json")

    def run_fake(self, root, calls, failed=False):
        def episode(backend, out, **kwargs):
            calls.append(kwargs)
            if failed:
                return {"status": "failed", "driver_error": "test-only browser failure"}
            if kwargs["learn"]:
                kwargs["router"].weights[0][0] += 0.1
                kwargs["router"].updates += 1
            return {"status": "complete", "driver_error": None}

        with (
            patch("training.graph_sft_reevaluate.prepare"),
            patch("training.graph_sft_reevaluate.HFGameBackend", FakeBackend),
            patch("training.graph_sft_reevaluate.BrowserEnv", FakeEnv),
            patch("training.graph_sft_reevaluate.LLMAgent") as agent,
            patch(
                "training.graph_sft_reevaluate.realtime_episode", side_effect=episode
            ),
            patch(
                "torch.cuda.get_device_properties",
                return_value=SimpleNamespace(total_memory=48 * 1024**3),
            ),
            patch("torch.cuda.set_per_process_memory_fraction"),
            patch("torch.cuda.empty_cache"),
        ):
            agent.return_value.build_request.return_value = {}
            evaluate(
                root / "parent",
                root / "trained",
                root / "model",
                root / "prior.json",
                root / "out",
            )

    def test_frozen_evaluation_and_separate_training_seeds(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.fixture(root)
            prior = (root / "prior.json").read_bytes()
            calls = []
            self.run_fake(root, calls)
            report = json.loads((root / "out/report.json").read_text())
            self.assertEqual(report["status"], "complete")
            self.assertEqual(len(calls), 38)
            train = [c for c in calls if c["learn"]]
            evaluation = [c for c in calls if not c["learn"]]
            self.assertEqual(len(train), 6)
            self.assertTrue(all(c["game_id"] == "external_2048_v2" for c in train))
            self.assertTrue(
                all(not c["graph_config"].explore for c in evaluation if c["router"])
            )
            self.assertFalse(
                {c["seed"] for c in train} & {c["seed"] for c in evaluation}
            )
            self.assertEqual(
                report["router_updates_after"] - report["router_updates_before"], 6
            )
            self.assertEqual((root / "prior.json").read_bytes(), prior)

    def test_failed_browser_is_reported_as_failed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.fixture(root)
            with self.assertRaisesRegex(RuntimeError, "incomplete evaluation"):
                self.run_fake(root, [], failed=True)
            report = json.loads((root / "out/report.json").read_text())
            self.assertEqual(report["status"], "failed")
            self.assertEqual(report["router_training"], [])


if __name__ == "__main__":
    unittest.main()
