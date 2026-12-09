import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from training.qwen_curriculum import main as curriculum_main
from training.qwen_data import MODEL_REVISION
from training.qwen_sft import local_model_source
from training.qwen_sft import main as sft_main


class CachedModelTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / "config.json").write_text("{}", encoding="utf-8")
        (self.root / "weights.safetensors").write_bytes(b"test fixture, not loaded")
        self.index = self.root / "model.safetensors.index.json"
        self.index.write_text(
            json.dumps({"weight_map": {"layer": "weights.safetensors"}}),
            encoding="utf-8",
        )
        metadata = self.root / ".cache/huggingface/download"
        metadata.mkdir(parents=True)
        for name in ("config.json", "weights.safetensors"):
            (metadata / (name + ".metadata")).write_text(
                MODEL_REVISION + "\netag\n0\n", encoding="utf-8"
            )

    def test_only_the_pinned_cached_revision_is_selected(self):
        self.assertEqual(
            local_model_source(self.root, MODEL_REVISION), str(self.root.resolve())
        )
        with self.assertRaisesRegex(ValueError, "attestation"):
            local_model_source(self.root, "0" * 40)

    def test_model_index_cannot_escape_the_snapshot(self):
        self.index.write_text(
            json.dumps({"weight_map": {"layer": "../other.safetensors"}}),
            encoding="utf-8",
        )
        with self.assertRaisesRegex(ValueError, "unsafe"):
            local_model_source(self.root, MODEL_REVISION)

    def test_two_gpu_launch_uses_torchrun_and_keeps_selected_devices(self):
        plan = {
            "argv": ["swift", "sft", "--model", "cached"],
            "framework_version": "4.6.2",
            "environment_defaults": {
                "NPROC_PER_NODE": "1",
                "CUDA_VISIBLE_DEVICES": "0",
            },
        }
        with (
            patch("training.qwen_sft.prepare", return_value=plan),
            patch("training.qwen_sft.metadata.version", return_value="4.6.2"),
            patch("training.qwen_sft.subprocess.run") as run,
            patch.dict(
                os.environ,
                {
                    "NPROC_PER_NODE": "2",
                    "CUDA_VISIBLE_DEVICES": "0,1",
                    "WORLD_SIZE": "1",
                },
            ),
        ):
            sft_main(["--data", "unused", "--run"])
        command = run.call_args.args[0]
        self.assertEqual(command[:3], [sys.executable, "-m", "torch.distributed.run"])
        self.assertIn("--nproc_per_node=2", command)
        self.assertEqual(run.call_args.kwargs["env"]["CUDA_VISIBLE_DEVICES"], "0,1")

    def test_checkpoint_transfer_resumes_first_stage_then_initializes_later_stages(
        self,
    ):
        checkpoint = self.root / "old-checkpoint"
        checkpoint.mkdir()
        (checkpoint / "trainer_state.json").write_text(
            '{"global_step":100}', encoding="utf-8"
        )
        output = self.root / "new-run"

        def fake_train(options):
            dest = Path(options[options.index("--output") + 1]) / "checkpoint-575"
            dest.mkdir(parents=True)
            (dest / "adapter_model.safetensors").write_bytes(b"fake adapter")
            (dest / "adapter_config.json").write_text("{}", encoding="utf-8")

        with (
            patch(
                "training.qwen_curriculum.prepare",
                return_value={"training_started": False},
            ),
            patch("training.qwen_curriculum.run_sft", side_effect=fake_train) as run,
        ):
            curriculum_main(
                [
                    "--native",
                    "native",
                    "--gui",
                    "gui",
                    "--output",
                    str(output),
                    "--resume-first",
                    str(checkpoint),
                    "--run",
                ]
            )
        self.assertEqual(run.call_count, 3)
        first = run.call_args_list[0].args[0]
        self.assertEqual(first[first.index("--resume") + 1], str(checkpoint.resolve()))
        self.assertNotIn("--init-adapter", first)
        for call in run.call_args_list[1:]:
            self.assertIn("--init-adapter", call.args[0])
            self.assertNotIn("--resume", call.args[0])
        progress = json.loads((output / "curriculum.json").read_text(encoding="utf-8"))
        self.assertEqual(progress["status"], "complete")
        self.assertEqual(progress["resumed_from"], str(checkpoint.resolve()))

    def test_dry_curriculum_propagates_model_and_recipe_without_training(self):
        with (
            patch(
                "training.qwen_curriculum.prepare",
                return_value={"training_started": False},
            ) as prepare,
            patch("training.qwen_curriculum.run_sft") as run,
            redirect_stdout(io.StringIO()),
        ):
            curriculum_main(
                [
                    "--native",
                    "native",
                    "--gui",
                    "gui",
                    "--model-path",
                    "cached",
                    "--recipe",
                    "active.json",
                ]
            )
        run.assert_not_called()
        self.assertEqual(prepare.call_count, 3)
        for call in prepare.call_args_list:
            self.assertEqual(call.args[2], Path("active.json"))
            self.assertEqual(call.kwargs["model_path"], Path("cached"))


if __name__ == "__main__":
    unittest.main()
