import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "kaggle_sft", ROOT / "kaggle/train_sft.py"
)
sft = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sft)


class KaggleSFTTest(unittest.TestCase):
    def folder(self):
        value = tempfile.TemporaryDirectory(dir=ROOT / ".tools")
        self.addCleanup(value.cleanup)
        return Path(value.name)

    def dataset(self, root, change=None):
        row = {
            "id": "x",
            "split": "train",
            "native_event_verified": True,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "path": "image.png"},
                        {"type": "text", "text": "act"},
                    ],
                }
            ],
            "target": {"op": "act", "tool": "skip", "params": {}},
        }
        if change:
            change(row)
        (root / "image.png").write_bytes(b"pinned-image")
        (root / "train.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
        manifest = {
            "schema": "gga-rendered-sft-v1",
            "rows": 1,
            "files_sha256": {
                n: sft.sha(root / n) for n in ["image.png", "train.jsonl"]
            },
        }
        sft.write_json(root / "manifest.json", manifest)
        return row

    def writer(self, folder):
        (folder / "adapter").mkdir()
        for n in [
            "adapter/adapter_config.json",
            "adapter/adapter_model.safetensors",
            "old_round.safetensors",
            "training.pt",
        ]:
            (folder / n).write_bytes(b"test-only-checkpoint-content")

    def test_data_sha_and_image_path_are_enforced(self):
        root = self.folder()
        self.dataset(root)
        self.assertEqual(len(sft.load_data(root)[0]), 1)
        (root / "image.png").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "SHA"):
            sft.load_data(root)
        with self.assertRaises(ValueError):
            sft.inside(root, "../outside")

    def test_no_unverified_validation_or_leaked_assistant_targets(self):
        for change in [
            lambda r: r.update(split="validation"),
            lambda r: r.update(native_event_verified=False),
            lambda r: r["messages"].append({"role": "assistant", "content": "answer"}),
        ]:
            root = self.folder()
            self.dataset(root, change)
            with self.assertRaises(ValueError):
                sft.load_data(root)

    def test_sampler_replays_cursor_and_no_padding_or_rank_duplicates(self):
        batches = sft.epoch_batches(641, 32, 17, 2)
        flat = [i for batch in batches for rank in range(2) for i in batch[rank::2]]
        self.assertEqual(sorted(flat), list(range(641)))
        self.assertEqual(len(flat), len(set(flat)))
        self.assertEqual(batches[5:], sft.epoch_batches(641, 32, 17, 2)[5:])
        self.assertNotEqual(batches, sft.epoch_batches(641, 32, 17, 3))

    def test_checkpoint_publication_does_not_point_to_partial_and_detects_corruption(
        self,
    ):
        root = self.folder()
        first = sft.publish_checkpoint(root, 1, self.writer, {"epoch": 0, "batch": 1})
        self.assertEqual(
            sft.verify_checkpoint(first)["schema"], "gga-kaggle-checkpoint-v1"
        )

        def failing(folder):
            (folder / "training.pt").write_bytes(b"partial")
            raise OSError("simulated interruption")

        with self.assertRaises(OSError):
            sft.publish_checkpoint(root, 2, failing, {"epoch": 0, "batch": 2})
        self.assertEqual(
            json.loads((root / "latest.json").read_text())["checkpoint"], first.name
        )
        (first / "training.pt").write_bytes(b"truncated")
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            sft.verify_checkpoint(first)

    def test_keep_previous_checkpoint_and_resume_requires_real_weights(self):
        root = self.folder()
        for i in range(4):
            sft.publish_checkpoint(
                root, i, self.writer, {"epoch": 0, "batch": i}, keep=2
            )
        self.assertEqual(len([p for p in root.glob("checkpoint-*") if p.is_dir()]), 2)
        cfg = json.loads((ROOT / "config/kaggle_tower_sft.json").read_text())
        with self.assertRaises(FileNotFoundError):
            sft.validate_config(cfg)
        cfg.update(initialization="fresh")
        sft.validate_config(cfg)
        with self.assertRaises(FileNotFoundError):
            sft.reference_path(cfg)
        cfg.update(
            reference_base=True,
            reference_policy_version="base",
            reference_adapter_sha256=None,
        )
        self.assertIsNone(sft.reference_path(cfg))

    def test_reference71_file_identity_and_resume_identity(self):
        root = self.folder()
        (root / "adapter_config.json").write_text("{}")
        (root / "adapter_model.safetensors").write_bytes(b"frozen71")
        cfg = json.loads((ROOT / "config/kaggle_tower_sft.json").read_text())
        cfg.update(
            reference_checkpoint=str(root),
            reference_adapter_sha256=sft.sha(root / "adapter_model.safetensors"),
        )
        self.assertEqual(sft.reference_path(cfg), root.resolve())
        identity = sft.training_identity(cfg, "data1", 2, "bf16")
        self.assertNotEqual(identity, sft.training_identity(cfg, "data2", 2, "bf16"))
        self.assertNotEqual(identity, sft.training_identity(cfg, "data1", 1, "bf16"))
        (root / "adapter_model.safetensors").write_bytes(b"different")
        with self.assertRaisesRegex(ValueError, "reference"):
            sft.reference_path(cfg)

    def test_multimodal_encoding_appends_assistant_eos_and_never_truncates(self):
        import torch
        from PIL import Image

        root = self.folder()
        Image.new("RGB", (8, 8)).save(root / "image.png")
        captured = []

        class Tokenizer:
            unk_token_id = -1

            def convert_tokens_to_ids(self, text):
                return 99

            def encode(self, text, add_special_tokens=False):
                captured.append(json.loads(text))
                return [5, 6]

        class Processor:
            tokenizer = Tokenizer()

            def apply_chat_template(self, messages, **kwargs):
                captured.append(messages)
                self_test.assertFalse(kwargs["enable_thinking"])
                return {
                    "input_ids": torch.tensor([[1, 2, 3]]),
                    "attention_mask": torch.ones(1, 3, dtype=torch.long),
                }

        self_test = self
        row = {
            "id": "x",
            "role": "main",
            "messages": [
                {"role": "user", "content": [{"type": "image", "path": "image.png"}]}
            ],
            "target": {"op": "tool", "name": "hold_pointer"},
        }
        cfg = {"max_response_tokens": 128, "max_sequence_length": 6}
        values = sft.encode_rows([row], root, Processor(), cfg)
        self.assertEqual(values[0][1].tolist(), [5, 6, 99])
        self.assertEqual(captured[0][0]["content"][0]["image"].size, (8, 8))
        self.assertEqual(captured[1], row["target"])
        cfg["max_sequence_length"] = 5
        with self.assertRaisesRegex(ValueError, "no silent truncation"):
            sft.encode_rows([row], root, Processor(), cfg)

    def test_two_shard_token_normalization_matches_serial_gradient(self):
        import torch

        initial = torch.tensor([0.2, -0.1, 0.7], dtype=torch.float64)
        targets = [torch.tensor([0, 2]), torch.tensor([1]), torch.tensor([2, 0, 1])]

        def gradient(indices):
            logits = initial.clone().requires_grad_(True)
            loss = torch.tensor(0.0, dtype=torch.float64)
            for i in indices:
                tokens = targets[i]
                current = logits.log_softmax(-1).expand(len(tokens), -1)
                reference = (
                    torch.tensor([0.3, 0.2, -0.2], dtype=torch.float64)
                    .log_softmax(-1)
                    .expand_as(current)
                )
                old = initial.log_softmax(-1).expand_as(current)
                value, ce, kl, oldkl = sft.token_objective(
                    current, reference, old, tokens, 0.02
                )
                self.assertGreater(ce.item(), 0)
                self.assertGreaterEqual(kl.item(), 0)
                self.assertAlmostEqual(oldkl.item(), 0)
                loss = loss + value / 6
            return torch.autograd.grad(loss, logits)[0]

        torch.testing.assert_close(
            gradient([0, 1, 2]),
            gradient([0, 2]) + gradient([1]),
            rtol=1e-12,
            atol=1e-12,
        )

    def test_embedded_notebook_trainer_and_config_are_exact(self):
        path = ROOT / "kaggle/tower_sft_a6000.ipynb"
        if not path.exists():
            path = ROOT / "archive/2026-12-22/kaggle/tower_sft_a6000.ipynb"
        nb = json.loads(path.read_text(encoding="utf-8"))
        embedded = [
            "".join(c["source"])
            for c in nb["cells"]
            if c["cell_type"] == "code"
            and "".join(c["source"]).startswith("%%writefile")
        ]
        self.assertEqual(len(embedded), 1)
        self.assertEqual(
            embedded[0].split("\n", 1)[1],
            (ROOT / "kaggle/train_sft.py").read_text(encoding="utf-8"),
        )
        for cell in nb["cells"]:
            if cell["cell_type"] == "code":
                source = "".join(cell["source"])
                if source.startswith("%%writefile"):
                    source = source.split("\n", 1)[1]
                compile(source, "notebook cell", "exec")


if __name__ == "__main__":
    unittest.main()
