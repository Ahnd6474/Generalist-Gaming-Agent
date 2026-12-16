import importlib

importlib.import_module("training")

import collections
import hashlib
import json
import pathlib
import random
import tempfile
import unittest

from training import ROOT
from training.fast_grounded_policy import FastGroundedPolicy
from training.frozen_grounding_policy import FrozenGroundingPolicy
from training.tool_frozen_policy import FastFrozenToolPolicy, ToolFrozenGroundingPolicy
from training.tool_sft_train import CALLS, RECOVERY, RESUMES, batch, equal, load_data


class ToolSFTTests(unittest.TestCase):
    def fixture(self, folder, conflicting=False, overlap=False):
        values = {}
        for split in ["train", "validation"]:
            image = "same.jpg" if overlap else split + ".jpg"
            (folder / image).write_bytes(split.encode())
            row = {
                "id": split,
                "game": "general_target_v1",
                "messages": [{"role": "user", "content": "public"}],
                "images": [image],
                "target": {"op": "act", "tool": "skip", "params": {}},
            }
            rows = [row]
            if conflicting and split == "train":
                rows.append(
                    {
                        **row,
                        "id": "conflict",
                        "target": {"op": "tool", "name": "vision", "args": {}},
                    }
                )
            path = folder / (split + ".jsonl")
            path.write_text("".join(json.dumps(r) + "\n" for r in rows))
            values[split] = rows
        files = {
            str(p.relative_to(folder)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in folder.iterdir()
        }
        (folder / "manifest.json").write_text(
            json.dumps({"status": "ready", "files_sha256": files})
        )
        return values

    def test_conflicting_tool_and_direct_action_labels_are_rejected(self):
        with tempfile.TemporaryDirectory(dir=ROOT / ".tools") as tmp:
            folder = pathlib.Path(tmp)
            self.fixture(folder, conflicting=True)
            with self.assertRaisesRegex(ValueError, "ambiguous"):
                load_data(folder)

    def test_train_validation_image_overlap_is_rejected(self):
        with tempfile.TemporaryDirectory(dir=ROOT / ".tools") as tmp:
            folder = pathlib.Path(tmp)
            self.fixture(folder, overlap=True)
            with self.assertRaisesRegex(ValueError, "overlap"):
                load_data(folder)

    def test_changed_training_file_is_rejected(self):
        with tempfile.TemporaryDirectory(dir=ROOT / ".tools") as tmp:
            folder = pathlib.Path(tmp)
            self.fixture(folder)
            (folder / "train.jsonl").write_text("changed")
            with self.assertRaisesRegex(ValueError, "changed"):
                load_data(folder)

    def test_sampler_covers_tools_and_native_official_replay(self):
        kinds = CALLS + RESUMES + RECOVERY + ["direct_no_tool"]
        tool = [
            {"id": k, "kind": k, "role": "main", "game": "a", "target": {"op": "act"}}
            for k in kinds
        ]
        old = [
            {
                "id": r,
                "kind": "old",
                "role": r,
                "game": "a",
                "target": {"op": "act" if r == "main" else "return"},
            }
            for r in ["main", "skill", "perceive", "coach", "critic"]
        ]
        prior = [
            {"id": g, "kind": g, "game": g, "role": "main"}
            for g in ["synthetic_ui", "asteroid_capitalist", "off_line", "blarglike"]
        ]
        result = [
            (group, row)
            for step in range(96)
            for group, row in batch(tool, old, prior, step, random.Random(step))
        ]
        self.assertEqual(len(result), 768)
        calls = collections.Counter(r["kind"] for group, r in result if group == "tool")
        self.assertEqual({calls[k] for k in CALLS}, {32})
        self.assertEqual({calls[k] for k in RECOVERY}, {32})
        self.assertEqual(calls["direct_no_tool"], 96)
        self.assertEqual(
            {r["game"] for g, r in result if g == "prior"}, {r["game"] for r in prior}
        )

    def test_fast_decoder_and_frozen_features_are_both_used(self):
        self.assertIs(FastFrozenToolPolicy.complete, FastGroundedPolicy.complete)
        self.assertIs(FastFrozenToolPolicy.features, FrozenGroundingPolicy.features)
        self.assertIs(
            ToolFrozenGroundingPolicy.log_distribution,
            FrozenGroundingPolicy.log_distribution,
        )
        self.assertEqual(ToolFrozenGroundingPolicy.grounding_name, "grounding1080")

    def test_runtime_tool_alias_is_scored_semantically(self):
        self.assertTrue(
            equal(
                {"op": "act", "tool": "vision", "params": {}},
                {"op": "tool", "name": "vision", "args": {}},
            )
        )
        self.assertFalse(
            equal(
                {"op": "tool", "name": "effect", "args": {}},
                {"op": "tool", "name": "vision", "args": {}},
            )
        )


if __name__ == "__main__":
    unittest.main()
