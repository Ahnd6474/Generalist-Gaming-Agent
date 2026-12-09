"""SFT conversion invariants using verified synthetic fixtures, no model downloads."""

import gzip
import hashlib
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from PIL import Image

from training.qwen_data import (
    SOURCE,
    VALIDATION,
    convert,
    family,
    sha256,
    verify,
    write_json,
)
from training.qwen_sft import main as training_main
from training.qwen_sft import prepare


class QwenDataTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.data = self.root / "data"
        (self.data / "curated/miniwob/images").mkdir(parents=True)
        (self.data / "audit").mkdir()
        (self.root / "config").mkdir()
        write_json(
            self.root / "config/collection.lock.json", {"version": 1, "files": []}
        )
        write_json(
            self.data / "READY.json",
            {
                "status": "ready",
                "source_files": 1,
                "manifest_sha256": sha256(self.root / "config/collection.lock.json"),
            },
        )
        write_json(
            self.data / "audit/completion_summary.json",
            {"snapshot_audit_and_repairs_complete": True, "snapshot_files": 1},
        )
        (self.data / "curated/catalog.jsonl").write_text(
            json.dumps(
                {
                    "source": SOURCE,
                    "revision": "f" * 40,
                    "license": "mit",
                    "source_url": "https://example.org/fixture",
                }
            )
            + "\n"
        )
        self.images = {}
        for color in ("red", "blue", "green", "yellow", "purple"):
            path = self.data / "curated/miniwob/images" / (color + ".jpg")
            Image.new("RGB", (16, 16), color).save(path, "JPEG")
            self.images[color] = {
                "path": path.relative_to(self.data).as_posix(),
                "width": 16,
                "height": 16,
                "sha256": sha256(path),
            }
        self.records = []
        for group, colors in (
            ("alpha", ("red", "blue")),
            ("beta", ("red", "green")),
            ("gamma", ("yellow", "purple")),
        ):
            for step, color in enumerate(colors):
                self.records.append(
                    {
                        "episode_id": group,
                        "step": step,
                        "task": group,
                        "goal": "Click the target",
                        "image": self.images[color],
                        "action": {"tool": "click", "params": {"x": 1, "y": 2}},
                        "provenance": {
                            "split": "source_defined",
                            "success": "provider_reported",
                        },
                        "validation": VALIDATION,
                    }
                )
        self.seed = next(
            n
            for n in range(100)
            if min(
                ("alpha", "beta", "gamma"),
                key=lambda g: hashlib.sha256(f"{n}:{g}".encode()).hexdigest(),
            )
            == "alpha"
        )
        self.write_records()

    def write_records(self):
        path = self.data / "curated/miniwob/records.jsonl.gz"
        with gzip.open(path, "wt", encoding="utf-8") as stream:
            for row in self.records:
                stream.write(json.dumps(row) + "\n")
        digest = sha256(path)
        write_json(
            self.data / "curated/miniwob/validation.json",
            {"accepted_records": len(self.records), "record_sha256": digest},
        )
        write_json(
            self.data / "curated/verification.json",
            {
                "candidate_records_verified": len(self.records),
                "curated_record_sha256_verified": digest,
                "exact_duplicates_remaining": 0,
            },
        )

    def export(self):
        out = self.root / "output"
        report = convert(self.root, out, seed=self.seed)
        return out, report

    def test_verified_export_has_family_episode_and_image_isolation(self):
        out, report = self.export()
        self.assertEqual(report["splits"]["validation"]["records"], 2)
        self.assertEqual(report["splits"]["train"]["records"], 3)
        self.assertEqual(report["excluded"], {"exact_image_shared_with_heldout": 1})
        self.assertEqual(verify(out)["split_overlap"], 0)
        rows = [json.loads(s) for s in (out / "train.jsonl").read_text().splitlines()]
        for row in rows:
            self.assertEqual(row["messages"][1]["content"].count("<image>"), 1)
            self.assertEqual(
                set(json.loads(row["messages"][-1]["content"])), {"tool", "params"}
            )
            self.assertTrue(Path(row["images"][0]).is_file())
        origins = [
            json.loads(s)
            for s in (out / "train.provenance.jsonl").read_text().splitlines()
        ]
        self.assertTrue(all(r["source_split"] == "source_defined" for r in origins))
        self.assertTrue((out / "manifest.json").is_file())

    def test_variant_families_stay_together(self):
        self.assertEqual(family("click-tab-2-hard"), family("click-tab"))
        self.assertEqual(family("use-autocomplete-nodelay"), family("use-autocomplete"))
        self.assertEqual(family("click-button-sequence"), family("click-button"))

    def test_rejects_changed_candidate_or_image(self):
        path = self.data / "curated/miniwob/records.jsonl.gz"
        with path.open("ab") as stream:
            stream.write(b"changed")
        with self.assertRaisesRegex(ValueError, "candidate file changed"):
            self.export()
        self.write_records()
        image = self.data / self.images["red"]["path"]
        image.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "JPEG changed"):
            self.export()

    def test_upstream_evaluation_not_relabelled_as_train(self):
        self.records[-1]["provenance"]["split"] = "validation"
        self.write_records()
        _, report = self.export()
        self.assertEqual(report["excluded"]["upstream_evaluation_or_unknown_split"], 1)

    def test_export_images_are_independent_of_curated_originals(self):
        out, _ = self.export()
        original = self.data / self.images["blue"]["path"]
        before = sha256(original)
        image = next((out / "images").glob("*/*.jpg"))
        image.write_bytes(b"modified")
        with self.assertRaisesRegex(ValueError, "JPEG changed"):
            verify(out)
        self.assertEqual(sha256(original), before)

    def test_refuses_overwrite_and_export_file_corruption(self):
        out, _ = self.export()
        with self.assertRaises(FileExistsError):
            convert(self.root, out, seed=self.seed)
        (out / "train.jsonl").write_text("{}\n")
        with self.assertRaisesRegex(ValueError, "file hash mismatch"):
            verify(out)

    def test_path_escape_rejected(self):
        (self.root / "outside.jpg").write_bytes(
            (self.data / self.images["red"]["path"]).read_bytes()
        )
        self.records[0]["image"] = {**self.images["red"], "path": "../outside.jpg"}
        self.write_records()
        with self.assertRaisesRegex(ValueError, "escapes"):
            self.export()

    def test_invalid_action_rejected_before_publishing(self):
        self.records[0]["action"]["params"]["x"] = 16
        self.write_records()
        with self.assertRaises(ValueError):
            self.export()
        self.assertFalse((self.root / "output").exists())

    def test_single_family_cannot_create_leaky_split(self):
        self.records = self.records[:2]
        self.write_records()
        with self.assertRaisesRegex(ValueError, "two task families"):
            self.export()

    def test_model_recipe_uses_pinned_revision_and_explicit_validation(self):
        out, _ = self.export()
        plan = prepare(out, self.root / "run", ROOT / "config/qwen35_gui_lora.json")
        self.assertIn(str(out / "validation.jsonl"), plan["argv"])
        self.assertEqual(
            plan["argv"][plan["argv"].index("--model_revision") + 1],
            plan["model_revision"],
        )
        self.assertFalse(plan["training_started"])
        with (
            patch("training.qwen_sft.subprocess.run") as run,
            redirect_stdout(io.StringIO()),
        ):
            training_main(["--data", str(out), "--output", str(self.root / "run")])
        run.assert_not_called()

    def test_raw_sources_cannot_be_output(self):
        with self.assertRaisesRegex(ValueError, "overwrite source"):
            convert(self.root, self.data / "raw/new", seed=self.seed)


if __name__ == "__main__":
    unittest.main()
