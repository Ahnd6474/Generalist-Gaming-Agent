import collections
import hashlib
import io
import pathlib
import pickle
import sys
import tempfile
import unittest
import zipfile
from unittest import mock

R = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R))
from PIL import Image

from training import full_corpus as fc


class FullCorpusTests(unittest.TestCase):
    def test_original_validation_never_trains(self):
        e = {
            "path": "x.parquet",
            "source": "asgaardlab/GameplayCaptions",
            "split": "validation",
            "status": "pass",
            "purpose": "game_screenshot_caption_perception",
        }
        self.assertEqual(fc.select_kind(e), (None, "original_evaluation_only"))

    def test_coinrun_is_inverse_adapter(self):
        e = {
            "path": "train/x.array_record",
            "source": "p-doom/coinrun-dataset",
            "split": "train",
            "status": "pass",
            "purpose": "random_policy_frame_action_dynamics",
        }
        self.assertEqual(fc.select_kind(e), ("coinrun", None))

    def test_jat_uses_every_episode_step_and_no_file_budget(self):
        class Guard:
            split = "train"
            root = R

            def verify(self, e):
                return pathlib.Path("unused"), (set(), [], {})

        e = {"kind": "jat", "assigned_split": "train"}
        with mock.patch.object(fc.native, "iter_jat", return_value=iter([])) as it:
            self.assertEqual(list(fc.file_rows(e, Guard())), [])
            args = it.call_args.args
            self.assertEqual(args[3]["steps_per_episode"], sys.maxsize)
            self.assertEqual(args[-1], sys.maxsize)

    def test_coinrun_more_than_old_sixteen_and_no_boundary_pair(self):
        fc.native.setup_imports(R)
        n = 25
        chunk = {
            "sequence_length": n,
            "raw_video": bytes(n * 64 * 64 * 3),
            "actions": [0] * n,
        }
        e = {
            "source": "p-doom/coinrun-dataset",
            "path": "x",
            "sha256": "a",
            "revision": "r",
            "split": "train",
            "license": "cc0-1.0",
        }
        with mock.patch(
            "arrayrecord_portable.records", return_value=[pickle.dumps(chunk)]
        ):
            rows = list(fc.all_coinrun(pathlib.Path("unused"), e, (set(), [], {})))
        self.assertEqual(len(rows), 23)
        self.assertEqual(rows[-1][-1]["step"], 22)
        self.assertTrue(all(x[-1]["stage"] == "inverse" for x in rows))

    def test_walkthrough_actual_answer_fields(self):
        x = {
            "questions": [
                {
                    "question": "What?",
                    "options": ["a", "b"],
                    "answer_option": "b",
                    "short_answer": "explanation",
                }
            ]
        }
        self.assertEqual(list(fc.walk_qas(x)), [("What?", "b")])

    def test_long_code_response_coverage_is_exact(self):
        answer = "abc\n" * 2500
        rows = list(fc.chunk_response(fc.simple_messages("s", "u", answer)))
        self.assertGreater(len(rows), 1)
        self.assertEqual("".join(x[-1]["content"] for x in rows), answer)

    def test_reserved_pixel_rejected(self):
        g = fc.Guard.__new__(fc.Guard)
        g.split = "train"
        g.excluded = collections.Counter()
        g.symbolic = set()
        image = Image.new("RGB", (4, 4))
        b = io.BytesIO()
        image.save(b, format="PNG")
        g.image_hashes = {hashlib.sha256(b.getvalue()).hexdigest()}
        self.assertIsNone(g.row(fc.simple_messages("s", "u", "a"), [image]))
        self.assertEqual(g.excluded["frozen_validation_image_overlap"], 1)

    def test_archive_text_is_read_without_execution_or_extraction(self):
        class Guard:
            split = "train"

            def __init__(self):
                self.excluded = collections.Counter()

            def row(self, messages):
                return {"messages": messages}

        with tempfile.TemporaryDirectory(dir=R / ".tools") as td:
            p = pathlib.Path(td) / "source.zip"
            with zipfile.ZipFile(p, "w") as z:
                z.writestr(
                    "../../never_execute.py", 'raise RuntimeError("never execute")'
                )
                z.writestr("node_modules/lib.js", "vendor")
            rows = list(
                fc.code_rows(
                    p, {"assigned_split": "train", "source": "sample/game"}, Guard()
                )
            )
            self.assertEqual(len(rows), 1)
            self.assertIn("raise RuntimeError", rows[0]["messages"][-1]["content"])
            self.assertFalse((R / "never_execute.py").exists())

    def test_text_image_video_types_and_existing_values(self):
        import torch

        from training.qwen_compat import add_mm_token_types

        row = {"input_ids": torch.tensor([[7, 248056, 248057]])}
        self.assertEqual(
            add_mm_token_types(row)["mm_token_type_ids"].tolist(), [[0, 1, 2]]
        )
        previous = row["mm_token_type_ids"]
        self.assertIs(add_mm_token_types(row)["mm_token_type_ids"], previous)

    def test_ragged_mm_types_follow_padded_batch_tokens(self):
        import torch

        from training.qwen_compat import add_mm_token_types

        row = {
            "input_ids": torch.tensor([[0, 7, 248056, 8], [7, 248057, 9, 10]]),
            "mm_token_type_ids": [[0, 1, 0], [0, 2, 0, 0]],
        }
        self.assertEqual(
            add_mm_token_types(row)["mm_token_type_ids"].tolist(),
            [[0, 0, 1, 0], [0, 2, 0, 0]],
        )

    def test_long_text_conversion_preserves_entire_transcript(self):
        messages = fc.simple_messages(
            "s", "<image>" + ("long context " * 2000), "original action"
        )
        rows = list(fc.chunk_response(messages))
        text = "".join(x[-1]["content"] for x in rows)
        import json

        self.assertEqual(json.loads(text), messages)
        self.assertTrue(all("<image>" not in x[-1]["content"] for x in rows))


if __name__ == "__main__":
    unittest.main()
