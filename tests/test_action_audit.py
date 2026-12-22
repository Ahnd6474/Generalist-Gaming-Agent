import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "kaggle"))
from action_audit import analyze, classify_step, summarize, write_report


class ActionAuditTest(unittest.TestCase):
    def row(self, source="", *, choice=None, status="complete", tool="skip"):
        row = {
            "action": {"tool": tool, "params": {}, "meta": {"source": source}},
            "trace": {"status": status, "events": []},
            "execution": {"ok": True},
        }
        if choice is not None:
            row["calls"] = [
                {
                    "response": {
                        "choices": [
                            {
                                "finish_reason": "stop",
                                "message": {"content": json.dumps(choice)},
                            }
                        ]
                    }
                }
            ]
        return row

    def test_physical_skip_is_attributed_by_evidence_not_format_validity(self):
        self.assertEqual(classify_step(self.row())["category"], "unknown")
        self.assertEqual(
            classify_step(self.row(choice={"op": "tool", "name": "skip", "args": {}}))[
                "category"
            ],
            "model_skip",
        )
        self.assertEqual(
            classify_step(self.row(choice={"op": "act", "tool": "skip", "params": {}}))[
                "category"
            ],
            "model_skip",
        )

    def test_host_sources_override_a_model_reply_when_runtime_replaces_the_input(self):
        intended = {"op": "act", "tool": "click", "params": {"x": 10, "y": 20}}
        expected = {
            "planning_yield": "pointer_refresh",
            "host_tool_duplicate_read_yield": "repeated_inspection",
            "host_tool_wait": "tool_wait",
            "host_tool_track_wait": "tool_wait",
            "host_tool_maze_wait": "tool_wait",
            "host_tool_track_yield": "tool_handoff",
            "host_tool_object_yield": "tool_handoff",
            "host_tool_object_lost": "grounding_refused",
        }
        for source, category in expected.items():
            with self.subTest(source=source):
                self.assertEqual(
                    classify_step(self.row(source, choice=intended))["category"],
                    category,
                )
        row = self.row("public_pixel_skill")
        row["action"]["meta"]["visual_skill"] = "wait_for_visible_target"
        self.assertEqual(classify_step(row)["category"], "visual_wait")

    def test_truncation_is_not_classified_as_a_valid_model_skip(self):
        row = self.row(choice={"op": "act", "tool": "skip"}, status="fallback")
        row["calls"][0]["response"]["choices"][0]["finish_reason"] = "length"
        row["trace"]["error"] = "model response was truncated or refused"
        self.assertEqual(classify_step(row)["category"], "runtime_fallback")
        row["calls"][0]["response"]["choices"][0]["message"]["content"] = (
            '{"game":{"description":"copied observation'
        )
        stats = summarize([row])
        self.assertEqual(stats["observation_echo_calls"], 1)
        self.assertEqual(stats["truncated_calls"], 1)
        row["execution"] = {"ok": False, "error": "episode-ended-before-execution"}
        self.assertEqual(classify_step(row)["category"], "unexecuted")

    def test_auto_running_is_not_counted_as_an_observed_start_transition(self):
        auto = self.row()
        auto.update(
            reading_before={"state": "playing"}, reading_after={"state": "playing"}
        )
        stats = summarize([auto])
        self.assertTrue(stats["already_playing_initially"])
        self.assertFalse(stats["observed_menu_exit"])
        start = self.row(tool="press_key")
        start.update(
            reading_before={"state": "menu"},
            reading_after={"state": "playing"},
            elapsed_s=2.5,
        )
        stats = summarize([start])
        self.assertTrue(stats["observed_menu_exit"])
        self.assertEqual(stats["first_accepted_non_skip_s"], 2.5)

    def test_read_only_analysis_keeps_trace_unchanged_and_has_clear_examples(self):
        with tempfile.TemporaryDirectory(dir=ROOT / ".tools") as temp:
            root = Path(temp)
            folder = root / "rank-0/sft-eval-pong-7"
            folder.mkdir(parents=True)
            (folder / "episode.json").write_text(
                json.dumps({"status": "complete", "game": "pong", "seed": 7})
            )
            rows = [
                self.row("host_tool_duplicate_read_yield"),
                self.row(choice={"op": "tool", "name": "skip", "args": {}}),
            ]
            path = folder / "transitions.jsonl"
            path.write_text("\n".join(json.dumps(r) for r in rows))
            before = hashlib.sha256(path.read_bytes()).hexdigest()
            result = analyze(root, phase="sft-eval")
            self.assertEqual(
                result["skip_categories"], {"model_skip": 1, "repeated_inspection": 1}
            )
            self.assertEqual(result["episodes_count"], 1)
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), before)
            report = write_report(root / "audit", result)
            self.assertIn("pong", report.read_text(encoding="utf-8"))
            with self.assertRaises(FileNotFoundError):
                analyze(root, phase="after")
