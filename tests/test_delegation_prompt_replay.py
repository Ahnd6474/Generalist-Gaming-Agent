"""Regression tests for exact recorded prompt reconstruction."""

import base64
import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "generalist-gaming-agent")]
from scripts.eval_delegation_prompt import panel, reconstruct, upgrade
from training.graph_workflow import sft_request


class ReplayTests(unittest.TestCase):
    def request(self):
        return {
            "messages": [
                {
                    "role": "system",
                    "content": 'Old prompt\nAllowed callees: ["coach"].\nAvailable GAME tools:\n[]',
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": json.dumps(
                                {
                                    "game": {
                                        "description": "한글\ncontrols",
                                        "width": 640,
                                        "height": 640,
                                    }
                                }
                            ),
                        },
                        {"type": "text", "text": "Screenshot at game time 4.000s"},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": "data:image/jpeg;base64,"
                                + base64.b64encode(b"image-bytes").decode()
                            },
                        },
                        {
                            "type": "text",
                            "text": json.dumps(
                                {
                                    "active_agent": "main",
                                    "returned_results": [
                                        {
                                            "agent": "coach",
                                            "result": {"summary": "move"},
                                        }
                                    ],
                                }
                            ),
                        },
                    ],
                },
            ]
        }

    def test_save_load_roundtrip_preserves_every_text_image_boundary(self):
        original = self.request()
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            call = {**sft_request(folder, original), "role": "main"}
            reconstructed = reconstruct(folder, call)
        self.assertEqual(reconstructed["messages"], original["messages"])

    def test_upgrade_changes_role_prompt_without_changing_public_observation(self):
        original = self.request()
        original["metadata"] = {"agent_role": "main"}
        before = copy.deepcopy(original)
        new, _, _ = upgrade(original, {"frame_id": 1, "parent_id": None})
        self.assertEqual(original, before)
        self.assertEqual(
            new["messages"][1]["content"][:-1], original["messages"][1]["content"][:-1]
        )
        self.assertNotIn('"op":"return"', new["messages"][0]["content"])
        contract = json.loads(new["messages"][1]["content"][-1]["text"])
        self.assertEqual(contract["allowed_operations"], ["act", "call"])
        self.assertIsNone(contract["parent_frame_id"])
        self.assertTrue(contract["returned_results"])

    def test_unrelated_malformed_historical_response_does_not_abort_panel(self):
        def call(sid, text):
            messages = self.request()["messages"]
            messages[1]["content"] = chr(10).join(
                item["text"] if item["type"] == "text" else "<image>"
                for item in messages[1]["content"]
            )
            return {
                "role": "main",
                "sample_id": sid,
                "response": {
                    "choices": [{"finish_reason": "stop", "message": {"content": text}}]
                },
                "messages": messages,
            }

        transition = {
            "step": 0,
            "trace": {
                "status": "fallback",
                "events": [
                    {"sample_id": 1, "frame_id": 1, "parent_id": None},
                    {"sample_id": 2, "frame_id": 1, "parent_id": None},
                ],
            },
            "calls": [call(1, '{"op":broken'), call(2, '{"op":"return","result":{}}')],
        }
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td) / "train-00000-off_line-1"
            folder.mkdir()
            (folder / "transitions.jsonl").write_text(json.dumps(transition) + "\n")
            cases = panel(Path(td))
        self.assertEqual(len(cases), 1)
        self.assertEqual(cases[0]["category"], "historical_main_return")


if __name__ == "__main__":
    unittest.main()
