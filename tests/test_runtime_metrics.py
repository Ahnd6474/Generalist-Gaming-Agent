import json
import tempfile
import unittest
from pathlib import Path

from scripts.summarize_runtime_sft import behavior
from training import ROOT


class RuntimeMetricTests(unittest.TestCase):
    def case(self, fresh):
        observation = {"frame": 0, "info": {"fps": 20}}

        def transition(action, frame, execute):
            return {
                "action": action,
                "observation": {"frame": frame, "info": {"fps": 20}},
                "calls": [],
                "inference_s": 0.05,
                "invalid": False,
                "execution": {"ok": True, "run_frame": execute},
            }

        rows = [
            transition(
                {
                    "tool": "sequence",
                    "params": {"steps": [{"keys": ["Space"], "duration_ms": 1000}]},
                    "meta": {},
                },
                0,
                50,
            ),
            transition(
                {
                    "tool": "skip",
                    "params": {},
                    "meta": {
                        "source": "planning_yield",
                        "deferred_intent": {"tool": "click"},
                    },
                },
                0,
                50,
            ),
            transition(
                {
                    "tool": "click",
                    "params": {"x": 20, "y": 30},
                    "meta": {
                        "source": "late_grounded_skill",
                        "late_grounding": {"public_frame": 54},
                        **(
                            {"visual_skill": "fresh_visible_target"}
                            if fresh
                            else {
                                "guarded_coordinate_head": [
                                    {"reason": "large_displacement"}
                                ]
                            }
                        ),
                    },
                },
                54,
                55,
            ),
        ]
        del observation
        with tempfile.TemporaryDirectory(dir=ROOT / ".tools") as folder:
            root = Path(folder)
            (root / "general_target_v1-1").mkdir()
            (root / "general_target_v1-1/transitions.jsonl").write_text(
                "".join(json.dumps(r) + "\n" for r in rows)
            )
            return behavior(
                root, {"game": "general_target_v1", "seed": 1, "tokens": 0}, []
            )

    def test_rejected_head_does_not_claim_a_fresh_coordinate(self):
        value = self.case(False)
        self.assertAlmostEqual(value["median_pointer_image_age_s"], 2.75)
        self.assertEqual(value["raw_fallback_pointer_steps"], 1)
        self.assertEqual(value["fresh_pixel_pointer_steps"], 0)

    def test_pixel_relocalization_uses_the_current_image(self):
        value = self.case(True)
        self.assertAlmostEqual(value["median_pointer_image_age_s"], 0.05)
        self.assertEqual(value["fresh_pixel_pointer_steps"], 1)


if __name__ == "__main__":
    unittest.main()
