import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import save_file

from training import ROOT
from training.grounded_policy import GroundedQwenPolicy
from training.joint_policy import parameter_digest
from training.main_action_data import main_request, red_targets
from training.point_head import (
    PointHead,
    apply_point,
    feature_request,
    pack_features,
    point_loss,
    pointer_slots,
    sanitize_action,
    state_digest,
)
from training.prepare_behavior_compat import observation


class PointHeadTests(unittest.TestCase):
    def test_coordinates_never_enter_feature_request(self):
        action = {
            "op": "act",
            "tool": "sequence",
            "params": {
                "steps": [
                    {"x": 1234, "y": 876, "buttons": ["left"], "duration_ms": 600},
                    {"keys": [], "buttons": [], "duration_ms": 0},
                ]
            },
        }
        request = {
            "messages": [
                {"role": "user", "content": [{"type": "text", "text": "public task"}]}
            ]
        }
        before = copy.deepcopy(action)
        result = feature_request(request, action, pointer_slots(action)[0])
        self.assertNotIn("1234", json.dumps(result))
        self.assertNotIn("876", json.dumps(result))
        self.assertEqual(action, before)
        self.assertEqual(len(request["messages"][0]["content"]), 1)

    def test_drag_sequence_and_zero_pixel_slots(self):
        action = {
            "op": "act",
            "tool": "drag",
            "params": {"x": 0, "y": 0, "x2": 1599, "y2": 899},
        }
        slots = pointer_slots(action)
        self.assertEqual(len(slots), 2)
        self.assertEqual(sanitize_action(action)["params"], {})
        result = apply_point(action, slots[0], [1, -0.2], (1600, 900))
        self.assertEqual((result["params"]["x"], result["params"]["y"]), (1599, 0))
        self.assertEqual((action["params"]["x"], action["params"]["y"]), (0, 0))
        with self.assertRaises(ValueError):
            apply_point(action, slots[0], [float("nan"), 0.2], (1600, 900))

    def test_malformed_model_actions_have_no_pointer_slots(self):
        for params in [None, [], "bad"]:
            self.assertEqual(
                pointer_slots({"op": "act", "tool": "click", "params": params}), []
            )
        self.assertEqual(
            pointer_slots(
                {"op": "act", "tool": "sequence", "params": {"steps": [None, 3]}}
            ),
            [],
        )
        self.assertEqual(
            pointer_slots(
                {"op": "act", "tool": "sequence", "params": {"steps": "bad"}}
            ),
            [],
        )

    def test_mse_gradient_and_unlabelled_mask(self):
        xy = torch.tensor([[0.2, 0.3], [0.7, 0.8]], requires_grad=True)
        probs = torch.tensor([[0.5, 0.5], [0.5, 0.5]], requires_grad=True)
        pos = torch.tensor([[[0.25, 0.25], [0.75, 0.75]], [[0.25, 0.25], [0.75, 0.75]]])
        loss, stats = point_loss(
            xy,
            probs,
            pos,
            torch.tensor([[0.8, 0.9], [1000.0, 1000.0]]),
            torch.tensor([True, False]),
            heatmap_weight=0,
        )
        loss.backward()
        self.assertTrue((xy.grad[0] < 0).all())
        self.assertEqual(float(xy.grad[1].abs().sum()), 0)
        self.assertAlmostEqual(stats["mse"], 0.36, places=5)

    def test_padding_cannot_be_the_target_patch(self):
        xy = torch.tensor([[0.1, 0.1]], requires_grad=True)
        probs = torch.tensor([[1.0, 0.0]], requires_grad=True)
        pos = torch.tensor([[[0.25, 0.25], [0.0, 0.0]]])
        loss, stats = point_loss(
            xy, probs, pos, torch.tensor([[0.01, 0.01]]), torch.tensor([True])
        )
        self.assertAlmostEqual(stats["heatmap_ce"], 0)
        self.assertTrue(torch.isfinite(loss))

    def test_spatial_head_learns_and_roundtrips(self):
        torch.manual_seed(7)
        torch.set_num_threads(2)
        head = PointHead(4, width=16)
        records = []
        pos = torch.tensor([[0.2, 0.2], [0.8, 0.2], [0.2, 0.8], [0.8, 0.8]])
        for i in range(4):
            records.append(
                {
                    "visual": torch.eye(4),
                    "query": torch.eye(4)[i],
                    "positions": pos,
                    "cell_size": torch.tensor([0.5, 0.5]),
                }
            )
        packed = pack_features(records, "cpu")
        targets = pos.clone()
        opt = torch.optim.AdamW(head.parameters(), lr=0.02)
        for _ in range(180):
            xy, p = head(*packed)
            loss, _ = point_loss(
                xy, p, packed[2], targets, torch.ones(4, dtype=torch.bool)
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
        xy, _ = head(*packed)
        self.assertLess(float(((xy - targets) ** 2).mean()), 0.003)
        with tempfile.TemporaryDirectory(dir=ROOT / ".tools") as folder:
            path = Path(folder) / "head.safetensors"
            save_file(head.state_dict(), path)
            from safetensors.torch import load_file

            restored = PointHead(4, width=16)
            restored.load_state_dict(load_file(path))
            self.assertEqual(state_digest(head), state_digest(restored))

    def test_checkpoint_is_bound_to_trunk_and_preprocessing(self):
        p = object.__new__(GroundedQwenPolicy)
        p.model = torch.nn.Linear(2, 2)
        p.point_head = PointHead(4, width=16)
        p.point_pixels = 262144
        p.stats = {"max_pixels": 65536}
        with tempfile.TemporaryDirectory(dir=ROOT / ".tools") as folder:
            path = Path(folder)
            save_file(p.point_head.state_dict(), path / "point_head.safetensors")
            meta = {
                "format": "gga-point-head-v1",
                "pixels": 262144,
                "language_pixels": 65536,
                "trunk_sha256": parameter_digest(p.model),
                "head_sha256": state_digest(p.point_head),
                "file_sha256": hashlib.sha256(
                    (path / "point_head.safetensors").read_bytes()
                ).hexdigest(),
                "trained": True,
                "updates": 100,
            }
            (path / "point_head.json").write_text(json.dumps(meta))
            p.load_head(path)
            self.assertTrue(p.point_trained)
            with torch.no_grad():
                p.model.weight.add_(1)
            with self.assertRaises(ValueError):
                p.load_head(path)

    def test_post_return_contract_contains_advice(self):
        from gga.protocol import tools

        obs = observation(
            b"jpeg",
            {
                "width": 640,
                "height": 640,
                "fps": 20,
                "grid_frames": 4,
                "watchdog_frames": 200,
                "max_keys": 8,
                "max_steps": 200,
                "remaining_s": 60,
                "description": "task",
                "controls": "Left-click the red target",
            },
        )
        req = main_request(obs, tools(640, 640), ("coach", "Aim and hold left mouse"))
        contracts = []
        for part in req["messages"][1]["content"]:
            if part.get("type") == "text":
                try:
                    contracts.append(json.loads(part["text"]))
                except ValueError:
                    pass
        main = next(x for x in contracts if x.get("active_agent") == "main")
        self.assertEqual(
            main["returned_results"][0]["result"]["summary"], "Aim and hold left mouse"
        )
        self.assertEqual(main["call_depth"], 1)
        self.assertEqual(req["metadata"]["agent_role"], "main")

    def test_public_pixel_teacher_boxes_are_native_python_values(self):
        import io

        from PIL import Image, ImageDraw

        image = Image.new("RGB", (640, 640), (20, 20, 20))
        ImageDraw.Draw(image).rectangle((300, 280, 340, 320), fill=(190, 30, 40))
        stream = io.BytesIO()
        image.save(stream, format="JPEG")
        targets = red_targets(stream.getvalue())
        self.assertTrue(targets)
        json.dumps(targets)


if __name__ == "__main__":
    unittest.main()
