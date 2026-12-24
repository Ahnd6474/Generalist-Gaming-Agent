import collections
import io
import random
import unittest

import torch
from PIL import Image, ImageDraw

from submission.visual_motor import PairMemory, moving_targets, pointer_guard
from training.point_head import boxed_point_loss
from training.success_sft_train import main_action_batch, replay_example


class RuntimeRepairTests(unittest.TestCase):
    def test_head_cannot_destroy_a_precise_start_coordinate(self):
        xy, reason = pointer_guard(
            (800, 625), (754, 539), confidence=0.99, size=(1600, 1000)
        )
        self.assertEqual(xy, (800, 625))
        self.assertEqual(reason, "large_displacement")
        xy, reason = pointer_guard(
            (800, 625), (803, 627), confidence=0.17, size=(1600, 1000)
        )
        self.assertEqual(xy, (800, 625))
        self.assertEqual(reason, "low_confidence")

    def test_head_only_refines_inside_same_object(self):
        xy, reason = pointer_guard(
            (100, 100),
            (105, 104),
            confidence=0.8,
            size=(800, 900),
            box=(90, 90, 110, 110),
        )
        self.assertEqual((xy, reason), ((105, 104), "accepted"))
        xy, reason = pointer_guard(
            (100, 100),
            (111, 104),
            confidence=0.8,
            size=(800, 900),
            box=(90, 90, 110, 110),
        )
        self.assertEqual((xy, reason), ((100, 100), "different_visual_object"))

    def test_color_target_is_detected_from_pixels(self):
        image = Image.new("RGB", (800, 900), "#e2e3ec")
        draw = ImageDraw.Draw(image)
        draw.ellipse((190, 390, 230, 430), fill="#ff4264")
        draw.ellipse((196, 396, 224, 424), fill="white")
        draw.ellipse((203, 403, 217, 417), fill="#ff4264")
        draw.rectangle((10, 5, 200, 30), fill="#ff4264")
        boxes = moving_targets(image)
        self.assertEqual(len(boxes), 1)
        self.assertLess(abs((boxes[0][0] + boxes[0][2]) / 2 - 210), 4)
        self.assertLess(abs((boxes[0][1] + boxes[0][3]) / 2 - 410), 4)

    def test_paddle_ball_is_separated_from_bricks_and_paddles(self):
        from submission.visual_motor import paddle_ball

        image = Image.new("RGB", (800, 900), "#dedee9")
        draw = ImageDraw.Draw(image)
        draw.rectangle((40, 440, 52, 530), fill="#44ccff")
        draw.rectangle((300, 300, 370, 322), fill="#ff4466")
        draw.ellipse((394, 544, 406, 556), fill="#88bbff")
        xy = paddle_ball(image)
        self.assertIsNotNone(xy)
        self.assertLess(abs(xy[0] - 400), 3)
        self.assertLess(abs(xy[1] - 550), 3)

    def test_memory_will_not_click_already_revealed_object(self):
        image = Image.new("RGB", (300, 100), "#dddddd")
        draw = ImageDraw.Draw(image)
        draw.rectangle((10, 10, 90, 90), fill="#cccccc")
        draw.ellipse((35, 35, 65, 65), fill="red")
        skill = PairMemory()
        skill.boxes = [(10, 10, 90, 90), (110, 10, 190, 90), (210, 10, 290, 90)]
        action = skill.choose(image, {"x": 50, "y": 50}, now=0)
        self.assertNotEqual(action.meta["object_index"], 0)
        self.assertEqual(skill.repeated, 1)

    def test_failed_pairs_are_inferred_from_public_disappearance(self):
        back = Image.new("RGB", (200, 100), "#dddddd")
        faces = back.copy()
        draw = ImageDraw.Draw(faces)
        draw.ellipse((30, 30, 70, 70), fill="red")
        draw.ellipse((130, 30, 170, 70), fill="blue")
        skill = PairMemory()
        skill.boxes = [(10, 10, 90, 90), (110, 10, 190, 90)]
        skill.observe(faces, now=0)
        skill.observe(back, now=0.8)
        self.assertIn(frozenset((0, 1)), skill.failed_pairs)
        self.assertFalse(skill.matched)

    def test_pointer_uses_next_normal_observation_without_an_extra_model_call(self):
        import copy
        import json

        from gga.protocol import tools

        from submission.llm_interface import LLMConfig
        from training.motor_agent import MotorDelegatingAgent
        from training.prepare_behavior_compat import observation

        class Backend:
            calls = 0

            def complete(self, request):
                self.calls += 1
                return {
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        "op": "act",
                                        "tool": "click",
                                        "params": {
                                            "x": 200,
                                            "y": 400,
                                            "button": "left",
                                        },
                                    }
                                )
                            }
                        }
                    ]
                }

        def picture(x, y):
            image = Image.new("RGB", (800, 900), "#e2e3ec")
            ImageDraw.Draw(image).ellipse(
                (x - 18, y - 18, x + 18, y + 18), fill="#ff4264"
            )
            b = io.BytesIO()
            image.save(b, format="JPEG")
            return b.getvalue()

        info = {
            "width": 800,
            "height": 900,
            "fps": 20,
            "grid_frames": 4,
            "watchdog_frames": 200,
            "max_keys": 8,
            "max_steps": 200,
            "remaining_s": 60,
            "description": "Click moving circular targets before they disappear.",
            "controls": "Click visible moving targets at their current coordinates.",
        }
        backend = Backend()
        agent = MotorDelegatingAgent(backend, LLMConfig(model="test"))
        obs = observation(picture(200, 400), info)
        # The helper defaults to frame4; this test's next normal grid point
        # is frame4, so the initial observation must precede it.
        obs.frame = 0
        obs.elapsed_s = 0.0
        first = agent.step(obs, tools(800, 900))
        self.assertEqual(first.tool, "skip")
        self.assertEqual(first.meta["source"], "planning_yield")
        current = copy.copy(obs)
        current.image = picture(550, 600)
        current.frame = 4
        current.elapsed_s = 0.2
        current.last_action = {"ok": True}
        second = agent.step(current, tools(800, 900))
        self.assertEqual(second.tool, "click")
        self.assertLess(abs(second.params["x"] - 550), 4)
        self.assertLess(abs(second.params["y"] - 600), 4)
        self.assertEqual(backend.calls, 1)
        self.assertEqual(second.meta["late_grounding"]["public_frame"], 4)

    def test_box_loss_pushes_outside_prediction_toward_small_target(self):
        xy = torch.tensor([[0.2, 0.2]], requires_grad=True)
        probabilities = torch.tensor([[0.5, 0.5]], requires_grad=True)
        pos = torch.tensor([[[0.25, 0.25], [0.75, 0.75]]])
        target = torch.tensor([[0.7, 0.7]])
        valid = torch.tensor([True])
        boxes = torch.tensor([[0.68, 0.68, 0.72, 0.72]])
        loss, metrics = boxed_point_loss(
            xy, probabilities, pos, target, valid, boxes, heatmap_weight=0
        )
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue((xy.grad < 0).all())
        self.assertGreater(metrics["box_loss"], 0)

    def test_three_main_slots_cover_all_twelve_games(self):
        games = [str(i) for i in range(12)]
        groups = {
            ("act", game): [
                {
                    "game": game,
                    "source": {"decision": 0},
                    "kind": "success_main_direct_start",
                }
            ]
            for game in games
        }
        selected = [
            r
            for step in range(120)
            for r in main_action_batch(
                groups, games, step, random.Random(step), count=3
            )
        ]
        self.assertEqual(
            set(collections.Counter(r["game"] for r in selected).values()), {30}
        )

    def test_two_replay_slots_reach_native_and_synthetic(self):
        rows = [{"game": "synthetic_ui", "kind": "button"} for _ in range(400)]
        rows += [
            {"game": "asteroid_capitalist", "kind": "native_start"},
            {"game": "asteroid_capitalist", "kind": "native_fire"},
        ]
        selected = [
            replay_example(rows, step * 2 + offset, random.Random(step))
            for step in range(6)
            for offset in range(2)
        ]
        self.assertEqual(
            {r["game"] for r in selected}, {"synthetic_ui", "asteroid_capitalist"}
        )


if __name__ == "__main__":
    unittest.main()
