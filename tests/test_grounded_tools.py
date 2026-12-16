import importlib

importlib.import_module("training")

import copy
import io
import unittest
from unittest.mock import patch

from gga.protocol import tools
from PIL import Image, ImageDraw

from submission.grounded_tools import (
    GroundedToolbox,
    PaddleTracker,
    paddle_scene,
    reflected,
)
from submission.llm_interface import LLMConfig
from training.grounded_tool_agent import GroundedToolAgent
from training.object_tracking_data import choose
from training.prepare_behavior_compat import observation


def picture(ball=(220, 500), paddle=True, card=False, t=0.2, frame=4):
    image = Image.new("RGB", (800, 900), "#dedee9")
    draw = ImageDraw.Draw(image)
    if paddle:
        draw.rectangle((16, 258, 783, 737), fill="#d8d8e5", outline="#888899", width=2)
        draw.rectangle((40, 452, 50, 540), fill="#44ccff")
        draw.rectangle((746, 452, 756, 540), fill="#ff66cc")
    if ball is not None:
        x, y = ball
        draw.ellipse((x - 6, y - 6, x + 6, y + 6), fill="#88bbff")
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    info = {
        "width": 800,
        "height": 900,
        "fps": 20,
        "grid_frames": 4,
        "watchdog_frames": 200,
        "max_keys": 8,
        "max_steps": 200,
        "remaining_s": 60,
        "description": "Defend the left paddle against the right paddle.",
        "controls": "Enter starts. ArrowUp/ArrowDown move; pointer also positions your paddle.",
    }
    obs = observation(buf.getvalue(), info)
    obs.frame = frame
    obs.elapsed_s = t
    obs.last_action = {"ok": True}
    return obs


class Cards(GroundedToolbox):
    def __init__(self):
        super().__init__()
        self.pairs.boxes = [(10, 10, 90, 90), (110, 10, 190, 90), (210, 10, 290, 90)]

    def detect(self, obs):
        return [("card", list(b)) for b in self.pairs.boxes]


def cards(front=(), different=False, t=0.2, frame=4):
    image = Image.new("RGB", (800, 900), "#dddddd")
    draw = ImageDraw.Draw(image)
    for i in front:
        draw.ellipse(
            (30 + 100 * i, 30, 70 + 100 * i, 70),
            fill="blue" if different and i else "red",
        )
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    value = picture(None, False, t=t, frame=frame)
    value.image = buf.getvalue()
    value.info["description"] = "Match revealed card pairs."
    value.info["controls"] = "Click a face-down card."
    return value


class GroundedRuntimeTests(unittest.TestCase):
    def test_card_geometry_survives_detector_dropout_only_with_visible_borders(self):
        from submission.public_tools import PublicToolbox

        box = GroundedToolbox()
        obs = cards(())
        image = Image.new("RGB", (800, 900), "#dddddd")
        draw = ImageDraw.Draw(image)
        draw.rectangle((10, 10, 90, 90), outline="#222222", width=3)
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        obs.image = buf.getvalue()
        with patch.object(
            PublicToolbox, "detect", return_value=[("card", [10, 10, 90, 90])]
        ):
            self.assertEqual(len(box.detect(obs)), 1)
        with patch.object(PublicToolbox, "detect", return_value=[]):
            self.assertEqual(len(box.detect(obs)), 1)
            obs.image = cards(()).image
            self.assertEqual(box.detect(obs), [])

    def test_reflection_handles_multiple_visible_wall_bounces(self):
        self.assertEqual(reflected(15, 0, 10), 5)
        self.assertEqual(reflected(-5, 0, 10), 5)
        self.assertEqual(reflected(25, 0, 10), 5)

    def test_visible_card_is_not_selectable_and_ids_are_opaque(self):
        box = Cards()
        obs = cards((0,))
        box.observe(obs)
        selected = next(o for o in box.objects if o["cell"] == [0, 0])
        self.assertEqual(selected["state"], "revealed")
        self.assertFalse(selected["selectable"])
        self.assertTrue(all(o["id"].startswith("v_") for o in box.objects))
        result, physical = box.call(
            "object_action", {"object_id": selected["id"], "mode": "click"}, obs
        )
        self.assertIsNone(physical)
        self.assertEqual(result["status"], "object_not_actionable")

    def test_face_groups_only_come_from_visible_pixel_history(self):
        box = Cards()
        first = cards((0,))
        box.observe(first)
        first_group = next(o["face_group"] for o in box.objects if o["cell"] == [0, 0])
        box.observe(cards((1,), t=0.4, frame=8))
        hidden = next(o for o in box.objects if o["cell"] == [0, 0])
        opened = next(o for o in box.objects if o["cell"] == [0, 1])
        self.assertEqual(hidden["face_group"], first_group)
        self.assertEqual(hidden["face_group"], opened["face_group"])
        self.assertTrue(hidden["selectable"])

    def test_different_visible_faces_are_not_marked_as_matched(self):
        box = Cards()
        box.observe(cards((0, 1), different=True))
        box.observe(cards((0, 1), different=True, t=2, frame=40))
        self.assertFalse(any(o.get("state") == "matched" for o in box.objects))

    def test_matching_stable_visible_faces_are_marked(self):
        box = Cards()
        box.observe(cards((0, 1)))
        box.observe(cards((0, 1), t=2, frame=40))
        self.assertEqual(sum(o.get("state") == "matched" for o in box.objects), 2)

    def test_same_observation_second_read_yields_without_guessing_input(self):
        box = Cards()
        obs = cards()
        box.observe(obs)
        first, action = box.call("vision", {}, obs)
        self.assertIsNone(action)
        self.assertTrue(first["objects"])
        second, action = box.call("vision", {}, obs)
        self.assertEqual(second["status"], "already_inspected")
        self.assertEqual(action.tool, "skip")

    def test_requested_read_lease_refreshes_on_normal_observation_and_expires(self):
        box = Cards()
        first = cards()
        box.observe(first)
        box.call("vision", {}, first)
        later = cards((0,), t=0.4, frame=8)
        box.observe(later)
        self.assertEqual(box.auto_snapshot["frame"], 8)
        self.assertTrue(
            any(o.get("state") == "revealed" for o in box.auto_snapshot["objects"])
        )
        box.observe(cards(t=6, frame=120))
        self.assertIsNone(box.auto_snapshot)

    def test_duplicate_read_does_not_consume_a_third_model_call(self):
        class Backend:
            def __init__(self):
                self.n = 0

            def complete(self, request):
                self.n += 1
                if self.n > 2:
                    raise AssertionError("unexpected third model call")
                return {
                    "choices": [
                        {
                            "message": {
                                "content": '{"op":"tool","name":"vision","args":{}}'
                            }
                        }
                    ]
                }

        backend = Backend()
        agent = GroundedToolAgent(backend, LLMConfig(model="test"))
        value = agent.step(cards(), tools(800, 900))
        self.assertEqual(value.meta["source"], "host_tool_duplicate_read_yield")
        self.assertEqual(backend.n, 2)

    def test_order_and_ids_do_not_change_public_goal_selection(self):
        objects = [
            {"kind": "card", "id": "x", "selectable": False, "cell": [0, 0]},
            {"kind": "card", "id": "a", "selectable": True, "cell": [0, 1]},
            {"kind": "card", "id": "b", "selectable": True, "cell": [1, 0]},
        ]
        self.assertEqual(choose(objects, "upper_left")["id"], "a")
        transformed = [{**o, "id": "renamed_" + o["id"]} for o in reversed(objects)]
        self.assertEqual(choose(transformed, "upper_left")["id"], "renamed_a")

    def test_tracker_uses_public_velocity_and_controlled_paddle_axis(self):
        first = picture(ball=(220, 500), t=1, frame=20)
        second = picture(ball=(180, 480), t=1.6, frame=32)
        tracker = PaddleTracker()
        a, _ = tracker.act(first, 5000)
        b, _ = tracker.act(second)
        self.assertEqual(a.tool, "move")
        self.assertEqual(b.meta["tracking"]["axis"], "vertical")
        self.assertIsNotNone(b.meta["tracking"]["velocity"])
        self.assertTrue(b.meta["tracking"]["prediction"])
        self.assertLess(abs(b.params["x"] - 45), 5)
        self.assertNotEqual(b.params["x"], 180)

    def test_tracker_clears_existing_held_inputs_but_never_infers_start(self):
        value = picture()
        value.held["keys"] = ["ArrowDown"]
        action, _ = PaddleTracker().act(value, 5000)
        self.assertEqual(action.tool, "sequence")
        self.assertEqual(action.params["steps"][0]["keys"], [])
        self.assertEqual(action.params["steps"][0]["buttons"], [])

    def test_tracker_returns_on_expiry_or_lost_objects(self):
        value = picture()
        tracker = PaddleTracker()
        tracker.act(value, 500)
        later = copy.copy(value)
        later.elapsed_s = 1
        later.frame = 20
        action, result = tracker.act(later)
        self.assertIsNone(action)
        self.assertEqual(result["status"], "lease_complete")
        tracker = PaddleTracker()
        for i in range(3):
            lost = picture(None, t=0.2 + i * 0.2, frame=4 + i * 4)
            action, result = tracker.act(lost, 5000 if i == 0 else None)
        self.assertIsNone(action)
        self.assertEqual(result["status"], "lost_visible_ball_or_paddle")

    def test_tracking_requires_public_paddle_pointer_capability(self):
        value = picture()
        value.info["description"] = "A keyboard maze."
        value.info["controls"] = "Arrow keys move."
        self.assertIsNone(paddle_scene(value))


if __name__ == "__main__":
    unittest.main()
