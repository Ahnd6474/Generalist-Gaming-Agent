import importlib

importlib.import_module("training")

import copy
import io
import json
import unittest

from gga.protocol import Action, tools
from PIL import Image, ImageDraw

import training  # noqa: F401
from submission.llm_interface import LLMConfig
from submission.public_tools import PublicToolbox
from training.prepare_behavior_compat import observation
from training.tool_agent import ToolDelegatingAgent


def obs(x=200, y=400, elapsed=0, frame=0, blank=False):
    image = Image.new("RGB", (800, 900), "#e2e3ec")
    if not blank:
        ImageDraw.Draw(image).ellipse((x - 18, y - 18, x + 18, y + 18), fill="#ff4264")
    buf = io.BytesIO()
    image.save(buf, format="JPEG")
    info = {
        "width": 800,
        "height": 900,
        "fps": 20,
        "grid_frames": 4,
        "watchdog_frames": 200,
        "max_keys": 8,
        "max_steps": 200,
        "remaining_s": 60,
        "description": "Click moving circular targets.",
        "controls": "Click moving targets. ArrowLeft/ArrowRight move. Hold Space to fire.",
    }
    value = observation(buf.getvalue(), info)
    value.elapsed_s, value.frame = elapsed, frame
    if frame:
        value.last_action = {"ok": True}
    return value


class Backend:
    def __init__(self, values):
        self.values = iter(values)
        self.requests = []

    def complete(self, request):
        self.requests.append(copy.deepcopy(request))
        return {"choices": [{"message": {"content": json.dumps(next(self.values))}}]}


class PublicToolTests(unittest.TestCase):
    def test_vision_public_pixels_and_short_gap_association(self):
        box = PublicToolbox()
        first = obs()
        box.observe(first)
        a, _ = box.call("vision", {}, first)
        target = next(x for x in a["objects"] if x["kind"] == "target")
        current = obs(210, 410, 0.2, 4)
        box.observe(current)
        b = next(x for x in box.objects if x["id"] == target["id"])
        self.assertLess(abs(b["center"][0] - 210), 3)

    def test_dynamic_track_expires_across_slow_model_call(self):
        box = PublicToolbox()
        first = obs()
        box.observe(first)
        identifier = box.objects[0]["id"]
        box.call("object_action", {"object_id": identifier}, first)
        current = obs(200, 400, 3, 60)
        box.observe(current)
        action, result = box.service(current)
        self.assertEqual(action.tool, "skip")
        self.assertEqual(result["result"]["status"], "lost_no_action")

    def test_object_action_uses_next_observation_not_saved_coordinate(self):
        box = PublicToolbox()
        first = obs()
        box.observe(first)
        identifier = box.objects[0]["id"]
        _, request = box.call("object_action", {"object_id": identifier}, first)
        self.assertEqual(request.tool, "skip")
        current = obs(220, 410, 0.2, 4)
        box.observe(current)
        action, result = box.service(current)
        self.assertEqual(action.tool, "click")
        self.assertLess(abs(action.params["x"] - 220), 3)
        self.assertEqual(result["result"]["frame"], 4)

    def test_input_program_rejects_undocumented_or_unbounded_input(self):
        box = PublicToolbox()
        first = obs()
        for args in [
            {"keys": ["z"]},
            {"keys": ["Space"], "duration_ms": 1501},
            {"keys": ["Space"], "duration_ms": True},
            {"keys": [], "buttons": []},
            {"keys": ["Space"], "bogus": 1},
        ]:
            with self.assertRaises(ValueError):
                box.call("input_program", args, first)
        result, action = box.call(
            "input_program", {"keys": ["Space"], "duration_ms": 500}, first
        )
        self.assertEqual(result["duration_ms"], 500)
        self.assertEqual(action.params["steps"][0]["duration_ms"], 500)

    def test_wait_uses_bounded_normal_observations(self):
        box = PublicToolbox()
        first = obs()
        box.observe(first)
        box.call("wait_change", {"timeout_ms": 300}, first)
        current = obs(elapsed=0.2, frame=4)
        box.observe(current)
        action, result = box.service(current)
        self.assertEqual(action.tool, "skip")
        self.assertIsNone(result)
        current = obs(elapsed=0.4, frame=8)
        box.observe(current)
        action, result = box.service(current)
        self.assertIsNone(action)
        self.assertEqual(result["result"]["status"], "timeout")
        self.assertIsNone(box.wait)

    def test_notes_bounded_and_unverified(self):
        box = PublicToolbox()
        for n in range(14):
            box.call("notes", {"key": str(n), "value": "observed"}, obs())
        self.assertEqual(len(box.notes), 12)
        result, _ = box.call("notes", {"key": "13"}, obs())
        self.assertEqual(result["source"], "agent_written_unverified")
        self.assertEqual(result["value"], "observed")
        with self.assertRaises(ValueError):
            box.call("notes", {"key": "x", "value": "a" * 301}, obs())

    def test_effect_reports_change_without_claiming_success(self):
        box = PublicToolbox()
        first = obs()
        box.observe(first)
        for n in range(3):
            box.record_action(
                Action("click", {"x": 200 + n, "y": 400, "button": "left"}, {}), first
            )
        box.observe(obs(elapsed=0.2, frame=4))
        result, _ = box.call("effect", {}, box.observation)
        self.assertEqual(result["same_action_count"], 3)
        self.assertTrue(result["warning"])
        self.assertNotIn("success", result)
        self.assertEqual(result["screen_change"], 0)

    def test_main_read_tool_returns_and_then_physical_action(self):
        backend = Backend(
            [
                {"op": "tool", "name": "effect", "args": {}},
                {"op": "act", "tool": "press_key", "params": {"key": "Space"}},
            ]
        )
        agent = ToolDelegatingAgent(backend, LLMConfig(model="test"))
        action = agent.step(obs(), tools(800, 900))
        self.assertEqual(action.tool, "press_key")
        self.assertEqual(len(backend.requests), 2)
        self.assertEqual(agent.last_trace["events"][0]["tool_call"]["name"], "effect")
        self.assertIn("host_tool", json.dumps(backend.requests[1]))
        self.assertIn(
            "HOST TOOL EXTENSION", backend.requests[0]["messages"][0]["content"]
        )

    def test_tool_input_is_not_silently_extended(self):
        backend = Backend(
            [
                {
                    "op": "tool",
                    "name": "input_program",
                    "args": {"keys": ["Space"], "duration_ms": 500},
                }
            ]
        )
        agent = ToolDelegatingAgent(backend, LLMConfig(model="test"))
        action = agent.step(obs(), tools(800, 900))
        self.assertEqual(action.params["steps"][0]["duration_ms"], 500)

    def test_tool_error_can_be_repaired_by_main(self):
        backend = Backend(
            [
                {"op": "tool", "name": "input_program", "args": {"keys": ["z"]}},
                {"op": "act", "tool": "skip", "params": {}},
            ]
        )
        agent = ToolDelegatingAgent(backend, LLMConfig(model="test"))
        action = agent.step(obs(), tools(800, 900))
        self.assertEqual(action.tool, "skip")
        self.assertEqual(agent.last_trace["status"], "complete")
        self.assertIn("tool_error", json.dumps(backend.requests[1]))

    def test_child_and_main_share_explicit_notes(self):
        backend = Backend(
            [
                {"op": "call", "agent": "skill", "task": "Remember visible clue"},
                {
                    "op": "tool",
                    "name": "notes",
                    "args": {"key": "clue", "value": "red target"},
                },
                {"op": "return", "result": {"summary": "stored public clue"}},
                {"op": "act", "tool": "skip", "params": {}},
            ]
        )
        agent = ToolDelegatingAgent(backend, LLMConfig(model="test"))
        agent.step(obs(), tools(800, 900))
        self.assertEqual(agent.toolbox.notes["clue"], "red target")
        self.assertEqual(len(agent.stack), 1)
        self.assertEqual(agent.last_trace["status"], "complete")


if __name__ == "__main__":
    unittest.main()
