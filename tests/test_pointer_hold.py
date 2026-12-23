import copy
import importlib
import json
import random
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

importlib.import_module("training")

from gga.inputs import CLICK_MS, Inputs
from gga.protocol import tools

from submission.grounded_tools import GroundedToolbox
from submission.held_pointer import hold, release
from submission.llm_interface import LLMConfig
from tests.test_grounded_tools import picture
from tests.test_maze_pixels import picture as maze_picture
from training.grounded_tool_agent import GroundedToolAgent


def shooter():
    obs = picture(ball=None, paddle=False)
    obs.info["description"] = "Fly through a solar system."
    obs.info["controls"] = (
        "Click Play. Use WASD or arrow keys to fly, move the mouse to aim, and hold the left mouse button to fire continuously."
    )
    return obs


class PointerHoldTests(unittest.TestCase):
    def test_correction_sampling_prioritizes_executed_inputs(self):
        from training.tower_hold_data import select_actions

        rows = []
        for index in range(500):
            for kind, role, target in [
                (
                    "asteroid_fire_move_tool",
                    "main",
                    {"op": "tool", "name": "hold_pointer"},
                ),
                ("asteroid_start_act", "main", {"op": "act"}),
                (
                    "asteroid_release_interrupt_task",
                    "main",
                    {"op": "tool", "name": "release_inputs"},
                ),
                ("consult", "main", {"op": "call"}),
                ("advice", "coach", {"op": "return"}),
            ]:
                rows.append(
                    {
                        "kind": kind,
                        "role": role,
                        "target": target,
                        "source": {"seed": index % 16},
                    }
                )
        chosen = select_actions("asteroid_capitalist", rows, 160, random.Random(1))
        self.assertEqual(len(chosen), 160)
        self.assertEqual(
            sum(r["target"].get("name") == "hold_pointer" for r in chosen), 112
        )
        self.assertEqual(sum(r["target"]["op"] == "call" for r in chosen), 12)
        self.assertEqual(sum(r["target"]["op"] == "return" for r in chosen), 12)
        chosen = select_actions("general_tower_v2", rows, 240, random.Random(1))
        self.assertEqual(sum(r["target"]["op"] in {"act", "tool"} for r in chosen), 192)

    def test_supervised_interruption_keeps_its_explicit_task_context(self):
        from training import ROOT
        from training.local_delta_warmup import request_for
        from training.main_action_data import record

        obs = shooter()
        agent = GroundedToolAgent(object(), LLMConfig(model="test"))
        agent._reset()
        agent.stack[0].task = "Release inputs now for an interruption."
        agent.stack[0].context = {"exercise": "requested interruption"}
        request = agent.build_agent_request(obs, tools(800, 900), agent.stack[0], 0)
        with tempfile.TemporaryDirectory(dir=ROOT / ".tools") as directory:
            root = Path(directory)
            row = record(
                root,
                request,
                {"op": "tool", "name": "release_inputs", "args": {}},
                game="asteroid_capitalist",
                kind="interruption",
                split="train",
                source={"seed": 1},
                proof={},
            )
            rebuilt = request_for(root, row)
        values = []
        for part in rebuilt["messages"][1]["content"]:
            if part.get("type") == "text":
                try:
                    values.append(json.loads(part["text"]))
                except ValueError:
                    pass
        active = next(v for v in values if v.get("active_agent") == "main")
        self.assertEqual(active["task"], agent.stack[0].task)
        self.assertEqual(active["task_context"], agent.stack[0].context)

    def test_click_stays_a_tap_and_hold_has_native_timed_release(self):
        native = Inputs(SimpleNamespace(viewport=(800, 900)))
        tap = native.steps(
            "click",
            {"x": 100, "y": 200},
            baseline=(set(), set()),
            physical=(set(), set()),
        )
        self.assertEqual(CLICK_MS, 100)
        self.assertEqual(tap[0]["duration_ms"], 100)
        self.assertEqual(tap[-1]["buttons"], [])
        action = hold(
            shooter(), {"x": 100, "y": 200, "keys": ["w"], "duration_ms": 3000}
        )
        self.assertEqual(action.params["steps"][0]["buttons"], ["left"])
        self.assertEqual(action.params["steps"][0]["duration_ms"], 3000)
        self.assertEqual(
            action.params["steps"][1], {"keys": [], "buttons": [], "duration_ms": 0}
        )
        self.assertTrue(action.meta["explicit_auto_release"])

    def test_hold_rejects_invalid_duration_coordinates_and_controls(self):
        obs = shooter()
        good = {"x": 100, "y": 200, "keys": ["ArrowUp"], "duration_ms": 3000}
        for fields in [
            {"duration_ms": 0},
            {"duration_ms": 5001},
            {"duration_ms": True},
            {"x": -1},
            {"x": float("nan")},
            {"button": "right"},
            {"keys": ["Space"]},
            {"unknown": 1},
        ]:
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                hold(obs, {**good, **fields})
        with self.assertRaises(ValueError):
            hold(maze_picture(), good)

    def test_release_cancels_pending_controllers_and_releases_every_input(self):
        obs = shooter()
        box = GroundedToolbox()
        box.pending_track, box.pending_maze = 5000, 12
        box.pending_object, box.wait = {"id": "a"}, {"until": 20}
        _, action = box.call("release_inputs", {}, obs)
        self.assertEqual(action.params, release(obs).params)
        self.assertIsNone(box.pending_track)
        self.assertIsNone(box.pending_maze)
        self.assertIsNone(box.pending_object)
        self.assertIsNone(box.wait)
        with self.assertRaises(ValueError):
            box.call("release_inputs", {"x": 2}, obs)

    def test_scene_specific_tools_match_main_and_skill_prompts(self):
        for obs, present, absent in [
            (shooter(), "hold_pointer", "track_paddle"),
            (maze_picture(), "navigate_maze", "hold_pointer"),
            (picture(), "track_paddle", "navigate_maze"),
        ]:
            agent = GroundedToolAgent(object(), LLMConfig(model="test"))
            agent._reset()
            agent.toolbox.observe(obs)
            for role in ["main", "skill"]:
                if role == "skill":
                    agent.stack.append(agent._frame(role))
                req = agent.build_agent_request(
                    obs, tools(800, 900), agent.stack[-1], 0
                )
                values = []
                for part in req["messages"][1]["content"]:
                    if part.get("type") == "text":
                        try:
                            values.append(json.loads(part["text"]))
                        except ValueError:
                            pass
                contract = next(v for v in values if v.get("active_agent") == role)
                self.assertIn(present, contract["host_tools_available"])
                self.assertNotIn(absent, contract["host_tools_available"])
                self.assertIn(present, req["messages"][0]["content"])
                self.assertNotIn('"' + absent + '":', req["messages"][0]["content"])
                self.assertEqual(
                    set(contract["host_tools_available"]),
                    set(agent.toolbox.schemas(obs)),
                )
            wrong = copy.copy(obs)
            wrong.info = {**obs.info, "controls": "Space starts. Arrow keys move."}
            self.assertNotIn("hold_pointer", agent.toolbox.schemas(wrong))


if __name__ == "__main__":
    unittest.main()
