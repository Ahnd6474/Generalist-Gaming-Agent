import importlib
import io
import json
import unittest
from itertools import pairwise

importlib.import_module("training")
from gga.protocol import tools
from PIL import Image, ImageDraw

from submission.grounded_tools import GroundedToolbox
from submission.llm_interface import LLMConfig
from submission.maze_pixels import action, scene
from training.grounded_tool_agent import GroundedToolAgent
from training.prepare_behavior_compat import observation


def picture():
    n, cell, x0, y0 = 5, 80, 100, 100
    grid = [[15] * n for _ in range(n)]
    # One serpentine corridor covers every cell: a perfect maze with repeated keys.
    cells = [
        (x, y)
        for y in range(n)
        for x in (range(n) if y % 2 == 0 else reversed(range(n)))
    ]
    for (x, y), (xx, yy) in pairwise(cells):
        w, opposite = (2, 8) if xx > x else ((8, 2) if xx < x else (4, 1))
        grid[y][x] &= ~w
        grid[yy][xx] &= ~opposite
    image = Image.new("RGB", (800, 900), "#dddddd")
    draw = ImageDraw.Draw(image)
    for y in range(n):
        for x in range(n):
            xx, yy = x0 + x * cell, y0 + y * cell
            for wall, coords in [
                (1, (xx, yy, xx + cell, yy)),
                (2, (xx + cell, yy, xx + cell, yy + cell)),
                (4, (xx, yy + cell, xx + cell, yy + cell)),
                (8, (xx, yy, xx, yy + cell)),
            ]:
                if grid[y][x] & wall:
                    draw.line(coords, fill=(50, 155, 145), width=3)
    draw.ellipse((126, 126, 154, 154), fill=(240, 100, 100))
    draw.rectangle((446, 446, 474, 474), fill=(86, 239, 146))
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return observation(
        buf.getvalue(),
        {
            "width": 800,
            "height": 900,
            "controls": "Arrow keys move one cell. Walls block the path through the maze.",
            "description": "Find the exit.",
            "remaining_s": 240,
        },
    )


class MazePixelTests(unittest.TestCase):
    def test_public_image_path_and_bounded_repeated_taps(self):
        obs = picture()
        result = scene(obs)
        self.assertEqual(result["grid_size"], 5)
        self.assertEqual(len(result["keys"]), 24)
        cmd, info = action(obs, 12)
        self.assertEqual(cmd.tool, "sequence")
        self.assertEqual(len(cmd.params["steps"]), 24)
        self.assertTrue(all(not s["keys"] for s in cmd.params["steps"][1::2]))
        self.assertEqual(info["duration_ms"], 1200)
        with self.assertRaises(ValueError):
            action(obs, 17)

    def test_refuse_non_maze_and_wait_for_program_and_settle(self):
        obs = picture()
        obs.info["controls"] = "Move the paddle."
        self.assertIsNone(scene(obs))
        obs = picture()
        box = GroundedToolbox()
        box.call("navigate_maze", {"max_cells": 12}, obs)
        command, _ = box.service(obs)
        self.assertEqual(command.tool, "sequence")
        obs.elapsed_s += 0.2
        obs.program_left_s = 0
        self.assertEqual(box.service(obs)[0].meta["source"], "host_tool_maze_wait")
        obs.elapsed_s += 2
        self.assertIsNone(box.service(obs)[0])

    def test_main_and_skill_user_list_matches_system_schema(self):
        obs = picture()
        agent = GroundedToolAgent(object(), LLMConfig(model="test"))
        agent._reset()
        for role in ["main", "skill"]:
            if role == "skill":
                agent.stack.append(agent._frame("skill"))
            req = agent.build_agent_request(obs, tools(800, 900), agent.stack[-1], 0)
            values = []
            for part in req["messages"][1]["content"]:
                if part.get("type") == "text":
                    try:
                        values.append(json.loads(part["text"]))
                    except ValueError:
                        pass
            contract = next(v for v in values if v.get("active_agent") == role)
            self.assertEqual(
                set(contract["host_tools_available"]), set(agent.toolbox.schemas(obs))
            )
            self.assertIn("navigate_maze", req["messages"][0]["content"])
            self.assertNotIn("track_paddle", contract["host_tools_available"])


if __name__ == "__main__":
    unittest.main()
