import importlib

importlib.import_module("training")

import copy
import json
import unittest

from gga.protocol import tools

from submission.llm_interface import LLMConfig
from tests.test_public_tools import obs
from training.tool_agent import ToolDelegatingAgent
from training.tool_namespace import NamespaceBackend, NamespaceToolAgent, normalize


class NamespaceTests(unittest.TestCase):
    def test_names_and_arguments_are_preserved_exactly(self):
        original = {
            "op": "tool",
            "name": "click",
            "args": {"x": 123, "y": 456, "button": "left"},
            "memory": "visible target",
        }
        saved = copy.deepcopy(original)
        result, reason = normalize(original, ["click"], "main")
        self.assertEqual(original, saved)
        self.assertEqual(
            result,
            {
                "op": "act",
                "tool": "click",
                "params": saved["args"],
                "memory": saved["memory"],
            },
        )
        self.assertIsNotNone(reason)

    def test_host_and_unknown_tools_are_not_reinterpreted(self):
        for name in ["vision", "unknown"]:
            value = {"op": "tool", "name": name, "args": {}}
            result, reason = normalize(value, ["click"], "main")
            self.assertEqual(result, value)
            self.assertIsNone(reason)

    def test_advisory_role_cannot_gain_physical_control(self):
        value = {"op": "tool", "name": "click", "args": {"x": 1, "y": 2}}
        for role in ["coach", "critic", "perceive"]:
            result, reason = normalize(value, ["click"], role)
            self.assertEqual(result, value)
            self.assertIsNone(reason)

    def test_conflicting_params_are_not_guessed(self):
        value = {
            "op": "act",
            "tool": "click",
            "params": {"x": 1, "y": 2},
            "args": {"x": 10, "y": 20},
        }
        result, reason = normalize(value, ["click"], "main")
        self.assertEqual(result, value)
        self.assertIsNone(reason)

    def test_game_args_alias_is_preserved(self):
        result, reason = normalize(
            {"op": "act", "tool": "press_key", "args": {"key": "Enter", "hold_ms": 50}},
            ["press_key"],
            "skill",
        )
        self.assertEqual(result["params"], {"key": "Enter", "hold_ms": 50})
        self.assertNotIn("args", result)
        self.assertIsNotNone(reason)

    def test_raw_response_and_tokens_are_not_fabricated(self):
        class Backend:
            def __init__(self):
                self.calls = []

            def complete(self, request):
                response = {
                    "_sample_id": 7,
                    "choices": [
                        {
                            "message": {
                                "content": '{"op":"tool","name":"click","args":{"x":123,"y":234}}'
                            }
                        }
                    ],
                }
                self.calls.append(
                    {"response": response, "generated_token_ids": [1, 2, 3]}
                )
                return response

        base = Backend()
        wrapped = NamespaceBackend(base)
        result = wrapped.complete(
            {"metadata": {"physical_tool_names": ["click"], "agent_role": "main"}}
        )
        self.assertEqual(
            json.loads(base.calls[0]["response"]["choices"][0]["message"]["content"])[
                "op"
            ],
            "tool",
        )
        self.assertEqual(
            json.loads(result["choices"][0]["message"]["content"])["op"], "act"
        )
        self.assertEqual(base.calls[0]["generated_token_ids"], [1, 2, 3])
        self.assertEqual(result["_sample_id"], 7)

    def test_normalized_pointer_still_defers_to_a_normal_observation(self):
        class Backend:
            def complete(self, request):
                return {
                    "choices": [
                        {
                            "message": {
                                "content": '{"op":"tool","name":"click","args":{"x":123,"y":234,"button":"left"}}'
                            }
                        }
                    ]
                }

        agent = NamespaceToolAgent(Backend(), LLMConfig(model="test"))
        first = obs()
        first.info["description"] = "Click the visible button."
        first.info["controls"] = "Click a button."
        result = agent.step(first, tools(800, 900))
        self.assertEqual(result.meta["source"], "planning_yield")
        second = copy.copy(first)
        second.frame = 4
        second.elapsed_s = 0.2
        second.last_action = {"ok": True}
        result = agent.step(second, tools(800, 900))
        self.assertEqual(result.tool, "click")
        self.assertEqual(result.params, {"x": 123, "y": 234, "button": "left"})

    def test_model_messages_are_identical_to_original_runtime(self):
        a = ToolDelegatingAgent(object(), LLMConfig(model="test"))
        b = NamespaceToolAgent(object(), LLMConfig(model="test"))
        current = obs()
        for agent in [a, b]:
            agent._reset()
            agent._begin_step(current)
        x = a.build_agent_request(current, tools(800, 900), a.stack[-1], 0)
        y = b.build_agent_request(current, tools(800, 900), b.stack[-1], 0)
        self.assertEqual(x["messages"], y["messages"])
        self.assertNotIn("physical_tool_names", x["metadata"])
        self.assertIn("physical_tool_names", y["metadata"])


if __name__ == "__main__":
    unittest.main()
