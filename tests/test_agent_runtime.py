import copy
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "kaggle"))
from agent_runtime import (
    VERSION,
    install_classes,
    make_agent,
    payloads,
    supervised_rows,
)

from tests import test_model_harness as support


class AgentRuntimeTest(unittest.TestCase):
    folder = support.HarnessTest.folder
    environment = support.HarnessTest.environment
    response = support.HarnessTest.response
    backend = support.HarnessTest.backend

    def test_legacy_child_recommendation_without_op_keeps_its_actual_action(self):
        from agent_runtime import canonical_target

        source={"op":"return","result":{"summary":"Use the documented wave key.",
            "action":{"tool":"press_key","params":{"key":"N","hold_ms":50}}}}
        result=canonical_target(source)
        self.assertEqual(result["result"]["action"],{"op":"tool","name":"press_key",
            "args":{"key":"N","hold_ms":50}})
        self.assertNotIn("op",source["result"]["action"])
        ack={"tool":"press_key","params":{"key":"N"},"ok":True}
        self.assertEqual(canonical_target(ack),ack)

    def test_one_tool_envelope_executes_native_key_without_modifying_raw_reply(self):
        env, obs = self.environment()
        raw = self.response(
            {"op": "tool", "name": "press_key", "args": {"key": "Enter", "hold_ms": 50}}
        )
        original = copy.deepcopy(raw)
        backend = self.backend([raw])
        agent = make_agent(backend)
        action = agent.step(obs, env.tools())
        self.assertEqual(action.tool, "press_key")
        self.assertEqual(action.params["key"], "Enter")
        self.assertEqual(agent.last_trace["status"], "complete")
        self.assertEqual(raw, original)
        request = backend.requests[0]
        self.assertEqual(request["metadata"]["agent_harness"], VERSION)
        self.assertNotIn('"op":"act"', request["messages"][0]["content"])
        self.assertIn("MAIN cannot return", request["messages"][0]["content"])

    def test_crop_returns_real_image_and_original_coordinate_transform_to_model(self):
        env, obs = self.environment()
        backend = self.backend(
            [
                self.response(
                    {
                        "op": "tool",
                        "name": "crop",
                        "args": {"x": 20, "y": 30, "width": 80, "height": 60},
                    }
                ),
                self.response(
                    {"op": "tool", "name": "press_key", "args": {"key": "Enter"}}
                ),
            ]
        )
        agent = make_agent(backend)
        action = agent.step(obs, env.tools())
        self.assertEqual(action.tool, "press_key")
        state, images, _ = payloads(backend.requests[1]["messages"])
        self.assertEqual(len(images), 2)
        result = state["returned_results"][-1]["result"]
        self.assertEqual(result["original_box"], [20, 30, 80, 60])
        self.assertEqual(result["image_size"], [80, 60])
        self.assertEqual(result["map_to_original"]["x_origin"], 20)
        self.assertEqual(result["map_to_original"]["x_scale"], 1)
        self.assertTrue(
            images[-1]["image_url"]["url"].startswith("data:image/jpeg;base64,")
        )

    def test_invalid_crop_has_feedback_and_can_be_corrected_in_same_budget(self):
        env, obs = self.environment()
        backend = self.backend(
            [
                self.response(
                    {
                        "op": "tool",
                        "name": "crop",
                        "args": {"x": 195, "y": 1, "width": 20, "height": 20},
                    }
                ),
                self.response(
                    {"op": "tool", "name": "press_key", "args": {"key": "Enter"}}
                ),
            ]
        )
        agent = make_agent(backend)
        action = agent.step(obs, env.tools())
        self.assertEqual(action.tool, "press_key")
        state, _, _ = payloads(backend.requests[1]["messages"])
        result = state["returned_results"][-1]["result"]
        self.assertEqual(result["status"], "tool_error")
        self.assertIn("exceeds", result["error"])
        self.assertEqual(agent.last_trace["calls"], 2)

    def test_help_returns_actual_physical_argument_schema_then_executes(self):
        env, obs = self.environment()
        backend = self.backend(
            [
                self.response(
                    {"op": "tool", "name": "help", "args": {"name": "press_key"}}
                ),
                self.response(
                    {"op": "tool", "name": "press_key", "args": {"key": "Enter"}}
                ),
            ]
        )
        agent = make_agent(backend)
        action = agent.step(obs, env.tools())
        self.assertEqual(action.tool, "press_key")
        state, _, _ = payloads(backend.requests[1]["messages"])
        parameters = state["returned_results"][-1]["result"]["parameters"]
        self.assertIn("key", parameters["required"])
        self.assertIn("hold_ms", parameters["properties"])

    def test_crop_does_not_survive_a_new_observation(self):
        _, cls = install_classes()
        toolbox = cls()
        _, obs = self.environment()
        toolbox.observe(obs)
        toolbox.call("crop", {"x": 1, "y": 2, "width": 50, "height": 60}, obs)
        self.assertIsNotNone(toolbox.crop_view)
        next_obs = copy.deepcopy(obs)
        next_obs.frame += 1
        next_obs.elapsed_s += 0.05
        toolbox.observe(next_obs)
        self.assertIsNone(toolbox.crop_view)

    def test_tool_validation_rejects_extra_keys_wrong_types_and_missing_capability(
        self,
    ):
        _, cls = install_classes()
        toolbox = cls()
        _, obs = self.environment()
        toolbox.observe(obs)
        with self.assertRaisesRegex(ValueError, "unknown fields"):
            toolbox.call("vision", {"invented": True}, obs)
        with self.assertRaisesRegex(ValueError, "integer"):
            toolbox.call("crop", {"x": True, "y": 1, "width": 20, "height": 20}, obs)
        with self.assertRaisesRegex(ValueError, "unavailable"):
            toolbox.call("track_paddle", {}, obs)

    def test_duplicate_vision_reuses_result_and_reaches_start_input_same_decision(self):
        env, obs = self.environment()
        backend = self.backend(
            [
                self.response({"op": "tool", "name": "vision", "args": {}}),
                self.response({"op": "tool", "name": "vision", "args": {}}),
                self.response(
                    {"op": "tool", "name": "press_key", "args": {"key": "Enter"}}
                ),
            ]
        )
        agent = make_agent(backend)
        action = agent.step(obs, env.tools())
        self.assertEqual(action.tool, "press_key")
        self.assertEqual(agent.last_trace["status"], "complete")
        self.assertTrue(agent.last_trace["events"][1]["tool_result"]["cache_hit"])
        state, _, _ = payloads(backend.requests[2]["messages"])
        self.assertEqual(state["execution_flow"]["read_calls_this_observation"], 2)
        self.assertIn("read_budget_warning", state["execution_flow"])
        self.assertEqual(
            state["execution_flow"]["start_hint"]["candidate"]["args"]["key"], "Enter"
        )

    def test_last_call_prompt_reserves_input_and_does_not_offer_advisory_child(self):
        env, obs = self.environment()
        backend = self.backend(
            [
                self.response({"op": "tool", "name": "vision", "args": {}}),
                self.response({"op": "tool", "name": "effect", "args": {}}),
                self.response(
                    {"op": "tool", "name": "help", "args": {"name": "press_key"}}
                ),
                self.response(
                    {"op": "tool", "name": "press_key", "args": {"key": "Enter"}}
                ),
            ]
        )
        agent = make_agent(backend)
        action = agent.step(obs, env.tools())
        self.assertEqual(action.tool, "press_key")
        state, _, _ = payloads(backend.requests[-1]["messages"])
        self.assertEqual(state["execution_flow"]["remaining_calls"], 1)
        self.assertEqual(state["allowed_callees"], [])
        self.assertNotIn("call", state["response_contract"]["allowed_ops"])

    def test_auto_refreshed_vision_lease_on_new_frame_never_forces_duplicate_skip(self):
        env, obs = self.environment()
        backend = self.backend(
            [
                self.response({"op": "tool", "name": "vision", "args": {}}),
                self.response(
                    {"op": "tool", "name": "press_key", "args": {"key": "Enter"}}
                ),
                self.response({"op": "tool", "name": "vision", "args": {}}),
                self.response(
                    {"op": "tool", "name": "press_key", "args": {"key": "Enter"}}
                ),
            ]
        )
        agent = make_agent(backend)
        self.assertEqual(agent.step(obs, env.tools()).tool, "press_key")
        current = copy.deepcopy(obs)
        current.frame += 4
        current.elapsed_s += 0.2
        current.last_action = {"tool": "press_key", "ok": True}
        action = agent.step(current, env.tools())
        self.assertEqual(action.tool, "press_key")
        self.assertTrue(agent.last_trace["events"][0]["tool_result"]["cache_hit"])
        state, _, _ = payloads(backend.requests[-1]["messages"])
        self.assertNotIn("vision", state["response_contract"]["allowed_tools"])

    def test_empty_detector_result_is_not_reported_as_no_valid_actions(self):
        env, obs = self.environment()
        obs.info["controls"] = "Left-click reveals a cell; the first reveal is safe."
        backend = self.backend(
            [
                self.response({"op": "tool", "name": "vision", "args": {}}),
                self.response(
                    {"op": "tool", "name": "press_key", "args": {"key": "Enter"}}
                ),
            ]
        )
        agent = make_agent(backend)
        agent.step(obs, env.tools())
        state, _, _ = payloads(backend.requests[-1]["messages"])
        result = state["returned_results"][-1]["result"]
        self.assertEqual(result["objects"], [])
        self.assertIn("does NOT mean", result["empty_objects_instruction"])
        self.assertIn("first reveal", state["execution_flow"]["start_hint"]["next"])
        self.assertIn(
            "Do not copy the observation JSON",
            backend.requests[-1]["messages"][1]["content"][-1]["text"],
        )

    def test_direct_skips_have_origin_and_stagnation_feedback_without_forced_input(
        self,
    ):
        env, obs = self.environment()
        backend = self.backend(
            [
                self.response({"op": "tool", "name": "skip", "args": {}})
                for _ in range(3)
            ]
        )
        agent = make_agent(backend)
        for index in range(3):
            current = copy.deepcopy(obs)
            current.frame += index
            current.elapsed_s += index * 0.05
            if index:
                current.last_action = {"tool": "skip", "ok": True}
            action = agent.step(current, env.tools())
            self.assertEqual(action.tool, "skip")
            self.assertEqual(action.meta["action_origin"]["category"], "model_skip")
        state, _, _ = payloads(backend.requests[-1]["messages"])
        self.assertEqual(state["execution_flow"]["consecutive_skip_decisions"], 2)
        self.assertIn("stagnation_warning", state["execution_flow"])

    def test_legitimate_wait_remains_tool_wait_instead_of_forced_start(self):
        env, obs = self.environment()
        obs.program_left_s = 0.5
        backend = self.backend(
            [
                self.response(
                    {"op": "tool", "name": "wait_change", "args": {"timeout_ms": 300}}
                )
            ]
        )
        agent = make_agent(backend)
        action = agent.step(obs, env.tools())
        self.assertEqual(action.tool, "skip")
        self.assertEqual(action.meta["action_origin"]["category"], "tool_wait")

    def test_tracking_cannot_be_renewed_after_static_ball_failure_until_ball_moves(
        self,
    ):
        from unittest.mock import patch

        from submission.grounded_tools import GroundedToolbox

        _, cls = install_classes()
        toolbox = cls()
        _, obs = self.environment()
        toolbox.current_paddle_scene = {"ball": [20, 30]}
        with patch.object(
            GroundedToolbox,
            "service",
            return_value=(
                None,
                {"tool": "track_paddle", "result": {"status": "no_motion_observed"}},
            ),
        ):
            toolbox.service(obs)
        with patch.object(
            GroundedToolbox,
            "schemas",
            side_effect=lambda obs: {"track_paddle": {"args": {}, "returns": "test"}},
        ):
            self.assertNotIn("track_paddle", toolbox.schemas(obs))
            toolbox.current_paddle_scene = {"ball": [24, 30]}
            self.assertIn("track_paddle", toolbox.schemas(obs))

    def test_child_prompt_can_return_but_cannot_execute_tools(self):
        env, obs = self.environment()
        backend = self.backend(
            [
                self.response(
                    {
                        "op": "call",
                        "agent": "coach",
                        "task": "Recommend the start input",
                        "context": {},
                    }
                ),
                self.response({"op": "return", "result": {"summary": "Use Enter"}}),
                self.response(
                    {"op": "tool", "name": "press_key", "args": {"key": "Enter"}}
                ),
            ]
        )
        action = make_agent(backend).step(obs, env.tools())
        self.assertEqual(action.tool, "press_key")
        state, _, _ = payloads(backend.requests[1]["messages"])
        self.assertNotIn("tool", state["response_contract"]["allowed_ops"])
        self.assertIn("return", state["response_contract"]["allowed_ops"])
        self.assertIn(
            "You cannot execute game/host tools",
            backend.requests[1]["messages"][0]["content"],
        )
        self.assertEqual(backend.requests[2]["metadata"]["agent_role"], "main")

    def test_sft_and_inference_share_prompt_and_teacher_action_grammar(self):
        env, obs = self.environment()
        backend = self.backend(
            [
                self.response(
                    {"op": "tool", "name": "press_key", "args": {"key": "Enter"}}
                )
            ]
        )
        make_agent(backend).step(obs, env.tools())
        # Feed the same public prompt into teacher conversion; neither the
        # source record nor the target action should acquire hidden metadata.
        request = backend.requests[0]
        row = {
            "id": "verified",
            "role": "main",
            "messages": request["messages"],
            "target": {"op": "act", "tool": "press_key", "params": {"key": "Enter"}},
        }
        source = copy.deepcopy(row)
        converted = supervised_rows([row])[0]
        self.assertEqual(row, source)
        self.assertEqual(
            converted["target"],
            {"op": "tool", "name": "press_key", "args": {"key": "Enter"}},
        )
        self.assertEqual(converted["messages"][0], request["messages"][0])
        self.assertNotIn("reading_after", json.dumps(converted["messages"]))

    def test_out_of_scope_teacher_reads_are_reported_instead_of_silently_trained(self):
        env, obs = self.environment()
        backend = self.backend(
            [
                self.response({"op": "tool", "name": "vision", "args": {}}),
                self.response(
                    {"op": "tool", "name": "press_key", "args": {"key": "Enter"}}
                ),
            ]
        )
        make_agent(backend).step(obs, env.tools())
        row = {
            "id": "already-seen",
            "role": "main",
            "game": "fixture",
            "messages": backend.requests[-1]["messages"],
            "target": {"op": "tool", "name": "vision", "args": {}},
        }
        with self.assertRaisesRegex(ValueError, "out-of-scope"):
            supervised_rows([row])
        rejected = []
        self.assertEqual(supervised_rows([row], rejected=rejected), [])
        self.assertEqual(rejected[0]["id"], "already-seen")


if __name__ == "__main__":
    unittest.main()
