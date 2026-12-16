"""Call/return contract and credit-assignment tests; no model/GPU download."""

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "generalist-gaming-agent")]
from gga.protocol import Observation, tools

from submission.delegation import DelegatingAgent, DelegationConfig
from submission.llm_interface import LLMConfig
from training.joint_online import BestScoreReward, validate_config
from training.joint_policy import discounted_returns


def obs(elapsed=1, **kw):
    values = dict(  # noqa: C408
        image=b"jpeg",
        elapsed_s=elapsed,
        frame=int(elapsed * 20),
        info={
            "width": 640,
            "height": 480,
            "description": "Reach exit",
            "controls": "Arrow keys",
            "game_id": "private-test-id",
            "title": "private-title",
            "genre": "private-genre",
            "remaining_s": 60,
        },
        last_action={"ok": True},
    )
    values.update(kw)
    return Observation(**values)


class Backend:
    def __init__(self, *values):
        self.values = iter(values)
        self.requests = []

    def complete(self, request):
        self.requests.append(request)
        value = next(self.values)
        return {
            "_sample_id": len(self.requests),
            "choices": [
                {"message": {"content": json.dumps(value)}, "finish_reason": "stop"}
            ],
        }


CALL = {"op": "call", "agent": "coach", "task": "Find a plan"}
RETURN = {"op": "return", "result": {"summary": "Move right"}}
ACT = {"op": "act", "tool": "press_key", "params": {"key": "ArrowRight"}}


class DelegationTests(unittest.TestCase):
    def make(self, *values, **kwargs):
        backend = Backend(*values)
        agent = DelegatingAgent(
            backend,
            LLMConfig(model="shared-Qwen"),
            kwargs.pop("config", DelegationConfig()),
            **kwargs,
        )
        return agent, backend

    def test_main_calls_and_receives_advisor_result_before_action(self):
        agent, backend = self.make(CALL, RETURN, ACT)
        action = agent.step(obs(), tools(640, 480))
        self.assertEqual(action.tool, "press_key")
        contexts = [
            json.loads(r["messages"][1]["content"][-1]["text"])
            for r in backend.requests
        ]
        self.assertEqual(
            [x["active_agent"] for x in contexts], ["main", "coach", "main"]
        )
        self.assertEqual(contexts[2]["returned_results"][0]["result"], RETURN["result"])
        self.assertEqual(
            [x["operation"] for x in agent.last_trace["events"]],
            ["call", "return", "act"],
        )
        self.assertEqual(len(agent.stack), 1)

    def test_diagnostic_can_wait_for_a_measurable_game_interval(self):
        agent, backend = self.make(
            ACT,
            CALL,
            RETURN,
            ACT,
            config=DelegationConfig(diagnostic_delegate_first=True),
        )
        agent.diagnostic_decision_id = None
        agent.step(obs(), tools(640, 480))
        self.assertNotIn(
            "Protocol-conformance probe", backend.requests[0]["messages"][0]["content"]
        )
        agent.diagnostic_decision_id = 2
        agent.step(obs(2), tools(640, 480))
        self.assertIn(
            "Protocol-conformance probe", backend.requests[1]["messages"][0]["content"]
        )
        self.assertNotIn(
            "Protocol-conformance probe", backend.requests[-1]["messages"][0]["content"]
        )

    def test_official_graph_entrypoint_loads_dynamic_delegation(self):
        from gga.agent_worker import load_agent

        for filename in ["agent.py", "graph_agent.py", "delegating_agent.py"]:
            agent = load_agent(str(ROOT / "submission" / filename))
            self.assertEqual(type(agent).__name__, "DelegatingAgent")
            self.assertTrue(callable(agent.step))

    def test_main_prompt_has_only_root_operations_even_after_child_reply(self):
        agent, backend = self.make(CALL, RETURN, ACT)
        agent.step(obs(), tools(640, 480))
        for request in [backend.requests[0], backend.requests[2]]:
            system = request["messages"][0]["content"]
            self.assertNotIn('"op":"return"', system)
            contract = json.loads(request["messages"][1]["content"][-1]["text"])
            self.assertEqual(contract["allowed_operations"], ["act", "call"])
            self.assertIsNone(contract["parent_frame_id"])
            self.assertIn("Stay MAIN", contract["role_instruction"])
            self.assertEqual(
                request["metadata"]["prompt_version"], "role-scoped-json-v3"
            )
        child = backend.requests[1]
        self.assertIn('"op":"return"', child["messages"][0]["content"])
        contract = json.loads(child["messages"][1]["content"][-1]["text"])
        self.assertIn("return", contract["allowed_operations"])
        self.assertNotIn("act", contract["allowed_operations"])
        self.assertIsNotNone(contract["parent_frame_id"])

    def test_max_depth_prompt_omits_unavailable_call_operation(self):
        agent, backend = self.make(ACT, config=DelegationConfig(max_depth=1))
        agent.step(obs(), tools(640, 480))
        req = backend.requests[0]
        contract = json.loads(req["messages"][1]["content"][-1]["text"])
        self.assertEqual(contract["allowed_operations"], ["act"])
        self.assertNotIn('"op":"call"', req["messages"][0]["content"])

    def test_skill_prompt_keeps_both_control_and_child_completion(self):
        agent, backend = self.make(
            {"op": "call", "agent": "skill", "task": "Move"}, ACT
        )
        agent.step(obs(), tools(640, 480))
        contract = json.loads(backend.requests[1]["messages"][1]["content"][-1]["text"])
        self.assertIn("return", contract["allowed_operations"])
        self.assertIn("act", contract["allowed_operations"])
        self.assertIn(
            "multiple game steps", backend.requests[1]["messages"][0]["content"]
        )

    def test_nested_subagent_returns_to_exact_caller(self):
        agent, _ = self.make(
            CALL,
            {"op": "call", "agent": "perceive", "task": "Inspect"},
            RETURN,
            RETURN,
            ACT,
        )
        agent.step(obs(), tools(640, 480))
        events = agent.last_trace["events"]
        self.assertEqual(events[2]["resume_frame_id"], events[1]["frame_id"])
        self.assertEqual(events[3]["resume_frame_id"], events[0]["frame_id"])

    def test_skill_owns_multiple_game_steps_then_returns(self):
        agent, backend = self.make(
            {"op": "call", "agent": "skill", "task": "Move to exit"},
            ACT,
            ACT,
            RETURN,
            ACT,
        )
        agent.step(obs(), tools(640, 480))
        skill_id = agent.stack[-1].id
        agent.step(obs(2), tools(640, 480))
        self.assertEqual(agent.stack[-1].id, skill_id)
        agent.step(obs(3), tools(640, 480))
        self.assertEqual(len(agent.stack), 1)
        self.assertEqual(backend.requests[-1]["metadata"]["agent_role"], "main")

    def test_advisor_cannot_act_or_recurse(self):
        for bad in [ACT, CALL]:
            with self.subTest(bad=bad):
                agent, _ = self.make(CALL, bad)
                action = agent.step(obs(), tools(640, 480))
                self.assertEqual(action.tool, "skip")
                self.assertEqual(len(agent.stack), 1)
                self.assertNotEqual(agent.last_trace["status"], "complete")

    def test_budgets_and_late_reply(self):
        agent, backend = self.make(CALL, config=DelegationConfig(max_calls=1))
        self.assertEqual(agent.step(obs(), tools(640, 480)).tool, "skip")
        self.assertEqual(len(backend.requests), 1)
        now = [0]
        agent, backend = self.make(
            ACT, clock=lambda: now[0], config=DelegationConfig(max_time_s=0.1)
        )
        old = backend.complete

        def late(request):
            reply = old(request)
            now[0] = 1
            return reply

        backend.complete = late
        self.assertEqual(agent.step(obs(), tools(640, 480)).tool, "skip")

    def test_public_identity_removed_and_new_episode_resets_stack(self):
        agent, backend = self.make(
            {"op": "call", "agent": "skill", "task": "Move"}, ACT, ACT
        )
        agent.step(obs(10), tools(640, 480))
        payload = json.dumps(backend.requests[0])
        for hidden in ["private-test-id", "private-title", "private-genre"]:
            self.assertNotIn(hidden, payload)
        agent.step(obs(1, last_action={}), tools(640, 480))
        self.assertEqual(len(agent.stack), 1)
        self.assertEqual(backend.requests[-1]["metadata"]["agent_role"], "main")

    def test_skill_action_budget_host_return_is_labelled(self):
        agent, backend = self.make(
            {"op": "call", "agent": "skill", "task": "Move"},
            ACT,
            ACT,
            config=DelegationConfig(max_frame_actions=1),
        )
        agent.step(obs(), tools(640, 480))
        agent.step(obs(2), tools(640, 480))
        self.assertIn("host_return", agent.last_trace)
        context = json.loads(backend.requests[-1]["messages"][1]["content"][-1]["text"])
        self.assertTrue(context["returned_results"][0]["host_generated"])

    def test_malformed_output_is_safe_skip(self):
        agent, _ = self.make({"op": "return", "result": {}})
        self.assertEqual(agent.step(obs(), tools(640, 480)).tool, "skip")
        agent, _ = self.make(
            {"op": "act", "tool": "click", "params": {"x": -1, "y": 3}}
        )
        self.assertEqual(agent.step(obs(), tools(640, 480)).tool, "skip")


class CreditTests(unittest.TestCase):
    def test_real_time_discount_and_missing_interval_barrier(self):
        self.assertEqual(discounted_returns([1, None, 2], [1, 1, 1], 0.5), [1, None, 2])
        self.assertEqual(discounted_returns([0, 2], [2, 1], 0.5), [0.5, 2])

    def test_episode_best_reward_does_not_reward_reset_replay(self):
        tracker = BestScoreReward({"reference": 100, "direction": "maximize"})
        self.assertIsNone(tracker.update({"metric_valid": True, "value": 0}))
        self.assertAlmostEqual(tracker.update({"metric_valid": True, "value": 20}), 0.2)
        self.assertEqual(tracker.update({"metric_valid": True, "value": 0}), 0)
        self.assertEqual(tracker.update({"metric_valid": True, "value": 20}), 0)
        self.assertIsNone(tracker.update({"metric_valid": False}))
        self.assertIsNone(tracker.update({"metric_valid": True, "value": 30}))

    def test_reader_best_catches_peak_that_reset_during_inference(self):
        tracker = BestScoreReward({"reference": 100, "direction": "maximize"})
        self.assertIsNone(
            tracker.update({"metric_valid": True, "value": 0, "best_value": 0})
        )
        self.assertAlmostEqual(
            tracker.update({"metric_valid": True, "value": 5, "best_value": 25}), 0.25
        )
        self.assertEqual(
            tracker.update({"metric_valid": True, "value": 0, "best_value": 25}), 0
        )

    def test_split_leakage_and_invalid_config_rejected(self):
        cfg = json.loads((ROOT / "config/joint_official_rl.json").read_text())
        validate_config(cfg)
        cfg["heldout_games"] = cfg["train_games"][:1]
        with self.assertRaises(ValueError):
            validate_config(cfg)


if __name__ == "__main__":
    unittest.main()
