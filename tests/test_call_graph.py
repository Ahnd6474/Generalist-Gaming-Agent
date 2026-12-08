"""Model-call graph tests against the official contract, no GPU/model required."""

import json
import sys
import tempfile
import threading
import unittest
from dataclasses import asdict, replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "generalist-gaming-agent"))
sys.path.insert(0, str(ROOT))

from gga.agent_worker import load_agent
from gga.protocol import Observation, tools, validate

from submission.call_graph import (
    FEATURE_DIM,
    AdaptiveRouter,
    CallGraph,
    CallNode,
    GraphConfig,
)
from submission.graph_interface import GraphAgent, structured_response
from submission.llm_interface import LLMConfig


def observation(elapsed=1.0, **values):
    defaults = {
        "image": b"jpeg",
        "elapsed_s": elapsed,
        "frame": int(elapsed * 20),
        "info": {
            "width": 640,
            "height": 480,
            "description": "Reach exit",
            "controls": "Arrow keys",
            "remaining_s": 60,
        },
        "held": {"keys": [], "buttons": [], "pointer": [0, 0]},
        "last_action": {"ok": True},
    }
    defaults.update(values)
    return Observation(**defaults)


def reply(value, **extra):
    return {
        "choices": [
            {"finish_reason": "stop", "message": {"content": json.dumps(value)}}
        ],
        "usage": {"completion_tokens": 10},
        **extra,
    }


class RoleBackend:
    def __init__(self):
        self.requests = []
        self.action = {
            "tool": "press_key",
            "params": {"key": "Space"},
            "memory": "next platform",
            "uncertainty": 0.1,
        }
        self.fail_at = None
        self.hook = lambda: None

    def complete(self, request):
        self.requests.append(request)
        self.hook()
        if self.fail_at == len(self.requests):
            raise RuntimeError("SECRET exception")
        node = json.loads(request["messages"][1]["content"][-1]["text"])
        if node["role"] == "action":
            return reply(self.action)
        return reply({"summary": node["node"] + " proposal", "uncertainty": 0.2})


class GraphTests(unittest.TestCase):
    def agent(self, graph_config=None, **kwargs):
        backend = kwargs.pop("backend", RoleBackend())
        config = kwargs.pop("config", LLMConfig(model="Qwen/Qwen3.5-4B"))
        agent = GraphAgent(
            backend=backend,
            config=config,
            graph_config=graph_config or GraphConfig(),
            **kwargs,
        )
        return agent, backend

    def test_situation_selects_direct_planned_and_reviewed(self):
        cases = [
            (False, False, 0.1, "direct", 1),
            (True, False, 0.5, "planned", 2),
            (False, True, 0.5, "reviewed", 3),
        ]
        for fresh, failed, uncertainty, route, calls in cases:
            with self.subTest(route=route):
                agent, backend = self.agent()
                if not fresh:
                    agent.last_elapsed = 0
                agent.uncertainty = uncertainty
                action = agent.step(
                    observation(last_action={"ok": not failed}), tools(640, 480)
                )
                self.assertEqual(action.meta["source"], "llm_graph")
                self.assertEqual(action.meta["graph"]["route"], route)
                self.assertEqual(len(backend.requests), calls)
                self.assertEqual(
                    validate(action.tool, action.params, 640, 480), {"key": "Space"}
                )

    def test_dependencies_thinking_and_shared_model(self):
        agent, backend = self.agent()
        result = agent.step(observation(last_action={"ok": False}), tools(640, 480))
        self.assertEqual(result.meta["graph"]["route"], "reviewed")
        self.assertEqual(
            [r["chat_template_kwargs"]["enable_thinking"] for r in backend.requests],
            [True, False, False],
        )
        self.assertEqual({r["model"] for r in backend.requests}, {"Qwen/Qwen3.5-4B"})
        contexts = [
            json.loads(r["messages"][1]["content"][-1]["text"])
            for r in backend.requests
        ]
        self.assertEqual(contexts[1]["upstream"]["plan"]["summary"], "plan proposal")
        self.assertEqual(set(contexts[2]["upstream"]), {"plan", "review"})
        self.assertEqual(result.meta["graph"]["charged_completion_tokens"], 30)

    def test_fork_merge_dag_executes_each_node_once(self):
        graph = CallGraph(
            "fork",
            (
                CallNode("action", "action", ("merge",)),
                CallNode("merge", "review", ("left", "right")),
                CallNode("left", "plan"),
                CallNode("right", "plan"),
            ),
        )
        agent, backend = self.agent(GraphConfig(graphs=(graph,), max_calls=4))
        action = agent.step(observation(), tools(640, 480))
        contexts = [
            json.loads(r["messages"][1]["content"][-1]["text"])
            for r in backend.requests
        ]
        self.assertEqual(
            [x["node"] for x in contexts], ["left", "right", "merge", "action"]
        )
        self.assertEqual(set(contexts[2]["upstream"]), {"left", "right"})
        self.assertEqual(action.meta["source"], "llm_graph")

    def test_bad_graphs_rejected_before_model_calls(self):
        cases = [
            (CallNode("action", "action", ("missing",)),),
            (CallNode("a", "plan", ("action",)), CallNode("action", "action", ("a",))),
            (CallNode("unused", "plan"), CallNode("action", "action")),
            (CallNode("action", "action"), CallNode("other", "action")),
            (CallNode("same", "plan"), CallNode("same", "action")),
        ]
        for nodes in cases:
            with self.subTest(nodes=nodes), self.assertRaises(ValueError):
                CallGraph("bad", nodes)

    def test_call_and_token_budgets_mask_expensive_routes(self):
        for config in (
            GraphConfig(max_calls=1),
            GraphConfig(max_completion_tokens=256),
        ):
            with self.subTest(config=config):
                agent, backend = self.agent(config)
                action = agent.step(
                    observation(last_action={"ok": False}), tools(640, 480)
                )
                self.assertEqual(action.meta["graph"]["route"], "direct")
                self.assertEqual(len(backend.requests), 1)
                self.assertEqual(action.meta["graph"]["probabilities"]["reviewed"], 0)
        with self.assertRaises(ValueError):
            GraphConfig(max_completion_tokens=1)

    def test_deadline_rejects_late_result_and_stops_further_calls(self):
        now = [0.0]
        backend = RoleBackend()
        backend.hook = lambda: now.__setitem__(0, now[0] + 0.2)
        agent, _ = self.agent(
            GraphConfig(max_time_s=0.1), backend=backend, clock=lambda: now[0]
        )
        action = agent.step(observation(), tools(640, 480))
        self.assertEqual(action.meta["source"], "llm_graph_fallback")
        self.assertEqual(action.meta["graph"]["error_type"], "GraphBudgetError")
        self.assertEqual(len(backend.requests), 1)
        self.assertEqual(agent.memory, "")

    def test_node_failure_stops_graph_and_does_not_leak_exception(self):
        agent, backend = self.agent()
        backend.fail_at = 1
        action = agent.step(observation(), tools(640, 480))
        self.assertEqual(len(backend.requests), 1)
        self.assertEqual(action.tool, "skip")
        self.assertNotIn("SECRET", json.dumps(action.meta))
        self.assertEqual(action.meta["graph"]["nodes"][0]["status"], "failed")

    def test_invalid_final_action_does_not_commit_memory(self):
        agent, backend = self.agent(GraphConfig(max_calls=1))
        backend.action = {
            "tool": "click",
            "params": {"x": 640, "y": 1},
            "memory": "poison",
        }
        action = agent.step(observation(), tools(640, 480))
        self.assertEqual(action.tool, "skip")
        self.assertEqual(agent.memory, "")

    def test_thinking_is_parsed_but_never_forwarded(self):
        agent, backend = self.agent()
        original = backend.complete

        def complete(request):
            result = original(request)
            message = result["choices"][0]["message"]
            if len(backend.requests) == 1:
                message["content"] = (
                    "<think>SECRET reasoning</think>" + message["content"]
                )
                message["reasoning_content"] = "SECRET reasoning"
            return result

        backend.complete = complete
        result = agent.step(observation(), tools(640, 480))
        self.assertEqual(result.meta["source"], "llm_graph")
        self.assertNotIn("SECRET", json.dumps(backend.requests[1]))
        self.assertNotIn("SECRET", json.dumps(result.meta))
        with self.assertRaises(ValueError):
            structured_response(
                {
                    "choices": [
                        {
                            "finish_reason": "length",
                            "message": {"content": '<think>x</think>{"tool":"skip"}'},
                        }
                    ]
                }
            )

    def test_native_tools_are_only_offered_to_action_nodes(self):
        agent, backend = self.agent(
            config=LLMConfig(model="test", response_mode="tools")
        )
        original = backend.complete

        def complete(request):
            result = original(request)
            if "tools" in request:
                result["choices"][0] = {
                    "finish_reason": "tool_calls",
                    "message": {
                        "tool_calls": [
                            {
                                "function": {
                                    "name": "press_key",
                                    "arguments": '{"key":"Space"}',
                                }
                            }
                        ]
                    },
                }
            return result

        backend.complete = complete
        action = agent.step(observation(), tools(640, 480))
        self.assertNotIn("tools", backend.requests[0])
        self.assertIn("tools", backend.requests[-1])
        self.assertEqual(action.tool, "press_key")

    def test_game_reset_clears_positions_and_stale_feedback(self):
        agent, _ = self.agent(GraphConfig(max_calls=1))
        first = agent.step(observation(10), tools(640, 480))
        agent.step(observation(0, last_action={}), tools(640, 480))
        with self.assertRaises(ValueError):
            agent.feedback(first.meta["graph"]["decision_id"], 1, learn=False)
        self.assertEqual(agent.uncertainty, 0.1)

    def test_feedback_is_explicit_single_use_and_cost_aware(self):
        config = GraphConfig(explore=True, max_calls=1)
        agent, _ = self.agent(config)
        action = agent.step(observation(), tools(640, 480))
        key = action.meta["graph"]["decision_id"]
        result = agent.feedback(key, 1)
        self.assertEqual(result["updates"], 1)
        self.assertGreater(result["cost"], 0)
        self.assertLess(result["utility"], 1)
        with self.assertRaises(ValueError):
            agent.feedback(key, 1)
        agent, _ = self.agent(GraphConfig(max_calls=1))
        action = agent.step(observation(), tools(640, 480))
        with self.assertRaisesRegex(ValueError, "on-policy"):
            agent.feedback(action.meta["graph"]["decision_id"], 1)

    def test_config_round_trip_and_official_entrypoint(self):
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "graph.json"
            path.write_text(json.dumps(asdict(GraphConfig())))
            self.assertEqual(GraphConfig.load(path), GraphConfig())
        with patch.dict(
            "os.environ",
            {
                "GGA_LLM_MODEL": "Qwen/Qwen3.5-4B",
                "GGA_GRAPH_CONFIG": "",
                "GGA_GRAPH_ROUTER_PATH": "",
            },
        ):
            agent = load_agent(str(ROOT / "submission/graph_agent.py"))
        self.assertTrue(callable(agent.step))

    def test_real_http_preserves_graph_extensions_and_role_data(self):
        requests = []
        backend = RoleBackend()

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                request = json.loads(
                    self.rfile.read(int(self.headers["Content-Length"]))
                )
                requests.append(request)
                payload = json.dumps(backend.complete(request)).encode()
                self.send_response(200)
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *_):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            agent = GraphAgent(
                config=LLMConfig(
                    model="test", base_url=f"http://127.0.0.1:{server.server_port}/v1"
                )
            )
            action = agent.step(observation(), tools(640, 480))
            self.assertEqual(action.meta["source"], "llm_graph")
            self.assertEqual(len(requests), 2)
            self.assertTrue(requests[0]["chat_template_kwargs"]["enable_thinking"])
        finally:
            server.shutdown()
            server.server_close()
            thread.join()


class RouterTests(unittest.TestCase):
    def test_external_rewards_train_query_conditioned_controller(self):
        router = AdaptiveRouter(
            GraphConfig(explore=True, call_penalty=0, token_penalty=0)
        )
        features = (1.0,) + (0.0,) * (FEATURE_DIM - 1)
        before = router.select(features).probabilities[2]
        for _ in range(500):
            choice = router.select(features)
            router.update(choice, float(choice.index == 2), learning_rate=0.1)
        after = router.select(features).probabilities[2]
        self.assertGreater(after, before + 0.5)
        self.assertGreater(after, 0.9)

    def test_save_load_and_reject_mismatched_or_nonfinite_weights(self):
        config = GraphConfig(explore=True)
        router = AdaptiveRouter(config)
        choice = router.select((1.0,) + (0.0,) * (FEATURE_DIM - 1))
        router.update(choice, 1)
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "router.json"
            router.save(path)
            loaded = AdaptiveRouter(replace(config, explore=False))
            loaded.load(path)
            self.assertEqual(loaded.weights, router.weights)
            self.assertEqual(loaded.updates, 1)
            continued = AdaptiveRouter(config)
            continued.load(path)
            features = (1.0,) + (0.0,) * (FEATURE_DIM - 1)
            self.assertEqual(
                [router.select(features).index for _ in range(10)],
                [continued.select(features).index for _ in range(10)],
            )
            with self.assertRaises(ValueError):
                AdaptiveRouter(replace(config, max_calls=1)).load(path)
            value = json.loads(path.read_text())
            value["weights"][0][0] = float("nan")
            path.write_text(json.dumps(value))
            with self.assertRaises(ValueError):
                loaded.load(path)

    def test_stale_samples_cannot_update_policy_twice(self):
        router = AdaptiveRouter(GraphConfig(explore=True))
        choice = router.select((1.0,) + (0.0,) * (FEATURE_DIM - 1))
        router.update(choice, 1)
        with self.assertRaises(ValueError):
            router.update(choice, 1)


if __name__ == "__main__":
    unittest.main()
