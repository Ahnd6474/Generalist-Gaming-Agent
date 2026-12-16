"""Exercise the real GGA contract and HTTP boundary without a model or GPU."""
from __future__ import annotations

import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
import threading
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "generalist-gaming-agent"))
sys.path.insert(0, str(ROOT))

from gga.agent_worker import load_agent
from gga.protocol import Observation, tools, validate
from submission.flat_agent import Agent
from submission.llm_interface import (
    BackendError, ChatCompletionsBackend, LLMConfig, parse_response,
)


def reply(decision):
    return {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps(decision)}}]}


class FakeBackend:
    def __init__(self, *responses):
        self.responses = iter(responses)
        self.requests = []

    def complete(self, request):
        self.requests.append(request)
        value = next(self.responses)
        if isinstance(value, Exception):
            raise value
        return value


def observation(elapsed=1.0, **kwargs):
    values = dict(
        image=b"current-jpeg",
        elapsed_s=elapsed,
        frame=round(elapsed * 20),
        info={"width": 640, "height": 480, "description": "Reach the exit", "controls": "Arrow keys",
              "fps": 20, "grid_frames": 4, "remaining_s": 600 - elapsed},
        held={"keys": ["ArrowLeft"], "buttons": [], "pointer": [10, 20]},
        last_action={"tool": "move", "ok": False, "error": "refused", "wall_latency_s": 0.5},
    )
    values.update(kwargs)
    return Observation(**values)


class InterfaceTests(unittest.TestCase):
    def make_agent(self, *responses, **config):
        backend = FakeBackend(*responses)
        return Agent(backend=backend, config=LLMConfig(model="test-vlm", **config)), backend

    def test_action_is_accepted_by_official_validator(self):
        decision = {"tool": "sequence", "params": {"steps": [
            {"keys": ["ArrowRight"], "duration_ms": 200},
            {"keys": [], "buttons": [], "duration_ms": 0},
        ]}, "memory": "Check the exit next", "lesson": "Use short actions"}
        agent, _ = self.make_agent(reply(decision))
        action = agent.step(observation(), tools(640, 480))
        self.assertEqual(action.tool, "sequence")
        self.assertEqual(validate(action.tool, action.params, 640, 480), decision["params"])
        self.assertEqual(agent.memory, decision["memory"])
        self.assertEqual(list(agent.lessons), [decision["lesson"]])
        self.assertEqual(action.meta["source"], "llm")

    def test_request_has_bounded_chronological_images_and_actual_execution(self):
        agent, backend = self.make_agent(reply({"tool": "skip"}), max_images=3)
        obs = observation(history=[(0.1, b"old"), (0.3, b"middle"), (0.6, b"later")],
                          frames=[(0.9, b"recent"), (1.0, b"current-jpeg")])
        agent.step(obs, tools(640, 480))
        request = backend.requests[0]
        content = request["messages"][1]["content"]
        state = json.loads(content[0]["text"])
        self.assertEqual(state["held"], obs.held)
        self.assertEqual(state["last_action"], obs.last_action)
        encoded = [part["image_url"]["url"].split(",")[1] for part in content if part["type"] == "image_url"]
        self.assertEqual([base64.b64decode(item) for item in encoded], [b"old", b"recent", b"current-jpeg"])
        self.assertNotIn("old", json.dumps(list(agent.recent)))
        self.assertNotIn("tools", request)

    def test_native_tool_mode(self):
        response = {"choices": [{"finish_reason": "tool_calls", "message": {"tool_calls": [
            {"type": "function", "function": {"name": "press_key", "arguments": '{"key":"Space"}'}},
        ]}}]}
        agent, backend = self.make_agent(response, response_mode="tools")
        action = agent.step(observation(), tools(640, 480))
        self.assertEqual(action.tool, "press_key")
        request = backend.requests[0]
        self.assertEqual(len(request["tools"]), 11)
        self.assertEqual(request["tool_choice"], "required")
        self.assertFalse(request["parallel_tool_calls"])

    def test_rejects_bad_actions_before_execution(self):
        bad_decisions = [
            {"tool": "shell", "params": {}},
            {"tool": "click", "params": {"x": 640, "y": 10}},
            {"tool": "press_key", "params": {"key": "not-a-key"}},
            {"tool": "press_key", "params": {"key": "Space", "hold_ms": -1}},
            {"tool": "skip", "params": {"extra": 1}},
            {"tool": "sequence", "params": {"steps": [{"keys": ["w"]}]}},
            {"tool": "sequence", "params": {"steps": [{"x": 10, "duration_ms": 0}]}},
            {"tool": "sequence", "params": {"steps": [{"duration_ms": 1, "duration_frames": 1}]}},
            {"tool": "skip", "params": [], "memory": "invalid"},
            {"tool": "skip", "memory": 42},
        ]
        for decision in bad_decisions:
            with self.subTest(decision=decision):
                agent, _ = self.make_agent(reply(decision))
                action = agent.step(observation(), tools(640, 480))
                self.assertEqual((action.tool, action.params), ("skip", {}))
                self.assertEqual(action.meta["source"], "llm_fallback")
                self.assertEqual(agent.memory, "")

    def test_malformed_truncated_and_parallel_responses_fall_back(self):
        invalid = [
            {},
            {"choices": [{"message": {"content": "not JSON"}}]},
            {"choices": [{"message": {"content": '{"tool":"skip","params":{"x":NaN}}'}}]},
            {"choices": [{"finish_reason": "length", "message": {"content": '{"tool":"skip"}'}}]},
            {"choices": [{"message": {"tool_calls": [{}, {}]}}]},
            {"choices": [{"message": {"content": "[]"}}]},
        ]
        for response in invalid:
            with self.subTest(response=response):
                agent, _ = self.make_agent(response)
                action = agent.step(observation(), tools(640, 480))
                self.assertEqual(action.meta["source"], "llm_fallback")

    def test_backend_failure_recovers_and_error_is_visible_next_turn(self):
        agent, backend = self.make_agent(BackendError("model server unavailable"), reply({"tool": "press_key", "params": {"key": "w"}}))
        failed = agent.step(observation(), tools(640, 480))
        self.assertEqual(failed.tool, "skip")
        result = agent.step(observation(1.2), tools(640, 480))
        state = json.loads(backend.requests[1]["messages"][1]["content"][0]["text"])
        self.assertIn("unavailable", state["interface_error"])
        self.assertEqual(result.tool, "press_key")
        self.assertEqual(agent.last_error, "")

    def test_game_reset_clears_positions_but_preserves_lessons(self):
        agent, backend = self.make_agent(
            reply({"tool": "skip", "memory": "Player at 42, 50", "lesson": "Read controls"}),
            reply({"tool": "skip"}),
        )
        agent.step(observation(10), tools(640, 480))
        agent.step(observation(0.2, last_action={}), tools(640, 480))
        context = json.loads(backend.requests[1]["messages"][1]["content"][0]["text"])
        self.assertEqual(context["memory"], "")
        self.assertEqual(context["recent_requests_not_confirmed_execution"], [])
        self.assertEqual(context["reusable_lessons"], ["Read controls"])

    def test_equal_clock_first_observation_is_new_game(self):
        agent, _ = self.make_agent(reply({"tool": "skip", "memory": "old game"}), reply({"tool": "skip"}))
        agent.step(observation(0.2, last_action={}), tools(640, 480))
        agent.step(observation(0.2, last_action={}), tools(640, 480))
        self.assertEqual(agent.memory, "")

    def test_reload_preserves_discoveries_and_marks_stale_positions(self):
        agent, backend = self.make_agent(reply({"tool": "skip", "memory": "Use arrows"}), reply({"tool": "skip"}))
        agent.step(observation(), tools(640, 480))
        agent.step(observation(2, last_action={"dropped": [{"code": "reload"}]}), tools(640, 480))
        context = json.loads(backend.requests[1]["messages"][1]["content"][0]["text"])
        self.assertEqual(context["memory"], "Use arrows")
        self.assertIn("restarted", context["interface_error"])
        self.assertEqual(context["recent_requests_not_confirmed_execution"], [])

    def test_memory_and_recent_requests_stay_bounded(self):
        agent, _ = self.make_agent(*(reply({"tool": "skip", "memory": "x" * 3000, "lesson": str(i) * 600}) for i in range(10)))
        for i in range(10):
            agent.step(observation(i + 1), tools(640, 480))
        self.assertEqual(len(agent.memory), 2000)
        self.assertEqual(len(agent.recent), 6)
        self.assertEqual(len(agent.lessons), 4)
        self.assertTrue(all(len(item) <= 500 for item in agent.lessons))

    def test_fenced_json_is_supported(self):
        response = {"choices": [{"message": {"content": '```json\n{"tool":"skip"}\n```'}}]}
        self.assertEqual(parse_response(response), {"tool": "skip"})

    def test_official_loader_accepts_entrypoint(self):
        from unittest.mock import patch
        with patch.dict("os.environ", {"GGA_LLM_MODEL": "test-vlm"}):
            agent = load_agent(str(ROOT / "submission" / "agent.py"))
        self.assertTrue(callable(agent.step))

    def test_invalid_configuration_fails_at_startup(self):
        for values in ({"model": ""}, {"timeout_s": 90}, {"timeout_s": float("nan")},
                       {"max_images": 0}, {"base_url": "file:///tmp/model"}, {"response_mode": "other"}):
            with self.subTest(values=values), self.assertRaises(ValueError):
                LLMConfig(**({"model": "test"} | values))


class HTTPBackendTests(unittest.TestCase):
    def test_actual_http_request_and_sanitized_error(self):
        captured = []

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                captured.append((self.path, self.headers.get("Authorization"), body))
                if body.get("model") == "bad":
                    self.send_response(503)
                    self.end_headers()
                    self.wfile.write(b"sensitive server details")
                else:
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(json.dumps(reply({"tool": "skip"})).encode())

            def log_message(self, *_):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(thread.join, 2)
        self.addCleanup(server.shutdown)
        config = LLMConfig(model="test", base_url=f"http://127.0.0.1:{server.server_port}/v1/", api_key="test-secret")
        backend = ChatCompletionsBackend(config)
        response = backend.complete({"model": "test", "messages": []})
        self.assertEqual(parse_response(response), {"tool": "skip"})
        self.assertEqual(captured[0][:2], ("/v1/chat/completions", "Bearer test-secret"))
        with self.assertRaisesRegex(BackendError, "^model server returned HTTP 503$"):
            backend.complete({"model": "bad"})


if __name__ == "__main__":
    unittest.main()
