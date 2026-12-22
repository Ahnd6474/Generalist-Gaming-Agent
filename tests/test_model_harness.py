import ast
import copy
import io
import json
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "kaggle"))
from harness_prompts import apply_variant, parse_diagnostic
from model_harness import report, run_case

import training  # noqa: F401 -- register the public protocol before imports


class HarnessTest(unittest.TestCase):
    def folder(self):
        value = tempfile.TemporaryDirectory(dir=ROOT / ".tools")
        self.addCleanup(value.cleanup)
        return Path(value.name)

    def response(self, target, finish="stop"):
        return {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(target)
                        if isinstance(target, dict)
                        else target
                    },
                    "finish_reason": finish,
                }
            ],
            "usage": {"completion_tokens": 5},
        }

    def environment(self):
        from gga.protocol import Observation, tools
        from PIL import Image

        stream = io.BytesIO()
        Image.new("RGB", (200, 160), "navy").save(stream, format="JPEG")
        obs = Observation(
            image=stream.getvalue(),
            frame=1,
            elapsed_s=0.05,
            info={
                "width": 200,
                "height": 160,
                "fps": 20,
                "remaining_s": 30,
                "controls": "Enter starts. ArrowUp moves.",
                "description": "visible game",
            },
        )

        class Environment:
            steps = 0

            def tools(self):
                return tools(200, 160)

            def step(self, action):
                self.steps += 1
                next_obs = copy.deepcopy(obs)
                next_obs.frame = 5
                next_obs.last_action = {
                    "tool": action.tool,
                    "params": action.params,
                    "ok": True,
                }
                return SimpleNamespace(
                    observation=next_obs,
                    terminated=False,
                    truncated=False,
                    info={"reading": {"state": "playing", "value": 1}},
                )

        return Environment(), obs

    def backend(self, responses):
        class Backend:
            def __init__(self):
                self.requests = []
                self.remaining = list(responses)

            def complete(self, request):
                self.requests.append(request)
                return self.remaining.pop(0)

        return Backend()

    def test_prompt_only_candidate_preserves_controls_schemas_and_generation(self):
        req = {
            "messages": [
                {"role": "system", "content": "original schemas and safety"},
                {
                    "role": "user",
                    "content": [{"type": "text", "text": "public controls"}],
                },
            ],
            "metadata": {"agent_role": "main"},
            "max_tokens": 256,
            "temperature": 0.6,
        }
        original = copy.deepcopy(req)
        changed = apply_variant(req, "action_first_v1")
        self.assertEqual(req, original)
        self.assertEqual(changed["max_tokens"], req["max_tokens"])
        self.assertEqual(changed["temperature"], req["temperature"])
        self.assertTrue(
            changed["messages"][0]["content"].startswith("original schemas and safety")
        )
        self.assertIn("MAIN never returns", changed["messages"][0]["content"])
        self.assertIn("Skip is valid", changed["messages"][0]["content"])
        req["metadata"]["agent_role"] = "critic"
        self.assertIn(
            "advisory child",
            apply_variant(req, "action_first_v1")["messages"][0]["content"],
        )
        with self.assertRaises(ValueError):
            apply_variant(req, "invented_variant")

    def test_truncation_and_unclosed_thinking_are_visible_and_never_repaired(self):
        self.assertFalse(
            parse_diagnostic(self.response('{"op":"act"}', "length"))["json_valid"]
        )
        result = parse_diagnostic(self.response("<think>still reasoning"))
        self.assertTrue(result["has_thinking_prefix"])
        self.assertIn("unclosed", result["parse_error"])
        self.assertFalse(result["json_valid"])

    def test_main_return_is_json_valid_but_runtime_fallback_not_a_model_skip(self):
        env, obs = self.environment()
        backend = self.backend(
            [self.response({"op": "return", "result": {"summary": "done"}})]
        )
        folder = self.folder() / "main-return"
        row = run_case(
            backend,
            env,
            obs,
            folder,
            phase="snapshot",
            game="pong",
            seed=1,
            variant="baseline",
        )
        self.assertEqual(row["json_valid_calls"], 1)
        self.assertEqual(row["fallback_steps"], 1)
        self.assertIn("main cannot return", row["fallback_errors"])
        self.assertEqual(env.steps, 0)
        self.assertEqual(row["action_counts"], {"skip": 1})
        calls = json.loads((folder / "calls.jsonl").read_text())
        self.assertEqual(calls["parsed"]["op"], "return")
        self.assertNotIn("data:image", json.dumps(calls["request"]))
        self.assertTrue(list((folder / "images").glob("*.jpg")))

    def test_real_graph_host_tool_child_return_and_physical_execution(self):
        env, obs = self.environment()
        backend = self.backend(
            [
                self.response({"op": "tool", "name": "vision", "args": {}}),
                self.response(
                    {
                        "op": "call",
                        "agent": "coach",
                        "task": "Recommend documented start input",
                        "context": {},
                    }
                ),
                self.response(
                    {"op": "return", "result": {"summary": "Press Enter to start"}}
                ),
                self.response(
                    {
                        "op": "act",
                        "tool": "press_key",
                        "params": {"key": "Enter", "hold_ms": 50},
                    }
                ),
            ]
        )
        folder = self.folder() / "graph-chain"
        row = run_case(
            backend,
            env,
            obs,
            folder,
            phase="play",
            game="pong",
            seed=1,
            variant="action_first_v1",
            decisions=1,
            max_calls=4,
        )
        self.assertEqual(row["model_calls"], 4)
        self.assertEqual(row["valid_decisions"], 1)
        self.assertEqual(row["accepted_non_skip_inputs"], 1)
        self.assertEqual(row["fallback_steps"], 0)
        self.assertTrue(row["started"])
        self.assertEqual(env.steps, 1)
        self.assertEqual(
            [r["metadata"]["agent_role"] for r in backend.requests],
            ["main", "main", "coach", "main"],
        )
        trace = json.loads((folder / "steps.jsonl").read_text())["trace"]
        self.assertEqual(trace["events"][0]["tool_call"]["name"], "vision")

    def test_deadline_pause_is_not_reported_as_success_or_used_for_sft(self):
        env, obs = self.environment()
        backend = self.backend([])
        root = self.folder()
        row = run_case(
            backend,
            env,
            obs,
            root / "paused",
            phase="play",
            game="pong",
            seed=1,
            variant="baseline",
            deadline=time.monotonic() - 1,
        )
        self.assertEqual(row["status"], "paused-wall-budget")
        self.assertEqual(row["model_calls"], 0)
        self.assertEqual(env.steps, 0)
        proof = report(root, [row], {"fixture_backend": True})
        self.assertFalse(proof["usable_for_sft"])
        self.assertFalse(proof["official_kaggle_score"])

    def test_report_escapes_raw_model_text(self):
        env, obs = self.environment()
        root = self.folder()
        backend = self.backend([self.response("<script>alert(1)</script>")])
        row = run_case(
            backend,
            env,
            obs,
            root / "invalid",
            phase="snapshot",
            game="pong",
            seed=1,
            variant="baseline",
        )
        report(root, [row], {"fixture_backend": True})
        page = (root / "report.html").read_text(encoding="utf-8")
        self.assertNotIn("<script>", page)
        self.assertIn("&lt;script&gt;", page)

    def test_backend_failure_is_saved_separately_from_json_parse_failure(self):
        env, obs = self.environment()

        class Broken:
            def complete(self, request):
                raise RuntimeError("fixture unavailable")

        folder = self.folder() / "backend-failure"
        row = run_case(
            Broken(),
            env,
            obs,
            folder,
            phase="snapshot",
            game="pong",
            seed=1,
            variant="baseline",
        )
        self.assertEqual(
            row["backend_errors"], {"RuntimeError: fixture unavailable": 1}
        )
        self.assertEqual(row["parse_errors"], {})
        self.assertEqual(row["fallback_steps"], 1)
        self.assertIn("fixture unavailable", (folder / "calls.jsonl").read_text())

    def test_notebook_embeds_exact_sources_and_all_cells_compile(self):
        from scripts.build_model_harness import build

        notebook = json.loads(build().read_text(encoding="utf-8"))
        for cell in notebook["cells"]:
            if cell["cell_type"] != "code":
                continue
            source = "".join(cell["source"])
            tree = ast.parse(source)
            for node in tree.body:
                if isinstance(node, ast.Assign) and any(
                    isinstance(t, ast.Name) and t.id == "SOURCES" for t in node.targets
                ):
                    for name, text in ast.literal_eval(node.value).items():
                        self.assertEqual(
                            text, (ROOT / "kaggle" / name).read_text(encoding="utf-8")
                        )
            if source.startswith("import shlex"):
                self.assertIn("model_harness.py", source)
                self.assertNotIn("torch.distributed.run", source)


if __name__ == "__main__":
    unittest.main()
