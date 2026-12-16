"""Scripted public-pixel tracking demonstrations; no game state enters the teacher."""

from __future__ import annotations

import argparse
import importlib
import json
import os
import pathlib
import time

importlib.import_module("training")
from gga.protocol import EpisodeEnded

from submission.llm_interface import LLMConfig
from training import ROOT
from training.env import TrainingBrowser
from training.graph_workflow import append, dump, public_obs, sft_request
from training.grounded_tool_agent import GroundedToolAgent
from training.registry import get_game
from training.runtime_rollout import fresh_after_effect
from training.success_sft_eval import RegisteredGameShell


class TrackingTeacher:
    def __init__(self, out):
        self.out = out
        self.calls = 0
        self.labels = []
        self.last_tracking = False

    def complete(self, request):
        controls = ""
        state = {}
        returned = []
        for message in request["messages"]:
            content = message.get("content", [])
            if not isinstance(content, list):
                continue
            for part in content:
                if part.get("type") != "text":
                    continue
                try:
                    value = json.loads(part["text"])
                except ValueError:
                    continue
                if not isinstance(value, dict):
                    continue
                if "game" in value:
                    controls = value["game"].get("controls", "")
                if "public_tool_state" in value:
                    state = value["public_tool_state"]
                if "active_agent" in value:
                    returned = value.get("returned_results", [])
        start_key = (
            "Enter"
            if "enter starts" in controls.lower()
            else ("Space" if "space starts" in controls.lower() else None)
        )
        no_motion = any(
            x.get("tool") == "track_paddle"
            and x.get("result", {}).get("status") == "no_motion_observed"
            for x in returned[-1:]
        )
        if self.calls == 0 or (no_motion and self.last_tracking):
            if not start_key:
                raise ValueError("no public start/serve key")
            target = {
                "op": "act",
                "tool": "press_key",
                "params": {"key": start_key, "hold_ms": 50},
            }
        elif state.get("paddle_tracking_available"):
            target = {
                "op": "tool",
                "name": "track_paddle",
                "args": {"duration_ms": 10000},
            }
        else:
            target = {"op": "act", "tool": "skip", "params": {}}
        self.last_tracking = target.get("name") == "track_paddle"
        self.calls += 1
        row = {
            **sft_request(self.out, request),
            "target": target,
            "role": request["metadata"]["agent_role"],
            "call": self.calls,
        }
        self.labels.append(row)
        append(self.out / "teacher-calls.jsonl", row)
        return {"choices": [{"message": {"content": json.dumps(target)}}]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", default="general_pong_v1")
    ap.add_argument("--seed", type=int, default=1231000)
    ap.add_argument("--seconds", type=int, default=25)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    args = ap.parse_args()
    os.chdir(ROOT)
    os.environ["PLAYWRIGHT_BROWSERS_PATH"] = str(ROOT / ".tools/playwright")
    os.environ["GGA_SEED"] = str(args.seed)
    args.out.mkdir(parents=True, exist_ok=False)
    definition = get_game(args.game)
    g = RegisteredGameShell(args.game)
    g.spec, g.reader = definition.spec, definition.reader
    g._browser = TrainingBrowser(definition, args.seed)
    backend = TrackingTeacher(args.out)
    agent = GroundedToolAgent(backend, LLMConfig(model="scripted-public-pixels"))
    rows = []
    started = time.time()
    try:
        g.initialize({"minutes": args.seconds / 60, "wall_s": args.seconds + 90})
        obs = g.get_observation()
        for step in range(512):
            if g.is_terminal() or obs.info.get("remaining_s") == 0:
                break
            source = public_obs(args.out, obs)
            action = agent.step(obs, g.tools())
            if g.is_terminal():
                break
            execution = g.handle_tool(action.tool, action.params)
            post = fresh_after_effect(g, execution, 4)
            g.get_score()
            row = {
                "step": step,
                "observation": source,
                "post_observation": public_obs(args.out, post),
                "action": {
                    "tool": action.tool,
                    "params": action.params,
                    "meta": action.meta,
                },
                "execution": execution,
                "reading": dict(g.reading or {}),
            }
            rows.append(row)
            append(args.out / "transitions.jsonl", row)
            obs = post
    except EpisodeEnded:
        pass
    finally:
        g.stop()
    report = {
        "status": "complete" if not g.driver_error else "failed",
        "mode": "scripted public-pixel tracking, NOT Qwen performance",
        "game": args.game,
        "seed": args.seed,
        "seconds": args.seconds,
        "wall_s": time.time() - started,
        "raw_best": g.best_value,
        "score": g.get_score(),
        "driver_error": g.driver_error,
        "last_reading": dict(g.reading or {}),
        "steps": len(rows),
        "tracker_steps": sum(
            r["action"]["meta"].get("source") == "host_tool_paddle_track" for r in rows
        ),
        "calls": len(backend.labels),
        "actor_private_state": False,
    }
    dump(args.out / "summary.json", report)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
