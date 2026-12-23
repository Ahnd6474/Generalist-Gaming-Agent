"""Fresh verified success collection; separate from on-policy PPO samples."""

import argparse
import hashlib
import json
import os
import random
from collections import Counter, defaultdict
from pathlib import Path

from . import ROOT
from .graph_workflow import dump


def maze_demo(seed, out, game_id="general_maze_v1"):
    from submission.delegation import DelegationConfig
    from submission.llm_interface import LLMConfig

    from .env import BrowserEnv
    from .grounded_tool_agent import GroundedToolAgent
    from .main_action_data import record
    from .success_demonstrations import GOALS, Planner, teacher_game

    folder = out / "public-tools" / game_id / str(seed)
    folder.mkdir(parents=True, exist_ok=False)
    rows = []

    class Expert:
        delegated = False
        decisions = 0

        def __init__(self):
            self.decision_target = {
                "op": "tool",
                "name": "navigate_maze",
                "args": {"max_cells": 12},
            }

        def complete(self, request):
            role = request["metadata"]["agent_role"]
            if role != "main":
                target = {
                    "op": "return",
                    "result": {
                        "summary": "Use the available public-pixel control tool, then check the new screenshot."
                    },
                }
            elif not self.delegated and self.decisions % 3 == 0:
                self.delegated = True
                target = {
                    "op": "call",
                    "agent": "coach",
                    "task": "Recommend a safe public-pixel control strategy.",
                    "context": {},
                }
            else:
                target = self.decision_target
                self.delegated = False
                self.decisions += 1
            row = record(
                folder,
                request,
                target,
                game=game_id,
                kind="public_tool_" + target["op"],
                split="train",
                source={"seed": seed, "teacher": "public screenshot path tool"},
                proof={"success_only": True},
            )
            row["role"] = role
            rows.append(row)
            return {
                "choices": [
                    {
                        "message": {"content": json.dumps(target)},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"completion_tokens": 50, "prompt_tokens": 0},
            }

    expert = Expert()
    agent = GroundedToolAgent(
        expert,
        LLMConfig(model="scripted-public-tool-expert", max_tokens=128),
        DelegationConfig(max_calls=4, max_depth=3, max_tokens=256, max_time_s=30),
    )
    definition = (
        game_id
        if game_id == "general_maze_v1"
        else teacher_game(game_id, out / "public-teacher", (800, 900))
    )
    with BrowserEnv(definition, max_seconds=240, step_frames=4, seed=seed) as env:
        result = env.reset()
        planner = None if game_id == "general_maze_v1" else Planner(env, game_id)
        success = False
        for _ in range(1200):
            if planner is not None:
                state = planner.state()
                if planner.success(state):
                    success = True
                    break
                needs_start = (
                    not state["running"]
                    if game_id == "general_pong_v1"
                    else state["state"] in {"menu", "serve"}
                )
                expert.decision_target = (
                    {"op": "act", **planner.plan(state)["action"]}
                    if needs_start
                    else {
                        "op": "tool",
                        "name": "track_paddle",
                        "args": {"duration_ms": 5000},
                    }
                )
            if result.terminated or result.truncated:
                break
            result = env.step(agent.step(result.observation, env.tools()))
            if result.observation.last_action.get("ok") is False:
                raise ValueError("public Maze demo input rejected")
        native = result.info["reading"]
        success = (
            (native.get("details", {}).get("won") is True)
            if planner is None
            else (success or planner.success(planner.state()))
        )
        (folder / "final.jpg").write_bytes(result.observation.image)
    if success:
        for row in rows:
            row["verification"].update(
                native_event_verified=True,
                success_goal=GOALS[game_id],
            )
        (folder / "rows.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in rows)
        )
    summary = {
        "game": game_id,
        "seed": seed,
        "success": success,
        "rows": len(rows) if success else 0,
        "native_final": native,
        "teacher": "public pixel tool control; native labels for start/serve only"
        if planner is not None
        else "public pixels only",
    }
    dump(folder / "summary.json", summary)
    print(json.dumps(summary), flush=True)
    return summary


def collect(out):
    from .success_demonstrations import collect as native_collect

    out.mkdir(parents=True, exist_ok=True)
    summaries = []
    for game_index, game in enumerate(
        [
            "general_maze_v1",
            "general_breakout_v1",
            "general_pong_v1",
            "general_tower_v2",
        ]
    ):
        for offset in range(3):
            seed = 1622000 + game_index * 100 + offset
            folder = out / "native" / "episodes" / (game + "-" + str(seed))
            if (folder / "summary.json").exists():
                summary = json.loads((folder / "summary.json").read_text())
            else:
                try:
                    summary = native_collect(
                        game, seed, "train", out / "native", max_steps=1000
                    )
                except Exception as exc:  # noqa: BLE001 -- failed teachers are logged and excluded
                    summary = {
                        "game": game,
                        "seed": seed,
                        "success": False,
                        "error": repr(exc),
                    }
                    dump(folder / "summary.json", summary)
            summaries.append(summary)
            dump(
                out / "collection-state.json",
                {"status": "running", "episodes": summaries},
            )
    for seed in range(1622400, 1622403):
        folder = out / "public-tools" / "general_maze_v1" / str(seed)
        if (out / "public-maze" / str(seed) / "summary.json").exists():
            folder = out / "public-maze" / str(seed)
        if (folder / "summary.json").exists():
            summary = json.loads((folder / "summary.json").read_text())
        else:
            summary = maze_demo(seed, out)
        summaries.append(summary)
        dump(
            out / "collection-state.json", {"status": "running", "episodes": summaries}
        )
    for game_index, game in enumerate(["general_breakout_v1", "general_pong_v1"]):
        for offset in range(3 if game_index == 0 else 1):
            seed = 1622500 + game_index * 100 + offset
            folder = out / "public-tools" / game / str(seed)
            if (folder / "summary.json").exists():
                summary = json.loads((folder / "summary.json").read_text())
            else:
                summary = maze_demo(seed, out, game)
            summaries.append(summary)
            dump(
                out / "collection-state.json",
                {"status": "running", "episodes": summaries},
            )
    rows = []
    for path in sorted(out.rglob("rows.jsonl")):
        summary = json.loads((path.parent / "summary.json").read_text())
        if not summary["success"]:
            raise ValueError("failed episode retained")
        for line in path.read_text().splitlines():
            row = json.loads(line)
            row["images"] = [
                str((path.parent / name).relative_to(out)) for name in row["images"]
            ]
            rows.append(row)
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        ROOT / ".tools/models/Qwen3.5-4B", local_files_only=True
    )
    original_row_count = len(rows)
    rows = [
        r
        for r in rows
        if len(
            tokenizer.encode(
                json.dumps(r["target"], ensure_ascii=False, separators=(",", ":")),
                add_special_tokens=False,
            )
        )
        + 1
        <= 128
    ]
    # Balanced across game, role, operation and teacher type, rather than long
    # idle traces dominating the correction warmup.
    buckets = defaultdict(list)
    for row in rows:
        buckets[
            (
                row["game"],
                row["role"],
                row["target"]["op"],
                row["target"].get("name", row["target"].get("tool", "")),
                "public" in row["kind"],
            )
        ].append(row)
    rng = random.Random(1622900)
    for values in buckets.values():
        rng.shuffle(values)
    # Reserve actual successful host-tool choices before replay: otherwise
    # thousands of native teacher returns bury the new, rare tool actions.
    explicit = [r for r in rows if r["target"]["op"] == "tool"]
    rng.shuffle(explicit)
    selected = explicit[:96]
    reserved = {r["id"] for r in selected}
    for key in buckets:
        buckets[key] = [r for r in buckets[key] if r["id"] not in reserved]
    while any(buckets.values()) and len(selected) < 256:
        for key in sorted(buckets):
            if buckets[key] and len(selected) < 256:
                selected.append(buckets[key].pop())
    if len(selected) < 64 or not any(
        r["target"].get("name") == "navigate_maze" for r in selected
    ):
        raise ValueError(
            "insufficient verified corrections or missing public Maze successes"
        )
    (out / "train.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in selected)
    )
    files = [out / "train.jsonl"] + [
        out / image for row in selected for image in row["images"]
    ]
    manifest = {
        "status": "complete",
        "episodes": summaries,
        "selected_rows": len(selected),
        "all_success_rows": len(rows),
        "long_targets_excluded": original_row_count - len(rows),
        "target_token_limit": 128,
        "roles": dict(Counter(r["role"] for r in selected)),
        "games": dict(Counter(r["game"] for r in selected)),
        "seeds": sorted({r["source"]["seed"] for r in selected}),
        "files_sha256": {
            str(p.relative_to(out)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in files
        },
    }
    dump(out / "manifest.json", manifest)
    dump(out / "collection-state.json", {"status": "complete", "episodes": summaries})
    print(
        json.dumps({k: v for k, v in manifest.items() if k != "files_sha256"}),
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--maze-only", type=int)
    ap.add_argument("--public-game", default="general_maze_v1")
    args = ap.parse_args()
    os.environ.setdefault("PLAYWRIGHT_BROWSERS_PATH", str(ROOT / ".tools/playwright"))
    if args.maze_only is not None:
        maze_demo(args.maze_only, args.out, args.public_game)
    else:
        collect(args.out)


if __name__ == "__main__":
    main()
