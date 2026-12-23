"""Verified Tower control chains, explicit pointer holds and retention replay.

Tower labels may use native teacher state in isolated copies. Asteroid holds
use documented controls and ordinary geometry only. PPO never reads this data.
"""

import argparse
import collections
import hashlib
import json
import math
import os
import random
from pathlib import Path

from . import ROOT
from .graph_workflow import dump


class Expert:
    def __init__(self, folder, game, seed, split):
        self.folder, self.game, self.seed, self.split = folder, game, seed, split
        self.rows = []
        self.target = None
        self.reason = ""
        self.kind = ""
        self.decision = 0
        self.called = False

    def complete(self, request):
        from .main_action_data import record

        role = request["metadata"]["agent_role"]
        if role == "main" and self.decision % 8 == 0 and not self.called:
            self.called = True
            value = {
                "op": "call",
                "agent": ["coach", "skill", "critic"][(self.decision // 8) % 3],
                "task": "Recommend the next documented input from the visible scene, then return it to main.",
                "context": {},
            }
        elif role != "main":
            value = {
                "op": "return",
                "result": {"summary": self.reason, "action": self.target},
            }
        else:
            value = self.target
        row = record(
            self.folder,
            request,
            value,
            game=self.game,
            kind=self.kind + "_" + value["op"],
            split=self.split,
            source={
                "seed": self.seed,
                "decision": self.decision,
                "teacher": "native Tower planner"
                if self.game == "general_tower_v2"
                else "documented public pointer/movement program",
            },
            proof={"retained_only_on_verified_native_success": True},
        )
        row["role"] = role
        self.rows.append(row)
        return {
            "choices": [
                {
                    "message": {"content": json.dumps(value, separators=(",", ":"))},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "completion_tokens": len(json.dumps(value)) // 4,
                "prompt_tokens": 0,
            },
        }


def tower(seed, viewport, out, split="train"):
    from submission.delegation import DelegationConfig
    from submission.llm_interface import LLMConfig

    from .behavior_feedback import CorrectedDelegatingAgent
    from .env import BrowserEnv
    from .success_demonstrations import Planner, teacher_game

    game_id = "general_tower_v2"
    folder = out / "episodes" / (game_id + "-" + str(seed))
    if (folder / "summary.json").exists():
        return json.loads((folder / "summary.json").read_text())
    folder.mkdir(parents=True, exist_ok=True)
    game = teacher_game(game_id, out, viewport)
    expert = Expert(folder, game_id, seed, split)
    agent = CorrectedDelegatingAgent(
        expert,
        LLMConfig(model="verified-tower-expert", max_tokens=128),
        DelegationConfig(max_calls=3, max_depth=3, max_tokens=384, max_time_s=30),
    )
    events = []
    with BrowserEnv(game, seed=seed, max_seconds=180, step_frames=20) as env:
        result = env.reset()
        planner = Planner(env, game_id)
        deferred_select = None
        for step in range(180):
            state = planner.state()
            if planner.success(state) or result.terminated or result.truncated:
                break
            from .success_demonstrations import tap

            if deferred_select is not None:
                plan, deferred_select = deferred_select, None
            else:
                plan = planner.plan(state)
                proposed = plan["action"]
                proposed_keys = proposed.get("params", {}).get("key")
                if proposed["tool"] == "sequence":
                    proposed_keys = next(
                        (
                            key
                            for item in proposed["params"]["steps"]
                            for key in item.get("keys", [])
                        ),
                        None,
                    )
                if proposed_keys == "1":
                    deferred_select = plan
                    plan = {
                        "action": tap("Escape"),
                        "reason": "Cancel any prior placement before selecting the arrow tower afresh.",
                        "memory": None,
                        "box": None,
                    }
            action = plan["action"]
            pressed = action.get("params", {}).get("key")
            if action["tool"] == "sequence":
                pressed = next(
                    (
                        key
                        for item in action["params"]["steps"]
                        for key in item.get("keys", [])
                    ),
                    None,
                )
            if not state["started"]:
                kind = "tower_start"
            elif pressed == "Escape":
                kind = "tower_cancel_previous_selection"
            elif pressed == "1":
                kind = "tower_select"
            elif action["tool"] == "click":
                kind = "tower_place"
            elif pressed in {"n", "N"}:
                kind = "tower_wave"
            else:
                kind = "tower_productive_wait"
            expert.target, expert.reason, expert.kind = (
                {"op": "act", **action},
                plan["reason"],
                kind,
            )
            expert.decision, expert.called = step, False
            previous = len(expert.rows)
            actual = agent.step(result.observation, env.tools())
            if actual.meta.get("source") != "delegating_agent":
                raise ValueError(
                    "Tower teacher did not execute the prescribed graph action"
                )
            result = env.step(actual)
            if not result.observation.last_action.get("ok"):
                raise ValueError("Tower teacher input rejected")
            after = planner.state()
            with (folder / "steps-debug.jsonl").open("a") as debug:
                debug.write(
                    json.dumps(
                        {
                            "step": step,
                            "kind": kind,
                            "planned": action,
                            "actual": {"tool": actual.tool, "params": actual.params},
                            "before": state,
                            "after": after,
                        }
                    )
                    + "\n"
                )
            if (
                kind == "tower_place"
                and len(after["towers"]) != len(state["towers"]) + 1
            ):
                raise ValueError("Tower placement did not add a native tower")
            if kind == "tower_wave" and after["wave"] != state["wave"] + 1:
                raise ValueError("Tower wave key did not start a native wave")
            if kind == "tower_start" and not after["started"]:
                raise ValueError("Tower Start click failed")
            for row in expert.rows[previous:]:
                row["verification"].update(
                    kind=kind,
                    native_input_ok=True,
                    towers_before=len(state["towers"]),
                    towers_after=len(after["towers"]),
                    wave_before=state["wave"],
                    wave_after=after["wave"],
                )
            if kind == "tower_productive_wait" and step % 5:
                del expert.rows[previous:]
            events.append(
                {
                    "step": step,
                    "kind": kind,
                    "towers": len(after["towers"]),
                    "wave": after["wave"],
                    "kill_points": after["kill_points"],
                }
            )
        final = planner.state()
        success = planner.success(final)
        native = result.info["reading"]
        (folder / "final.jpg").write_bytes(result.observation.image)
    if success:
        for row in expert.rows:
            row["verification"].update(
                native_event_verified=True,
                success_goal="Start, select, place verified towers and clear two native waves with at least18 lives and positive kills",
            )
        (folder / "rows.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in expert.rows)
        )
    summary = {
        "game": game_id,
        "seed": seed,
        "split": split,
        "viewport": list(viewport),
        "success": success,
        "rows": len(expert.rows) if success else 0,
        "native_final": native,
        "steps": len(events),
        "events": events,
        "teacher_state_in_student_messages": False,
    }
    dump(folder / "summary.json", summary)
    print(json.dumps({k: v for k, v in summary.items() if k != "events"}), flush=True)
    return summary


def asteroid(seed, out, split="train"):
    from submission.delegation import DelegationConfig
    from submission.llm_interface import LLMConfig

    from .env import BrowserEnv
    from .grounded_tool_agent import GroundedToolAgent
    from .registry import get_game
    from .startup_data import teacher_action

    game = get_game("asteroid_capitalist")
    folder = out / "episodes" / (game.spec.id + "-" + str(seed))
    if (folder / "summary.json").exists():
        return json.loads((folder / "summary.json").read_text())
    folder.mkdir(parents=True, exist_ok=True)
    expert = Expert(folder, game.spec.id, seed, split)
    agent = GroundedToolAgent(
        expert,
        LLMConfig(model="public-hold-expert", max_tokens=128),
        DelegationConfig(max_calls=3, max_depth=3, max_tokens=384, max_time_s=30),
    )
    with BrowserEnv(game, seed=seed, max_seconds=36, step_frames=20) as env:
        result = env.reset()
        for step in range(35):
            reading = result.info["reading"]
            if (
                result.terminated
                or result.truncated
                or (
                    (reading.get("value") or 0) >= 100
                    and (reading.get("details", {}).get("lives") or 0) >= 6
                )
            ):
                break
            # Native reader is used to choose/verify a teacher label, never put
            # in the student request. Aim coordinates use ordinary viewport only.
            if result.info["reading"]["state"] == "menu":
                expert.target = teacher_action(game.spec.id)
                expert.kind, expert.reason = (
                    "asteroid_start",
                    "Click the visible Play button.",
                )
            else:
                width, height = game.spec.viewport
                angle = step * 0.4 + (seed % 4) * 0.12
                expert.target = {
                    "op": "tool",
                    "name": "hold_pointer",
                    "args": {
                        "x": round(width * (0.5 + 0.4 * math.cos(angle))),
                        "y": round(height * (0.5 + 0.4 * math.sin(angle))),
                        "button": "left",
                        "keys": [
                            ["ArrowUp"],
                            ["ArrowRight"],
                            ["ArrowDown"],
                            ["ArrowLeft"],
                        ][(step // 8) % 4],
                        "duration_ms": 3000,
                    },
                }
                expert.kind, expert.reason = (
                    "asteroid_fire_move",
                    "Aim, hold the documented left mouse button to fire and move with a documented arrow key.",
                )
            expert.decision, expert.called = step, False
            result = env.step(agent.step(result.observation, env.tools()))
            if not result.observation.last_action.get("ok"):
                raise ValueError("Asteroid teacher input rejected")
        # Explicit release is an available interrupt, exercised through the real
        # toolbox and native input scheduler and recorded as an SFT expert label.
        from .main_action_data import record

        agent.stack[
            -1
        ].task = "Release all held keys and mouse buttons now for a requested control interruption."
        request = agent.build_agent_request(
            result.observation, env.tools(), agent.stack[-1], 0
        )
        target = {"op": "tool", "name": "release_inputs", "args": {}}
        release_row = record(
            folder,
            request,
            target,
            game=game.spec.id,
            kind="asteroid_release_interrupt_task",
            split=split,
            source={
                "seed": seed,
                "decision": 36,
                "teacher": "explicit native input release",
            },
            proof={"retained_only_on_verified_native_success": True},
        )
        _, action = agent.toolbox.call("release_inputs", {}, result.observation)
        if not result.terminated and not result.truncated:
            result = env.step(action)
            if result.observation.held["keys"] or result.observation.held["buttons"]:
                raise ValueError("native inputs remained held after release")
            expert.rows.append(release_row)
        native = result.info["reading"]
        success = (native.get("value") or 0) >= 100 and (
            native.get("details", {}).get("lives") or 0
        ) >= 6
        (folder / "final.jpg").write_bytes(result.observation.image)
    if success:
        for row in expert.rows:
            row["verification"].update(
                native_event_verified=True,
                success_goal="Score at least100 with at least6 lives using documented mouse fire and movement",
            )
        (folder / "rows.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in expert.rows)
        )
    summary = {
        "game": game.spec.id,
        "seed": seed,
        "split": split,
        "success": success,
        "rows": len(expert.rows) if success else 0,
        "native_final": native,
        "teacher_state_in_student_messages": False,
    }
    dump(folder / "summary.json", summary)
    print(json.dumps(summary), flush=True)
    return summary


def spread(rows, count, rng):
    buckets = collections.defaultdict(list)
    for row in rows:
        buckets[(row["kind"], row["role"], row["source"]["seed"])].append(row)
    for values in buckets.values():
        rng.shuffle(values)
    chosen = []
    while any(buckets.values()) and len(chosen) < count:
        for key in sorted(buckets):
            if buckets[key] and len(chosen) < count:
                chosen.append(buckets[key].pop())
    return chosen


def select_actions(game, rows, quota, rng):
    direct = lambda row: (
        row["role"] == "main" and row["target"]["op"] in {"act", "tool"}
    )
    if game == "asteroid_capitalist":
        rules = [
            (112, lambda r: direct(r) and r["target"].get("name") == "hold_pointer"),
            (16, lambda r: r["kind"] == "asteroid_start_act"),
            (8, lambda r: r["kind"] == "asteroid_release_interrupt_task"),
            (12, lambda r: r["target"]["op"] == "call"),
            (12, lambda r: r["target"]["op"] == "return"),
        ]
    else:
        physical = round(quota * (0.8 if game == "general_tower_v2" else 0.75))
        internal = (quota - physical) // 2
        rules = [
            (physical, direct),
            (internal, lambda r: r["target"]["op"] == "call"),
            (quota - physical - internal, lambda r: r["target"]["op"] == "return"),
        ]
    chosen = []
    for count, predicate in rules:
        chosen += spread([r for r in rows if predicate(r)], count, rng)
    used = {id(r) for r in chosen}
    chosen += spread([r for r in rows if id(r) not in used], quota - len(chosen), rng)
    if game in {"general_tower_v2", "asteroid_capitalist"} and sum(
        direct(r) for r in chosen
    ) < 0.75 * len(chosen):
        raise ValueError("internal calls dominate executed-action corrections: " + game)
    if (
        game == "asteroid_capitalist"
        and sum(r["target"].get("name") == "hold_pointer" for r in chosen) < 100
    ):
        raise ValueError("insufficient explicit firing examples")
    return chosen


def build(out, source=None):
    from transformers import AutoTokenizer

    selected = []
    groups = collections.defaultdict(list)
    proofs = []
    raw_root = out if source is None else source
    for path in sorted(raw_root.rglob("rows.jsonl")):
        summary = json.loads((path.parent / "summary.json").read_text())
        if summary["game"] == "asteroid_capitalist" and summary["seed"] < 1661120:
            continue  # Preserve early failed collection attempts outside this curriculum.
        proofs.append(summary)
        if not summary["success"]:
            continue
        for line in path.read_text().splitlines():
            row = json.loads(line)
            row["_source_images"] = [path.parent / name for name in row["images"]]
            groups[row["game"]].append(row)
    replay = ROOT / ".tools/local-delta-v2/success"
    manifest = json.loads((replay / "manifest.json").read_text())
    for name, digest in manifest["files_sha256"].items():
        if hashlib.sha256((replay / name).read_bytes()).hexdigest() != digest:
            raise ValueError("retention replay changed")
    for line in (replay / "train.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row["game"] not in {
            "general_pong_v1",
            "general_maze_v1",
            "general_breakout_v1",
        }:
            continue
        row["_source_images"] = [replay / name for name in row["images"]]
        groups[row["game"]].append(row)
    tokenizer = AutoTokenizer.from_pretrained(
        ROOT / ".tools/models/Qwen3.5-4B", local_files_only=True
    )
    quotas = {
        "general_tower_v2": 240,
        "asteroid_capitalist": 160,
        "general_memory_v1": 128,
        "general_target_v1": 32,
        "general_pong_v1": 32,
        "general_maze_v1": 32,
        "general_breakout_v1": 16,
    }
    rng = random.Random(1662900)
    for game, quota in quotas.items():
        eligible = []
        for row in groups[game]:
            if row["split"] != "train":
                continue
            n = (
                len(
                    tokenizer.encode(
                        json.dumps(row["target"], separators=(",", ":")),
                        add_special_tokens=False,
                    )
                )
                + 1
            )
            if n > 128:
                continue
            eligible.append(row)
        chosen = select_actions(game, eligible, quota, rng)
        if len(chosen) < min(16 if game == "general_breakout_v1" else 32, quota):
            raise ValueError("insufficient verified data for " + game)
        selected.extend(chosen)
    rng.shuffle(selected)
    for row in selected:
        images = []
        for path in row.pop("_source_images"):
            data = path.read_bytes()
            name = "images/" + hashlib.sha256(data).hexdigest() + ".jpg"
            target = out / name
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                target.write_bytes(data)
            images.append(name)
        row["images"] = images
    (out / "train.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in selected)
    )
    files = [out / "train.jsonl"] + [
        out / image for row in selected for image in row["images"]
    ]
    result = {
        "status": "complete",
        "selected_rows": len(selected),
        "games": dict(collections.Counter(r["game"] for r in selected)),
        "roles": dict(collections.Counter(r["role"] for r in selected)),
        "kinds": dict(collections.Counter(r["kind"] for r in selected)),
        "seeds": sorted({r["source"]["seed"] for r in selected}),
        "episodes": proofs,
        "files_sha256": {
            str(path.relative_to(out)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in files
        },
    }
    dump(out / "manifest.json", result)
    print(
        json.dumps(
            {k: v for k, v in result.items() if k not in {"files_sha256", "episodes"}}
        ),
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--source", type=Path)
    ap.add_argument(
        "--phase", choices=["tower", "asteroid", "replay", "build"], required=True
    )
    args = ap.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("PLAYWRIGHT_BROWSERS_PATH", str(ROOT / ".tools/playwright"))
    if args.phase == "tower":
        for index in range(12):
            tower(
                1661000 + index,
                [(800, 900), (960, 900), (800, 1000), (1024, 900)][index % 4],
                out,
            )
    elif args.phase == "asteroid":
        for seed in range(1661120, 1661136):
            asteroid(seed, out)
    elif args.phase == "replay":
        from .success_demonstrations import collect

        for game, seed_start in [
            ("general_memory_v1", 1661200),
            ("general_target_v1", 1661300),
        ]:
            for seed in range(seed_start, seed_start + 4):
                folder = out / "episodes" / (game + "-" + str(seed))
                if not (folder / "summary.json").exists():
                    collect(game, seed, "train", out, max_steps=1000)
    else:
        build(out, args.source)


if __name__ == "__main__":
    main()
