# ruff: noqa: B023
# Per-case helpers run synchronously and never escape their BrowserEnv.
"""CPU GGA-lockstep conformance and small, explicitly scoped action demonstrations."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import traceback
from collections import defaultdict, deque
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
__import__("training")  # Installs the pinned harness path before gga imports.
os.environ.setdefault("PLAYWRIGHT_BROWSERS_PATH", str(ROOT / ".tools/playwright"))
from gga.protocol import Action

from training.env import BrowserEnv
from training.general_games import GAMES, prepare
from training.main_action_data import main_request, record
from training.registry import get_game


def path_to(grid, start, end):
    n = len(grid)
    q = deque([tuple(start)])
    parents = {tuple(start): None}
    dirs = [
        (0, -1, 1, "ArrowUp"),
        (1, 0, 2, "ArrowRight"),
        (0, 1, 4, "ArrowDown"),
        (-1, 0, 8, "ArrowLeft"),
    ]
    while q:
        x, y = q.popleft()
        if (x, y) == tuple(end):
            break
        for dx, dy, w, k in dirs:
            v = (x + dx, y + dy)
            if (
                0 <= v[0] < n
                and 0 <= v[1] < n
                and not grid[y][x] & w
                and v not in parents
            ):
                parents[v] = ((x, y), k)
                q.append(v)
    v = tuple(end)
    route = []
    while parents[v] is not None:
        v0, k = parents[v]
        route.append(k)
        v = v0
    return list(reversed(route))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / ".tools/general-prepare-v1")
    ap.add_argument("--only-failed", action="store_true")
    args = ap.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    prepare()
    report = {
        "status": "checking",
        "scope": "GGA BrowserEnv lockstep/input/reader checks, not Qwen game performance",
        "games": [],
        "game_pins": {},
        "new_training": False,
    }
    data_dir = out / "action-sft"
    data_dir.mkdir(exist_ok=True)
    data = {"train": [], "validation": []}
    prior = out / "readiness.json"
    retained = set()
    if args.only_failed and prior.exists():
        previous = json.loads(prior.read_text())
        (
            out
            / (
                "attempt-"
                + str(len(list(out.glob("attempt-*-readiness.json"))) + 1)
                + "-readiness.json"
            )
        ).write_text(json.dumps(previous, indent=2))
        report["games"] = [
            x
            for x in previous["games"]
            if x.get("passed") and x["game"] in (set(GAMES) | {"external_2048_v2"})
        ]
        retained = {x["game"] for x in report["games"]}
        report["game_pins"] = {
            k: v for k, v in previous["game_pins"].items() if k in retained
        }
        for split in data:
            p = data_dir / (split + ".jsonl")
            if p.exists():
                data[split] = [
                    json.loads(line)
                    for line in p.read_text().splitlines()
                    if json.loads(line)["game"] in retained
                ]

    def save():
        (out / "readiness.json").write_text(json.dumps(report, indent=2))

    save()
    for game_id in list(GAMES) + ["external_2048_v2"]:
        if game_id in retained:
            continue
        game = get_game(game_id)
        check = {"game": game_id, "seed": 961001, "passed": False}
        report["game_pins"][game_id] = {
            k: game.provenance[k] for k in ["content_id", "reader_sha256"]
        }
        try:
            for split, seed in [("train", 961001), ("validation", 962001)]:
                demos = []
                with BrowserEnv(game, max_seconds=180, step_frames=4, seed=seed) as env:
                    result = env.reset()
                    initial = dict(result.info["reading"])

                    def js(code):
                        return env._runner.run(env.browser.page.evaluate(code))

                    js(
                        "()=>{window.__ggaInputAudit=[];for(const t of ['keydown','keyup','pointerdown','pointerup'])document.addEventListener(t,e=>window.__ggaInputAudit.push({type:t,key:e.key,code:e.code,x:e.clientX,y:e.clientY}),true);}"
                    )

                    def reading():
                        return result.info["reading"]

                    def step(tool, params=None, advice=None, positive=False, box=None):
                        nonlocal result
                        before = result
                        req = (
                            main_request(
                                before.observation, env.tools(), ("coach", advice)
                            )
                            if advice
                            else None
                        )
                        result = env.step(Action(tool, params or {}))
                        assert result.info["reading"]["metric_valid"], "reader lost"
                        assert result.observation.last_action.get("ok"), (
                            result.observation.last_action
                        )
                        if positive and req:
                            target = {"op": "act", "tool": tool, "params": params or {}}
                            demos.append(
                                record(
                                    data_dir,
                                    req,
                                    target,
                                    game=game_id,
                                    kind="general_native_input_skill",
                                    split=split,
                                    source={
                                        "seed": seed,
                                        "teacher": "scripted control instruction; not optimal play",
                                        "advice_scripted": True,
                                    },
                                    proof={
                                        "native_event_verified": True,
                                        "scope": "GGA delivered input; explicit control instruction; state reader remained valid",
                                    },
                                    boxes=[box] if box else None,
                                )
                            )
                        return result

                    def skip(n):
                        for _ in range(n):
                            if result.terminated or result.truncated:
                                break
                            step("skip")

                    def center(selector):
                        b = js(
                            "()=>{const e=document.querySelector("
                            + json.dumps(selector)
                            + ");if(!e)throw Error('selector missing');const r=e.getBoundingClientRect();return {x:r.x,y:r.y,w:r.width,h:r.height}}"
                        )
                        return [
                            round(b["x"] + b["w"] / 2),
                            round(b["y"] + b["h"] / 2),
                        ], [b["x"], b["y"], b["x"] + b["w"], b["y"] + b["h"]]

                    def click(selector, advice, positive=True):
                        xy, box = center(selector)
                        return step(
                            "click",
                            {"x": xy[0], "y": xy[1], "button": "left"},
                            advice,
                            positive,
                            box,
                        )

                    (out / (game_id + "-" + split + "-initial.jpg")).write_bytes(
                        result.observation.image
                    )
                    assert initial["state"] in {"menu", "playing"} and __import__(
                        "math"
                    ).isfinite(initial["value"])
                    if game_id in [
                        "general_pong_v1",
                        "general_invaders_v1",
                        "general_target_v1",
                        "general_dive_v1",
                    ]:
                        step(
                            "press_key",
                            {"key": "Enter"},
                            "Start the game using the documented Enter key.",
                            True,
                        )
                        assert reading()["state"] == "playing"
                    if game_id == "general_pong_v1":
                        step(
                            "hold_keys",
                            {"keys": ["ArrowUp"], "duration_ms": 400},
                            "Move the left paddle upward briefly, then release.",
                            True,
                        )
                        skip(3)
                        step(
                            "key_down",
                            {"key": "ArrowDown"},
                            "Hold the paddle downward until the next decision.",
                            True,
                        )
                        skip(3)
                        step(
                            "key_up",
                            {"key": "ArrowDown"},
                            "Release the downward movement key.",
                            True,
                        )
                    elif game_id == "general_breakout_v1":
                        step(
                            "press_key",
                            {"key": "Space"},
                            "Start Breakout with Space.",
                            True,
                        )
                        step(
                            "press_key",
                            {"key": "Space"},
                            "Launch the served ball with Space.",
                            True,
                        )
                        assert reading()["details"]["phase"] == "play"
                        step(
                            "hold_keys",
                            {"keys": ["ArrowRight"], "duration_ms": 400},
                            "Move the paddle to the right briefly.",
                            True,
                        )
                        skip(3)
                    elif game_id == "general_invaders_v1":
                        step(
                            "hold_keys",
                            {"keys": ["Space", "ArrowLeft"], "duration_ms": 600},
                            "Move left while firing by holding Left and Space together.",
                            True,
                        )
                        skip(4)
                        assert reading()["state"] == "playing"
                    elif game_id == "general_gravity_v1":
                        step(
                            "press_key",
                            {"key": "Space"},
                            "Start the run with a Space tap.",
                            True,
                        )
                        step(
                            "press_key",
                            {"key": "Space"},
                            "Flip gravity once with a released Space tap.",
                            True,
                        )
                        assert reading()["state"] == "playing"
                    elif game_id == "general_maze_v1":
                        # Geometry is visible; internal grid used ONLY by this diagnostic route.
                        # Never expose it to the student or call the route a learned policy.
                        info = js("({grid,player,exit,key:arcadeKey})")
                        route = path_to(
                            info["grid"],
                            [info["player"]["x"], info["player"]["y"]],
                            info["exit"],
                        )
                        check.setdefault("path_lengths", []).append(len(route))
                        for k in route:
                            step("press_key", {"key": k})
                        assert (
                            reading()["state"] == "terminal" and reading()["value"] == 1
                        )
                    elif game_id == "general_memory_v1":
                        click(
                            ".card",
                            "Reveal the top-left face-down card to observe its icon.",
                        )
                        # Complete pairs only as a privileged termination check; NOT SFT rows.
                        cards = js(
                            "Array.from(document.querySelectorAll('.card')).map(e=>e.dataset.icon)"
                        )
                        if js("document.querySelectorAll('.flipped').length"):
                            skip(1)
                        # Flip the matching partner to the first visible card, then remaining pairs.
                        pairs = defaultdict(list)
                        for i, k in enumerate(cards):
                            pairs[k].append(i)
                        first = cards[0]
                        idx = next(i for i in pairs[first] if i != 0)
                        click(".card:nth-child(" + str(idx + 1) + ")", "", False)
                        skip(2)
                        for k, ids in pairs.items():
                            if k == first:
                                continue
                            for i in ids:
                                click(".card:nth-child(" + str(i + 1) + ")", "", False)
                            skip(1)
                        skip(5)
                        assert (
                            reading()["state"] == "terminal" and reading()["value"] == 8
                        )
                    elif game_id == "general_target_v1":
                        skip(5)
                        click(
                            ".target",
                            "Click the center of this visible circular target.",
                        )
                        assert reading()["value"] > 0
                        skip(160)
                        assert reading()["state"] == "terminal"
                    elif game_id == "general_dive_v1":
                        step(
                            "hold_keys",
                            {"keys": ["ArrowDown"], "duration_ms": 1200},
                            "Dive downward briefly to approach treasure.",
                            True,
                        )
                        skip(6)
                        low = reading()["details"]["oxygen"]
                        step(
                            "hold_keys",
                            {"keys": ["ArrowUp"], "duration_ms": 1500},
                            "Return upward to the surface to refill oxygen and bank any treasure.",
                            True,
                        )
                        skip(9)
                        assert reading()["details"]["oxygen"] > low
                        check.setdefault("oxygen", []).append(
                            [low, reading()["details"]["oxygen"]]
                        )
                    elif game_id == "general_tower_v2":
                        click("#startBtn", "Start the tower defense game.")
                        step(
                            "press_key",
                            {"key": "1"},
                            "Select an arrow tower using key 1.",
                            True,
                        )
                        before = reading()["details"]["towers"]
                        b = js(
                            "()=>{const r=document.querySelector('#game').getBoundingClientRect();return {x:r.x,y:r.y,w:r.width,h:r.height}}"
                        )
                        for fracx, fracy in [
                            (0.03, 0.04),
                            (0.1, 0.15),
                            (0.5, 0.05),
                            (0.8, 0.9),
                        ]:
                            step(
                                "click",
                                {
                                    "x": round(b["x"] + b["w"] * fracx),
                                    "y": round(b["y"] + b["h"] * fracy),
                                    "button": "left",
                                },
                            )
                            if reading()["details"]["towers"] > before:
                                break
                        assert reading()["details"]["towers"] > before, (
                            "no tower built at visible candidate cells"
                        )
                        step(
                            "press_key",
                            {"key": "n"},
                            "Launch the first enemy wave after building a tower.",
                            True,
                        )
                        assert reading()["details"]["wave"] >= 1
                    elif game_id == "general_mines_v1":
                        click(
                            ".cell",
                            "Reveal the first safe cell to begin reading clues.",
                        )
                        assert reading()["value"] > 0
                    elif game_id == "general_laser_v1":
                        click("#startBtn", "Start the mirror routing puzzle.")
                        b = js(
                            "()=>{const r=document.querySelector('#c').getBoundingClientRect();return {x:r.x,y:r.y,w:r.width,h:r.height}}"
                        )
                        for col, row in [(4, 1), (4, 4)]:
                            step(
                                "click",
                                {
                                    "x": round(b["x"] + b["w"] * (col + 0.5) / 6),
                                    "y": round(b["y"] + b["h"] * (row + 0.5) / 6),
                                    "button": "left",
                                },
                            )
                        assert reading()["value"] == 1
                    elif game_id == "external_2048_v2":
                        for k in [
                            "ArrowLeft",
                            "ArrowDown",
                            "ArrowLeft",
                            "ArrowRight",
                            "ArrowUp",
                            "ArrowLeft",
                        ]:
                            if result.terminated:
                                break
                            step("press_key", {"key": k})
                        assert reading()["value"] > 0
                    events = js("window.__ggaInputAudit")
                    assert events, "no native input events received"
                    assert all(
                        "reading" not in part
                        for m in (demos[0]["messages"] if demos else [])
                        if isinstance(m.get("content"), list)
                        for part in m["content"]
                        if isinstance(part, dict)
                    )
                    check.setdefault("cases", []).append(
                        {
                            "split": split,
                            "seed": seed,
                            "initial": initial,
                            "after": dict(reading()),
                            "event_count": len(events),
                            "terminal_checked": result.terminated,
                            "demos": len(demos),
                        }
                    )
                    (out / (game_id + "-" + split + "-after.jpg")).write_bytes(
                        result.observation.image
                    )
                    if demos:
                        data[split] += demos
                    # Reset is a new browser/context with a clean held-key and localStorage state.
                    fresh = env.reset(seed=seed)
                    assert (
                        fresh.info["reading"]["state"] in {"menu", "playing"}
                        and not fresh.observation.held["keys"]
                    )
                    check["reset_verified"] = True
            check["passed"] = True
        except Exception:  # noqa: BLE001 -- preserve a per-game diagnostic failure
            check["error"] = traceback.format_exc()[-2500:]
        report["games"].append(check)
        save()
        print(json.dumps(check), flush=True)
    # Prevent exact screenshot leakage; repeated static menu screens are not a validation set.
    train_images = {im for row in data["train"] for im in row["images"]}
    data["validation"] = [
        row
        for row in data["validation"]
        if not train_images.intersection(row["images"])
    ]
    for split, values in data.items():
        (data_dir / (split + ".jsonl")).write_text(
            "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in values)
        )
    manifest = {
        "status": "ready" if all(x["passed"] for x in report["games"]) else "failed",
        "scope": "input-skill SFT preparation, not optimal trajectories; diagnostic oracle solves excluded",
        "counts": {k: len(v) for k, v in data.items()},
        "files_sha256": {},
        "image_overlap": 0,
        "game_coverage": {k: sorted({r["game"] for r in v}) for k, v in data.items()},
    }
    for name in ["train.jsonl", "validation.jsonl"]:
        manifest["files_sha256"][name] = hashlib.sha256(
            (data_dir / name).read_bytes()
        ).hexdigest()
    for values in data.values():
        for row in values:
            for image in row["images"]:
                manifest["files_sha256"][image] = hashlib.sha256(
                    (data_dir / image).read_bytes()
                ).hexdigest()
    (data_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    report["sft_manifest"] = str(data_dir / "manifest.json")
    report["status"] = (
        "ready" if all(x["passed"] for x in report["games"]) else "failed"
    )
    report["native_terminal_case_count"] = sum(
        c["terminal_checked"] for x in report["games"] for c in x.get("cases", [])
    )
    save()
    if report["status"] != "ready":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
