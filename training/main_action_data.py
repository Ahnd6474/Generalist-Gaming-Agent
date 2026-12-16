"""Main post-return action supervision from verified public screenshots only."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import io
import json
import random
from collections import Counter

import numpy as np
from gga.protocol import Action
from PIL import Image
from playwright.async_api import async_playwright

from submission.delegation import DelegationConfig
from submission.llm_interface import LLMConfig

from .behavior_feedback import CorrectedDelegatingAgent
from .env import BrowserEnv
from .graph_workflow import append, dump, sft_request
from .point_head import at_path, pointer_slots
from .startup_data import teacher_action, verified_case


def main_request(obs, tools, advice=None, *, recent=()):
    agent = CorrectedDelegatingAgent(
        None,
        LLMConfig(model="Qwen/Qwen3.5-4B", max_tokens=96, max_images=1),
        DelegationConfig(),
    )
    agent._reset()
    agent.recent.extend(recent)
    frame = agent.stack[0]
    if advice:
        frame.inbox.append(
            {
                "agent": advice[0],
                "frame_id": 2,
                "result": {"summary": advice[1]},
                "host_generated": False,
            }
        )
    req = agent.build_agent_request(obs, tools, frame, 0)
    req["metadata"] = {"agent_role": "main"}
    return req


def record(out, request, target, *, game, kind, split, source, proof, boxes=None):
    row = {
        **sft_request(out, request),
        "role": "main",
        "target": target,
        "game": game,
        "kind": kind,
        "split": split,
        "source": source,
        "verification": proof,
    }
    row["points"] = []
    boxes = boxes or []
    for i, slot in enumerate(pointer_slots(target)):
        params = at_path(target, slot[0])
        row["points"].append(
            {
                "path": list(slot[0]),
                "keys": list(slot[1:]),
                "xy": [params[slot[1]], params[slot[2]]],
                "box": boxes[i] if i < len(boxes) else None,
            }
        )
    row["id"] = hashlib.sha256(
        json.dumps(
            {k: row[k] for k in ["messages", "images", "target"]},
            sort_keys=True,
        ).encode()
    ).hexdigest()
    return row


async def synthetic(out, train_count=384, val_count=96):
    from gga.protocol import tools

    from .prepare_behavior_compat import observation

    rows = {"train": [], "validation": []}
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True, args=["--no-sandbox"])
        page = await browser.new_page()
        for split, count, seed in [
            ("train", train_count, 916000),
            ("validation", val_count, 917000),
        ]:
            rng = random.Random(seed)
            for i in range(count):
                width, height = rng.choice(
                    [(640, 640), (960, 720), (1600, 900), (1600, 1000)]
                )
                await page.set_viewport_size({"width": width, "height": height})
                mode = i % 8
                x, y = (
                    rng.randrange(width // 6, 5 * width // 6),
                    rng.randrange(height // 4, 4 * height // 5),
                )
                bw, bh = max(90, width // 6), max(42, height // 12)
                left, top = (
                    min(width - bw - 5, max(5, x - bw // 2)),
                    min(height - bh - 5, max(5, y - bh // 2)),
                )
                x, y = left + bw // 2, top + bh // 2
                if mode < 4:
                    label = rng.choice(["PLAY", "START", "CONTINUE", "RESUME"])
                    body = f'<button id="target" style="position:absolute;left:{left}px;top:{top}px;width:{bw}px;height:{bh}px;font:26px sans-serif">{label}</button>'
                    controls = (
                        f"Left-click the visible {label} button. Ignore other buttons."
                    )
                    target = {
                        "op": "act",
                        "tool": "click",
                        "params": {"x": x, "y": y, "button": "left"},
                    }
                    advice = f"Select the visible {label} button to continue."
                    kind = "post_return_button"
                elif mode < 6:
                    body = f'<div id="target" style="position:absolute;left:{left}px;top:{top}px;width:{bw}px;height:{bh}px;background:#d43943;border-radius:50%"></div>'
                    controls = "Aim at the red target and keep the left mouse button held while planning the next action. Space does not fire."
                    target = {
                        "op": "act",
                        "tool": "sequence",
                        "params": {
                            "steps": [
                                {
                                    "x": x,
                                    "y": y,
                                    "buttons": ["left"],
                                    "keys": [],
                                    "duration_ms": 600,
                                },
                            ]
                        },
                    }
                    advice = "Aim at the red target and keep left mouse held so firing continues during the next decision."
                    kind = "post_return_fire"
                elif mode == 6:
                    key = rng.choice(
                        ["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown"]
                    )
                    body = f'<h2 style="padding:100px">Move with {key}</h2>'
                    controls = f"Move using {key}, held for a short interval."
                    target = {
                        "op": "act",
                        "tool": "press_key",
                        "params": {"key": key, "hold_ms": 300},
                    }
                    advice = f"Use the documented movement key {key}, not a key from another game."
                    kind = "post_return_keyboard"
                else:
                    body = '<h2 style="padding:100px">Program running successfully. Keep its held input.</h2>'
                    controls = "The current input program is productive; use skip to let it continue."
                    target = {"op": "act", "tool": "skip", "params": {}}
                    advice = "The running input is effective. Preserve it with skip."
                    kind = "post_return_productive_skip"
                bg = rng.choice(["#101923", "#e2e7e9", "#293b32", "#2d2943"])
                html = f'<html><body style="margin:0;background:{bg};color:#8295ac;font:22px sans-serif"><p>Action training {split} {i}</p>{body}<button style="position:absolute;left:10px;bottom:10px">SETTINGS</button><script>window.accepted=0;document.addEventListener("pointerdown",e=>{{if(e.target.id==="target")window.accepted++;}});document.addEventListener("keydown",e=>window.lastkey=e.key);</script></body></html>'
                await page.set_content(html, wait_until="load")
                image = await page.screenshot(type="jpeg", quality=92)
                if mode < 6:
                    await page.mouse.move(x, y)
                    await page.mouse.down()
                    await page.mouse.up()
                    assert await page.evaluate("window.accepted===1")
                    box = [left, top, left + bw, top + bh]
                elif mode == 6:
                    await page.keyboard.press(key)
                    assert await page.evaluate("window.lastkey") == key
                    box = None
                else:
                    box = None
                info = {
                    "description": "Execute the displayed task.",
                    "controls": controls,
                    "width": width,
                    "height": height,
                    "remaining_s": 60,
                    "fps": 20,
                    "grid_frames": 4,
                    "watchdog_frames": 200,
                    "max_keys": 8,
                    "max_steps": 200,
                }
                obs = observation(image, info)
                if mode == 7:
                    obs.held = {"keys": ["ArrowRight"], "buttons": [], "pointer": None}
                    obs.program = [
                        {
                            "keys": ["ArrowRight"],
                            "buttons": [],
                            "x": None,
                            "y": None,
                            "start_frame": 0,
                            "end_frame": 40,
                        }
                    ]
                    obs.program_left_s = 1.8
                    obs.last_action = {"tool": "sequence", "ok": True, "frame": 0}
                # Both immediate and post-return contexts; never insert xy/boxes into advice.
                context = (
                    None if i % 5 == 0 else (rng.choice(["coach", "critic"]), advice)
                )
                req = main_request(obs, tools(width, height), context)
                rows[split].append(
                    record(
                        out,
                        req,
                        target,
                        game="synthetic_ui",
                        kind=kind,
                        split=split,
                        source={
                            "seed": seed,
                            "index": i,
                            "advisor_present": context is not None,
                        },
                        proof={
                            "native_event_verified": mode < 7,
                            "productive_skip_contract": mode == 7,
                            "scope": "synthetic event/declared running-program contract",
                        },
                        boxes=[box] if box else [],
                    )
                )
        await browser.close()
    return rows


def red_targets(image):
    a = np.asarray(Image.open(io.BytesIO(image)).convert("RGB")).astype(np.float32)
    h, w = a.shape[:2]
    mask = (
        (a[:, :, 0] > 105)
        & (a[:, :, 0] > 1.4 * a[:, :, 1])
        & (a[:, :, 0] > 1.18 * a[:, :, 2])
    )
    mask[:100] = False
    mask[h - 100 :] = False
    cell = 16
    hh, ww = h // cell, w // cell
    counts = mask[: hh * cell, : ww * cell].reshape(hh, cell, ww, cell).sum((1, 3))
    active = set(map(tuple, np.argwhere(counts >= 3)))
    components = []
    while active:
        start = active.pop()
        stack = [start]
        items = [start]
        while stack:
            cy, cx = stack.pop()
            for dy in [-1, 0, 1]:
                for dx in [-1, 0, 1]:
                    q = (cy + dy, cx + dx)
                    if q in active:
                        active.remove(q)
                        stack.append(q)
                        items.append(q)
        total = sum(counts[y, x] for y, x in items)
        if total < 18:
            continue
        x = sum((x + 0.5) * cell * counts[y, x] for y, x in items) / total
        y = sum((y + 0.5) * cell * counts[y, x] for y, x in items) / total
        box = [
            min(x for y, x in items) * cell,
            min(y for y, x in items) * cell,
            (max(x for y, x in items) + 1) * cell,
            (max(y for y, x in items) + 1) * cell,
        ]
        components.append((float(x), float(y), [int(v) for v in box]))
    return sorted(
        components, key=lambda p: (p[0] - w / 2) ** 2 + (p[1] - h * 0.45) ** 2
    )


def native_shooting(out, split, seed, attempts=32):
    records = []
    gains = 0
    attempt_rows = []
    with BrowserEnv(
        "asteroid_capitalist", seed=seed, max_seconds=attempts + 10, step_frames=20
    ) as env:
        state = env.reset()
        state = env.step(Action("click", {"x": 800, "y": 625, "button": "left"}))
        for _ in range(4):
            if state.info["reading"]["state"] == "playing":
                break
            state = env.step(Action("skip", {}))
        if state.info["reading"]["state"] != "playing":
            raise RuntimeError("native shooting teacher failed startup")
        for index in range(attempts):
            if state.terminated or state.truncated:
                break
            obs = state.observation
            targets = red_targets(obs.image)
            if not targets:
                state = env.step(Action("skip", {}))
                continue
            x, y, box = targets[0]
            x, y = round(x), round(y)
            target = {
                "op": "act",
                "tool": "sequence",
                "params": {
                    "steps": [
                        {
                            "x": x,
                            "y": y,
                            "buttons": ["left"],
                            "keys": [],
                            "duration_ms": 800,
                        },
                    ]
                },
            }
            advice = (
                (
                    "coach",
                    "Aim at a visible red enemy and keep left mouse held while deciding the next action.",
                )
                if index % 3
                else None
            )
            req = main_request(obs, env.tools(), advice)
            following = env.step(Action(target["tool"], target["params"]))
            if not following.observation.last_action.get("ok"):
                raise RuntimeError("teacher input rejected")
            if "left" not in following.observation.held["buttons"]:
                raise RuntimeError(
                    "continuous-fire teacher did not preserve held left input"
                )
            gain = following.reward
            gains += max(0, gain or 0)
            proof = {
                "input_accepted": True,
                "held_left_verified_after_program": True,
                "visible_target": "red component in public screenshot",
                "raw_delta_observed": gain,
                "scope": "mechanical aim/fire verified; projectile hit credit may overlap earlier shots",
            }
            records.append(
                record(
                    out,
                    req,
                    target,
                    game="asteroid_capitalist",
                    kind="native_post_return_fire",
                    split=split,
                    source={
                        "seed": seed,
                        "index": index,
                        "advisor_present": advice is not None,
                    },
                    proof=proof,
                    boxes=[box],
                )
            )
            attempt_rows.append(
                {"seed": seed, "index": index, "target": target, "raw_delta": gain}
            )
            state = following
    append(
        out / "native-teacher-episodes.jsonl",
        {
            "seed": seed,
            "split": split,
            "records": len(records),
            "positive_raw_delta_sum": gains,
            "teacher_quality": "weak public-pixel aim teacher, not optimal",
            "attempts": attempt_rows,
        },
    )
    # Retain only episodes where the aim/fire teacher demonstrated some real progress.
    if gains <= 0:
        return []
    for row in records:
        row["verification"]["episode_positive_raw_delta_sum"] = gains
    return records


def build(out):
    out.mkdir(parents=True, exist_ok=False)
    data = asyncio.run(synthetic(out))
    for split, seeds in [
        ("train", range(916201, 916205)),
        ("validation", range(917201, 917203)),
    ]:
        for seed in seeds:
            data[split] += native_shooting(out, split, seed)
            print("NATIVE_TEACHER", split, seed, len(data[split]), flush=True)
    for gi, game in enumerate(["asteroid_capitalist", "off_line", "blarglike"]):
        for j in range(3):
            req, proof = verified_case(game, 916101 + gi * 10 + j)
            # Teacher request is a real public main context. Add a verified mentor return.
            updated = False
            for part in req["messages"][-1]["content"]:
                if part.get("type") != "text":
                    continue
                try:
                    context = json.loads(part["text"])
                except ValueError:
                    continue
                if context.get("active_agent") == "main":
                    context["returned_results"] = [
                        {
                            "agent": "coach",
                            "frame_id": 2,
                            "result": {
                                "summary": "Start using the visible menu and the documented controls."
                            },
                            "host_generated": False,
                        }
                    ]
                    part["text"] = json.dumps(context)
                    updated = True
            if not updated:
                raise ValueError("real main return context missing")
            req["metadata"] = {"agent_role": "main"}
            target = teacher_action(game)
            data["train"].append(
                record(
                    out,
                    req,
                    target,
                    game=game,
                    kind="native_start_after_return",
                    split="train",
                    source={"seed": proof["seed"], "advisor_present": True},
                    proof=proof,
                    boxes=[[600, 590, 1000, 670]]
                    if game == "asteroid_capitalist"
                    else [],
                )
            )
    # Deduplicate records and isolate all validation images from training.
    data["train"] = list({x["id"]: x for x in data["train"]}.values())
    train_images = {n for x in data["train"] for n in x["images"]}
    data["validation"] = [
        x
        for x in {x["id"]: x for x in data["validation"]}.values()
        if not set(x["images"]) & train_images
    ]
    if not any(x["kind"] == "native_post_return_fire" for x in data["train"]):
        raise RuntimeError("no actual-game progress demonstrated by shooting teacher")
    if any(x["game"] == "cavebots" for values in data.values() for x in values):
        raise ValueError("heldout leakage")
    for split, values in data.items():
        (out / f"{split}.jsonl").write_text(
            "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in values)
        )
    files = {
        str(p.relative_to(out)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in out.rglob("*")
        if p.is_file()
    }
    dump(
        out / "manifest.json",
        {
            "format": "main-post-return-point-v1",
            "status": "ready",
            "rows": {s: len(v) for s, v in data.items()},
            "kinds": {s: dict(Counter(x["kind"] for x in v)) for s, v in data.items()},
            "files_sha256": files,
            "heldout_game_excluded": "cavebots",
            "game_evaluation_seeds": [918001, 918002, 918003, 918004],
        },
    )
    print("DATA_READY", json.dumps({s: len(v) for s, v in data.items()}), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=__import__("pathlib").Path, required=True)
    build(ap.parse_args().out)
