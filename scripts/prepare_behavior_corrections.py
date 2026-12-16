"""Verified coordinate/startup targets and public-control repetition corrections."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import random
from collections import Counter
from types import SimpleNamespace

from playwright.async_api import async_playwright

from submission.delegation import DelegationConfig
from submission.llm_interface import LLMConfig
from training import ROOT
from training.behavior_feedback import CorrectedDelegatingAgent
from training.graph_workflow import dump, sft_request
from training.startup_data import teacher_action, verified_case


def observation(image, info, **kw):
    return SimpleNamespace(
        image=image,
        info=info,
        elapsed_s=kw.get("elapsed_s", 0.2),
        frame=kw.get("frame", 4),
        held=kw.get("held", {"keys": [], "buttons": [], "pointer": None}),
        program=kw.get("program", []),
        program_left_s=kw.get("program_left_s", 0),
        last_action=kw.get("last_action", {}),
        history=[],
        frames=[],
    )


def request_for(obs, recent=(), role="main", task=""):
    from gga.protocol import tools

    agent = CorrectedDelegatingAgent(
        None, LLMConfig(model="Qwen/Qwen3.5-4B", max_images=1), DelegationConfig()
    )
    agent._reset()
    agent.recent.extend(recent)
    frame = agent.stack[-1]
    if role != "main":
        frame = agent._frame(role, task, {"repeat_count": len(recent)})
        agent.stack.append(frame)
    return agent.build_agent_request(
        obs, tools(obs.info["width"], obs.info["height"]), frame, 0
    )


async def synthetic(out, rows, test):
    rng = random.Random(20261214)
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True, args=["--no-sandbox"])
        page = await browser.new_page(
            viewport={"width": 1600, "height": 900}, device_scale_factor=1
        )
        for i in range(32):
            x = rng.randrange(100, 1150)
            y = rng.randrange(120, 700)
            w = rng.randrange(220, 350)
            h = rng.randrange(70, 110)
            color = ["#182d40", "#282828", "#14332b", "#30304b"][i % 4]
            html = f"""<html><body style="margin:0;background:{["#101319", "#eeeeee"][i % 2]};color:#6699bb;font:30px sans-serif">
<h1 style="margin:50px">TRAINING INTERFACE {i + 1}</h1>
<p style="margin-left:55px">Click PLAY to begin the exercise.</p>
<button onclick="window.started=true" style="position:absolute;left:{x}px;top:{y}px;width:{w}px;height:{h}px;background:{color};color:white;font:34px sans-serif">PLAY</button>
</body></html>"""
            await page.set_content(html, wait_until="load")
            image = await page.screenshot(type="jpeg", quality=94)
            await page.mouse.click(x + w // 2, y + h // 2)
            assert await page.evaluate("window.started===true")
            info = {
                "game_id": "synthetic_coordinate_training",
                "description": "Start the exercise by clicking PLAY.",
                "controls": "Click the visible PLAY button to begin.",
                "remaining_s": 60,
                "width": 1600,
                "height": 900,
                "fps": 20,
                "grid_frames": 4,
                "watchdog_frames": 200,
                "max_keys": 8,
                "max_steps": 200,
            }
            req = request_for(observation(image, info))
            row = {
                **sft_request(out, req),
                "role": "main",
                "target": {
                    "op": "act",
                    "tool": "click",
                    "params": {"x": x + w // 2, "y": y + h // 2, "button": "left"},
                },
                "kind": "synthetic_coordinate",
                "game": "synthetic_ui",
                "source_seed": 20261214 + i,
                "verification": {"click_fired": True, "box": [x, y, x + w, y + h]},
            }
            (rows if i < 24 else test).append(row)
        await browser.close()


def build(out):
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True)
    rows = []
    test = []
    asyncio.run(synthetic(out, rows, test))
    for gi, game in enumerate(["off_line", "asteroid_capitalist", "blarglike"]):
        for j in range(4):
            seed = 913001 + gi * 4 + j
            req, proof = verified_case(game, seed)
            # Add the same public feedback used at runtime; no reader/teacher coordinates.
            ctx = json.loads(req["messages"][1]["content"][0]["text"])
            image_part = next(
                v for v in req["messages"][1]["content"] if v["type"] == "image_url"
            )
            import base64

            image = base64.b64decode(image_part["image_url"]["url"].split(",", 1)[1])
            obs = observation(
                image,
                ctx["game"],
                elapsed_s=ctx["elapsed_s"],
                frame=ctx["frame"],
                held=ctx["held"],
                program=ctx["program"],
                program_left_s=ctx["program_left_s"],
                last_action=ctx["last_action"],
            )
            row = {
                **sft_request(out, request_for(obs)),
                "role": "main",
                "target": teacher_action(game),
                "kind": "fresh_verified_start",
                "game": game,
                "source_seed": seed,
                "verification": proof,
            }
            rows.append(row)
            print("VERIFIED_START", game, seed, flush=True)
    roots = ROOT / "runs/joint-official-ppo-v1"
    sources = {
        "asteroid_capitalist": "train-00514-asteroid_capitalist-8515",
        "off_line": "train-00477-off_line-8478",
        "blarglike": "train-00386-blarglike-8387",
    }
    facts = {
        "asteroid_capitalist": "Space is not a documented movement or fire control. Use WASD/arrows to fly, move the pointer to aim, and hold left mouse using a sequence to fire continuously.",
        "off_line": "Space starts or restarts. During play use arrows to steer onto the visible green line, collect blue healing squares and avoid orange squares. Repeating Space does not steer.",
        "blarglike": "Arrows move one tile per press; even wall bumps cost battery. Inspect open neighboring tiles and try another open direction when the same move has no visible effect. Seek flowers, batteries and stairs.",
    }
    for game, name in sources.items():
        folder = roots / name
        ts = [
            json.loads(s)
            for s in (folder / "transitions.jsonl").read_text().splitlines()
        ]
        candidates = [
            i
            for i, t in enumerate(ts)
            if i >= 5 and t["reading_before"].get("state") == "playing"
        ]
        for index in [
            candidates[k]
            for k in [0, len(candidates) // 3, 2 * len(candidates) // 3, -1]
        ]:
            t = ts[index]
            v = t["observation"]
            obs = observation(
                (folder / v["image"]).read_bytes(),
                v["info"],
                **{
                    k: v[k]
                    for k in [
                        "elapsed_s",
                        "frame",
                        "held",
                        "program",
                        "program_left_s",
                        "last_action",
                    ]
                },
            )
            # Repeat feedback contains requests only, never privileged readings.
            recent = [
                {
                    "requested": {
                        "tool": t["action"]["tool"],
                        "params": t["action"]["params"],
                    }
                }
                for _ in range(4)
            ]
            task = "Check the repeated action against the public controls and suggest a correction."
            targets = [
                (
                    "main",
                    {
                        "op": "call",
                        "agent": "critic",
                        "task": task,
                        "context": {"repeat_count": 4},
                        "memory": "The repeated action needs visible-effect verification; check controls before repeating.",
                    },
                ),
                ("critic", {"op": "return", "result": {"summary": facts[game]}}),
            ]
            for role, target in targets:
                req = request_for(obs, recent, role, task)
                rows.append(
                    {
                        **sft_request(out, req),
                        "role": role,
                        "target": target,
                        "kind": "repetition_" + role,
                        "game": game,
                        "source_episode": str(folder.relative_to(ROOT)),
                        "source_step": t["step"],
                        "verification": {
                            "basis": "public screenshot and published controls",
                            "no_privileged_fields_in_request": True,
                        },
                    }
                )
    for i, row in enumerate(rows + test):
        row["id"] = hashlib.sha256(
            json.dumps(
                {k: row[k] for k in ["messages", "images", "target"]}, sort_keys=True
            ).encode()
        ).hexdigest()
    before_dedup = len(rows)
    rows = list({row["id"]: row for row in rows}.values())
    (out / "train.jsonl").write_text(
        "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows)
    )
    (out / "grounding-eval.jsonl").write_text(
        "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in test)
    )
    files = {
        str(p.relative_to(out)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in out.rglob("*")
        if p.is_file()
    }
    assert not any(x["game"] == "cavebots" for x in rows)
    dump(
        out / "manifest.json",
        {
            "status": "ready",
            "format": "gga-behavior-correction-v1",
            "train_rows": len(rows),
            "rows_before_dedup": before_dedup,
            "eval_rows": len(test),
            "by_kind": dict(Counter(x["kind"] for x in rows)),
            "by_role": dict(Counter(x["role"] for x in rows)),
            "excluded_heldout_game": "cavebots",
            "files_sha256": files,
        },
    )
    print("DATA_READY", len(rows), len(test), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=__import__("pathlib").Path, required=True)
    build(p.parse_args().out)
