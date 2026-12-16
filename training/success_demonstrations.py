"""Success-only native demonstrations through the actual main/sub-agent runtime.

Teacher-only state exports are installed in isolated asset copies. They are never
included in student observations. Memory and mines use revealed information only.
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import os
import shutil
import time
import traceback
from dataclasses import replace
from pathlib import Path

from submission.delegation import DelegationConfig
from submission.llm_interface import LLMConfig

from . import ROOT
from .behavior_feedback import CorrectedDelegatingAgent
from .env import BrowserEnv
from .graph_workflow import dump
from .main_action_data import record
from .registry import _files, get_game

EXPORTS = {
    "general_pong_v1": "({player,ai,ball,score,running,over,W,H})",
    "general_breakout_v1": "({paddle,ball,score,lives,level,state,W,H,PADDLE_Y,bricks:bricks.filter(b=>b.alive).length})",
    "general_invaders_v1": "({ship,invaders:invaders.filter(i=>i.alive),eBullets,invDir,invSpeed,score,lives,wave,playing,W,H})",
    "general_gravity_v1": "({player,obstacles,speed,distance,state,W,H,CEIL_Y,FLOOR_Y,PLAYER_SIZE})",
    "general_maze_v1": "({grid,player,exit,won,N})",
    "general_memory_v1": "({lockBoard,matchedPairs,moves})",
    "general_target_v1": "({running,score:Number(score||0),hits:Number(hits||0),misses:Number(misses||0)})",
    "general_dive_v1": "({diver,items,foes,bag,o2,state,score,SURF,W,H})",
    "general_tower_v2": "({started,gold:G.gold,lives:G.lives,wave:G.wave,phase:G.mode,towers:G.towers.map(t=>({x:t.x,y:t.y,cx:t.cx,cy:t.cy,type:t.type,level:t.level})),kill_points:window.__ggaGeneralRead().details.kill_points,blocked:Array.from(blocked),T,COLS,ROWS,WP,W,H})",
    "general_mines_v1": "({grid:grid.map(row=>row.map(c=>({open:c.open,flag:c.flag,n:c.open?c.n:null}))),R,C,M,opened,gameOver,started})",
    "general_laser_v1": "({LEVELS,gridMirrors,lvlIdx,solved,moves,playing,won,N,CELL})",
}
GOALS = {
    "general_pong_v1": "Win at least two points and lead the CPU",
    "general_breakout_v1": "Destroy at least six bricks",
    "general_invaders_v1": "Clear the first enemy wave",
    "general_gravity_v1": "Survive to distance 120 (above idle floor 66)",
    "general_maze_v1": "Reach the maze exit",
    "general_memory_v1": "Match all eight pairs using revealed-card memory",
    "general_target_v1": "Hit eight moving targets and score at least 500",
    "general_dive_v1": "Bank at least 50 treasure points while alive",
    "general_tower_v2": "Clear two waves with positive kills and at least 18 lives",
    "external_2048_v2": "Reach score 512",
    "general_mines_v1": "Clear the safe field using visible numerical constraints",
    "general_laser_v1": "Solve all six mirror chambers",
}


def teacher_game(game_id, out, viewport):
    original = get_game(game_id)
    target = out / "teacher-assets" / game_id
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(original.spec.asset_root, target)
        entry = target / original.spec.entry
        if game_id == "external_2048_v2":
            p = target / "js/application.js"
            s = p.read_text()
            assert "new GameManager(" in s
            s = s.replace(
                "new GameManager(", "window.__ggaManager = new GameManager(", 1
            )
            s += "\nwindow.__ggaTeacher=()=>({grid:window.__ggaManager.grid.cells.map(row=>row.map(c=>c?c.value:0)),score:window.__ggaManager.score,over:window.__ggaManager.over,won:window.__ggaManager.won});\n"
            p.write_text(s)
        else:
            s = entry.read_text()
            marker = "window.__ggaGeneralRead="
            assert s.count(marker) == 1
            s = s.replace(
                marker,
                "window.__ggaTeacher=()=>" + EXPORTS[game_id] + ";\n" + marker,
                1,
            )
            entry.write_text(s)
    pins = tuple(_files(target).items())
    return replace(
        original,
        spec=replace(original.spec, asset_root=target, viewport=viewport),
        reader=replace(original.reader, pins=pins),
    )


def tap(key):
    return {"tool": "press_key", "params": {"key": key, "hold_ms": 50}}


def held(keys):
    return {
        "tool": "sequence",
        "params": {"steps": [{"keys": keys, "buttons": [], "duration_ms": 1000}]},
    }


def pointer(x, y, button=None):
    return {
        "tool": "click" if button else "move",
        "params": {
            "x": round(x),
            "y": round(y),
            **({"button": button} if button else {}),
        },
    }


def reflect(v, lo, hi):
    d = hi - lo
    v = (v - lo) % (2 * d)
    return lo + (v if v <= d else 2 * d - v)


def maze_path(grid, start, end):
    q = collections.deque([tuple(start)])
    prev = {tuple(start): None}
    n = len(grid)
    ds = [
        (0, -1, 1, "ArrowUp"),
        (1, 0, 2, "ArrowRight"),
        (0, 1, 4, "ArrowDown"),
        (-1, 0, 8, "ArrowLeft"),
    ]
    while q:
        x, y = q.popleft()
        if (x, y) == tuple(end):
            break
        for dx, dy, w, k in ds:
            v = x + dx, y + dy
            if 0 <= v[0] < n and 0 <= v[1] < n and not grid[y][x] & w and v not in prev:
                prev[v] = ((x, y), k)
                q.append(v)
    p = tuple(end)
    keys = []
    while prev[p] is not None:
        p0, k = prev[p]
        keys.append(k)
        p = p0
    return list(reversed(keys))


def slide(board, d):
    # Native 2048 stores cells x-major.
    a = [list(row) for row in zip(*board)]
    gain = 0
    new = [[0] * 4 for _ in range(4)]
    for i in range(4):
        coords = (
            [(i, j) for j in range(4)] if d in (1, 3) else [(j, i) for j in range(4)]
        )
        if d in (1, 2):
            coords = coords[::-1]
        vals = [a[r][c] for r, c in coords if a[r][c]]
        merged = []
        j = 0
        while j < len(vals):
            if j + 1 < len(vals) and vals[j] == vals[j + 1]:
                merged.append(vals[j] * 2)
                gain += vals[j] * 2
                j += 2
            else:
                merged.append(vals[j])
                j += 1
        for (r, c), v in zip(coords, merged):
            new[r][c] = v
    return [list(row) for row in zip(*new)], gain


def board_value(b):
    a = [list(row) for row in zip(*b)]
    empty = sum(v == 0 for r in a for v in r)
    logs = [[math.log2(v) if v else 0 for v in r] for r in a]
    smooth = sum(
        abs(logs[r][c] - logs[r + dr][c + dc])
        for r in range(4)
        for c in range(4)
        for dr, dc in [(1, 0), (0, 1)]
        if r + dr < 4 and c + dc < 4
    )
    snake = [[15, 14, 13, 12], [8, 9, 10, 11], [7, 6, 5, 4], [0, 1, 2, 3]]
    score = max(
        sum(logs[r][c] * weights[r][c] for r in range(4) for c in range(4))
        for weights in [
            snake,
            snake[::-1],
            [r[::-1] for r in snake],
            [r[::-1] for r in snake[::-1]],
        ]
    )
    return empty * 80 + score * 3 - smooth * 2


def best_2048(b):
    choices = []
    for d in range(4):
        n, g = slide(b, d)
        if n == b:
            continue
        future = []
        for e in range(4):
            nn, gg = slide(n, e)
            if nn != n:
                future.append(board_value(nn) + gg)
        choices.append((board_value(n) + g + (0.6 * max(future) if future else 0), d))
    return max(choices)[1] if choices else 0


class Planner:
    def __init__(self, env, game):
        self.env, self.game = env, game
        self.step = 0
        self.seen = {}
        self.done_pairs = set()
        self.route = []
        self.tower_pick = None
        self.tower_build = None

    def js(self, s):
        return self.env._runner.run(self.env.browser.page.evaluate(s))

    def state(self):
        return self.js("window.__ggaTeacher()")

    def box(self, selector):
        return self.js(
            "()=>{const e=document.querySelector("
            + json.dumps(selector)
            + ");if(!e)return null;const r=e.getBoundingClientRect();return {x:r.x,y:r.y,w:r.width,h:r.height}}"
        )

    def click(self, selector, button="left"):
        b = self.box(selector)
        if not b:
            raise ValueError("missing native element " + selector)
        return pointer(b["x"] + b["w"] / 2, b["y"] + b["h"] / 2, button), [
            b["x"],
            b["y"],
            b["x"] + b["w"],
            b["y"] + b["h"],
        ]

    def canvas(self, s, x, y, selector="#game"):
        b = self.box(selector)
        return b["x"] + x / s["W"] * b["w"], b["y"] + y / s["H"] * b["h"]

    def success(self, s):
        g = self.game
        if g == "general_pong_v1":
            return s["score"]["you"] >= 2 and s["score"]["you"] > s["score"]["ai"]
        if g == "general_breakout_v1":
            return s["bricks"] <= 44 and s["score"] >= 60
        if g == "general_invaders_v1":
            return s["wave"] >= 2
        if g == "general_gravity_v1":
            return s["distance"] >= 120 and s["state"] == "run"
        if g == "general_maze_v1":
            return s["won"]
        if g == "general_memory_v1":
            return s["matchedPairs"] == 8
        if g == "general_target_v1":
            return s["hits"] >= 8 and s["score"] >= 500
        if g == "general_dive_v1":
            return s["score"] >= 50 and s["state"] == "play"
        if g == "general_tower_v2":
            return (
                s["wave"] >= 2
                and s["phase"] == "prep"
                and s["kill_points"] >= 120
                and s["lives"] >= 18
            )
        if g == "external_2048_v2":
            return s["score"] >= 512
        if g == "general_mines_v1":
            return s["opened"] == s["R"] * s["C"] - s["M"]
        if g == "general_laser_v1":
            return s["solved"] == 6
        return False

    def plan(self, s):
        self.step += 1
        g = self.game
        box = None
        memory = ""
        reason = "Follow the documented controls and the visible objective."
        action = {"tool": "skip", "params": {}}
        if g == "general_pong_v1":
            if not s["running"]:
                action = tap("Enter")
                reason = "Start the match with Enter."
            else:
                ball, p = s["ball"], s["player"]
                y = ball["y"]
                if ball["vx"] < 0:
                    ticks = max(
                        0, (p["x"] + p["w"] + ball["r"] - ball["x"]) / ball["vx"]
                    )
                    y = reflect(
                        ball["y"] + ball["vy"] * ticks, ball["r"], s["H"] - ball["r"]
                    )
                rel = 0.82 * (1 if ball["vy"] >= 0 else -1)
                y = max(p["h"] / 2, min(s["H"] - p["h"] / 2, y - rel * p["h"] / 2))
                x, y = self.canvas(s, p["x"] + p["w"] / 2, y)
                action = pointer(x, y)
                reason = (
                    "Position the paddle to intercept the ball, with an angled return."
                )
                bx, by = self.canvas(s, ball["x"], ball["y"])
                memory = f"Previous visible ball center: {round(bx)},{round(by)}."
        elif g == "general_breakout_v1":
            if s["state"] in ["menu", "serve"]:
                action = tap("Space")
                reason = "Start or launch the served ball with Space."
            else:
                b = s["ball"]
                x = b["x"]
                if b["dy"] > 0:
                    x = reflect(
                        x + b["dx"] * max(0, (s["PADDLE_Y"] - b["y"] - 7) / b["dy"]),
                        7,
                        s["W"] - 7,
                    )
                x += math.sin(self.step * 0.17) * s["paddle"]["w"] * 0.24
                x = max(s["paddle"]["w"] / 2, min(s["W"] - s["paddle"]["w"] / 2, x))
                xx, yy = self.canvas(s, x, s["PADDLE_Y"] + 5)
                action = pointer(xx, yy)
                reason = "Move the paddle under the projected ball landing point."
                bx, by = self.canvas(s, b["x"], b["y"])
                memory = f"Previous visible ball center: {round(bx)},{round(by)}."
        elif g == "general_invaders_v1":
            if not s["playing"]:
                action = tap("Enter")
                reason = "Start using Enter, then fire while moving."
            else:
                ship = s["ship"]
                alive = s["invaders"]
                target = (
                    min(
                        alive,
                        key=lambda a: (
                            abs(a["x"] - ship["x"]) + 0.4 * (ship["y"] - a["y"])
                        ),
                    )
                    if alive
                    else ship
                )
                x = (
                    target["x"]
                    + s["invDir"] * s["invSpeed"] * (ship["y"] - target["y"]) / 520
                )
                danger = [
                    b
                    for b in s["eBullets"]
                    if 0 < ship["y"] - b["y"] < 140 and abs(ship["x"] - b["x"]) < 32
                ]
                if danger:
                    x = ship["x"] + (80 if ship["x"] < s["W"] / 2 else -80)
                keys = ["Space"] + (
                    ["ArrowRight" if x > ship["x"] else "ArrowLeft"]
                    if abs(x - ship["x"]) > 18
                    else []
                )
                action = held(keys)
                reason = "Hold Space to shoot and adjust horizontal position toward the front invaders."
        elif g == "general_gravity_v1":
            if s["state"] == "title":
                action = tap("Space")
                reason = "Start with a Space tap."
            else:
                p = s["player"]
                target = (s["CEIL_Y"] + s["FLOOR_Y"] - s["PLAYER_SIZE"]) / 2
                predicted = p["y"] + p["vy"] * 0.13
                desired = -1 if predicted > target else 1
                if p["gdir"] != desired:
                    action = tap("Space")
                    reason = "Flip gravity to stay safely between the floor and ceiling hazards."
                else:
                    reason = "Keep the current gravity briefly while moving toward the safe corridor."
        elif g == "general_maze_v1":
            if not self.route:
                self.route = maze_path(
                    s["grid"], [s["player"]["x"], s["player"]["y"]], s["exit"]
                )
            if self.route:
                action = tap(self.route.pop(0))
                reason = "Take the next open corridor step toward the green exit."
        elif g == "general_target_v1":
            if not s["running"]:
                action = tap("Enter")
                reason = "Start the round with Enter."
            else:
                b = self.box(".target")
                if b and b["w"] > 10:
                    action, box = self.click(".target")
                    reason = "Click the center of the visible moving circular target."
                else:
                    reason = "Wait for a visible target to finish appearing."
        elif g == "general_dive_v1":
            if s["state"] == "idle":
                action = tap("Enter")
                reason = "Start diving with Enter."
            else:
                d = s["diver"]
                if s["bag"] >= 10 or s["o2"] < 65:
                    x, y = d["x"], s["SURF"] - 5
                    reason = "Return to the surface to bank treasure and refill oxygen."
                else:
                    target = min(
                        s["items"],
                        key=lambda i: (
                            math.hypot(i["x"] - d["x"], i["y"] - d["y"])
                            + 1.5 * max(0, i["y"] - s["SURF"] - 150)
                        ),
                    )
                    x, y = target["x"], target["y"]
                    reason = (
                        "Swim toward a nearby visible treasure while preserving oxygen."
                    )
                xx, yy = self.canvas(s, x, y, "#c")
                action = {
                    "tool": "sequence",
                    "params": {
                        "steps": [
                            {
                                "x": round(xx),
                                "y": round(yy),
                                "keys": [],
                                "buttons": ["left"],
                                "duration_ms": 1000,
                            }
                        ]
                    },
                }
        elif g == "external_2048_v2":
            action = tap(
                ["ArrowUp", "ArrowRight", "ArrowDown", "ArrowLeft"][
                    best_2048(s["grid"])
                ]
            )
            reason = "Slide tiles to merge equals while preserving empty cells and a monotone corner."
        elif g == "general_memory_v1":
            action, reason, memory, box = self.memory_plan(s)
        elif g == "general_mines_v1":
            action, reason, box = self.mine_plan(s)
        elif g == "general_laser_v1":
            action, reason, box = self.laser_plan(s)
        elif g == "general_tower_v2":
            action, reason, box = self.tower_plan(s)
        return {"action": action, "reason": reason, "memory": memory, "box": box}

    def memory_plan(self, s):
        cards = self.js(
            "Array.from(document.querySelectorAll('.card')).map((e,i)=>({i,flipped:e.classList.contains('flipped'),matched:e.classList.contains('matched'),icon:(e.classList.contains('flipped')||e.classList.contains('matched'))?e.dataset.icon:null}))"
        )
        for c in cards:
            if c["icon"]:
                self.seen[c["i"]] = c["icon"]
            if c["matched"]:
                self.done_pairs.add(c["i"])
        visible = [c for c in cards if c["flipped"] and not c["matched"]]
        known = "cards:" + ",".join(
            str(i) + ":" + k[:1]
            for i, k in sorted(self.seen.items())
            if i not in self.done_pairs
        )
        if s["lockBoard"]:
            return (
                {"tool": "skip", "params": {}},
                "Wait for the two revealed cards to finish resolving.",
                known,
                None,
            )
        available = [c["i"] for c in cards if not c["matched"] and not c["flipped"]]
        if not available:
            return (
                {"tool": "skip", "params": {}},
                "Let the pair finish matching.",
                known,
                None,
            )
        choice = None
        if visible:
            icon = visible[0]["icon"]
            choice = next((i for i in available if self.seen.get(i) == icon), None)
        else:
            for i in available:
                choice = next(
                    (
                        i
                        for j in available
                        if j != i
                        and self.seen.get(i) is not None
                        and self.seen.get(j) == self.seen[i]
                    ),
                    None,
                )
                if choice is not None:
                    break
        if choice is None:
            choice = next((i for i in available if i not in self.seen), available[0])
        action, box = self.click(".card:nth-child(" + str(choice + 1) + ")")
        return (
            action,
            "Reveal a remembered matching card or observe a new face-down card.",
            known,
            box,
        )

    def mine_plan(self, s):
        grid = s["grid"]
        R, C = s["R"], s["C"]
        if not s["started"]:
            a, b = self.click(f'.cell[data-r="{R // 2}"][data-c="{C // 2}"]')
            return a, "Reveal a safe opening near the center.", b
        constraints = []
        safe = set()
        mines = set()
        for r in range(R):
            for c in range(C):
                v = grid[r][c]
                if not v["open"] or v.get("n") is None:
                    continue
                ns = [
                    (rr, cc)
                    for rr in range(max(0, r - 1), min(R, r + 2))
                    for cc in range(max(0, c - 1), min(C, c + 2))
                    if (rr, cc) != (r, c)
                ]
                flags = sum(grid[rr][cc]["flag"] for rr, cc in ns)
                unknown = frozenset(
                    (rr, cc)
                    for rr, cc in ns
                    if not grid[rr][cc]["open"] and not grid[rr][cc]["flag"]
                )
                left = v["n"] - flags
                if unknown:
                    constraints.append((unknown, left))
                    if left == 0:
                        safe.update(unknown)
                    if left == len(unknown):
                        mines.update(unknown)
        for a, n in constraints:
            for b, m in constraints:
                if a < b:
                    diff = b - a
                    if m == n:
                        safe.update(diff)
                    if m - n == len(diff):
                        mines.update(diff)
        if safe:
            r, c = min(safe)
            action, box = self.click(f'.cell[data-r="{r}"][data-c="{c}"]')
            return (
                action,
                "Visible neighboring counts prove this unflagged cell is safe.",
                box,
            )
        if mines:
            r, c = min(mines)
            action, box = self.click(f'.cell[data-r="{r}"][data-c="{c}"]', "right")
            return (
                action,
                "Flag the cell implied to be a mine by visible neighbor counts.",
                box,
            )
        candidates = [
            (r, c)
            for r in range(R)
            for c in range(C)
            if not grid[r][c]["open"] and not grid[r][c]["flag"]
        ]
        if not candidates:
            return {"tool": "skip", "params": {}}, "Wait for the solved board.", None

        def risk(p):
            estimates = [n / len(a) for a, n in constraints if p in a]
            return max(estimates) if estimates else 0.18

        r, c = min(candidates, key=lambda p: (risk(p), p))
        action, box = self.click(f'.cell[data-r="{r}"][data-c="{c}"]')
        return (
            action,
            "No forced move is visible; choose a low estimated-risk unflagged cell.",
            box,
        )

    def laser_plan(self, s):
        if not s["playing"]:
            action, box = self.click("#startBtn")
            return action, "Start the mirror puzzle.", box
        if s["won"]:
            return (
                {"tool": "skip", "params": {}},
                "Wait for the next chamber to appear.",
                None,
            )
        level = s["LEVELS"][s["lvlIdx"]]
        mirrors = level["mirrors"]
        solution = None
        for mask in range(1 << len(mirrors)):
            orient = {
                (m["r"], m["c"]): ("/" if mask >> i & 1 else "\\")
                for i, m in enumerate(mirrors)
            }
            r, c, d = (
                level["emitter"]["r"],
                level["emitter"]["c"],
                level["emitter"]["dir"],
            )
            for _ in range(60):
                r += [0, 1, 0, -1][d]
                c += [1, 0, -1, 0][d]
                if not 0 <= r < 6 or not 0 <= c < 6 or [r, c] in level["walls"]:
                    break
                if {"r": r, "c": c} == level["target"]:
                    solution = orient
                    break
                if (r, c) in orient:
                    d = ([3, 2, 1, 0] if orient[(r, c)] == "/" else [1, 0, 3, 2])[d]
            if solution:
                break
        if solution is None:
            raise ValueError("no solution in pinned mirror board")
        for m in s["gridMirrors"]:
            if m["t"] != solution[(m["r"], m["c"])]:
                b = self.box("#c")
                x = b["x"] + b["w"] * (m["c"] + 0.5) / 6
                y = b["y"] + b["h"] * (m["r"] + 0.5) / 6
                return (
                    pointer(x, y, "left"),
                    "Rotate the visible mirror to route the beam toward the crystal.",
                    [x - 10, y - 10, x + 10, y + 10],
                )
        return (
            {"tool": "skip", "params": {}},
            "Wait for the laser path to resolve.",
            None,
        )

    def tower_plan(self, s):
        if not s["started"]:
            a, b = self.click("#startBtn")
            return a, "Start tower defense.", b
        if self.tower_build:
            cx, cy = self.tower_build
            self.tower_build = None
            x, y = self.canvas(s, (cx + 0.5) * s["T"], (cy + 0.5) * s["T"])
            return (
                pointer(x, y, "left"),
                "Place the selected arrow tower on the visible buildable tile.",
                [x - 8, y - 8, x + 8, y + 8],
            )
        if s["gold"] >= 50 and len(s["towers"]) < 8:
            path = []
            for a, b in zip(s["WP"], s["WP"][1:]):
                n = max(1, round(math.hypot(b["x"] - a["x"], b["y"] - a["y"]) / 20))
                path.extend(
                    (
                        a["x"] + (b["x"] - a["x"]) * i / n,
                        a["y"] + (b["y"] - a["y"]) * i / n,
                    )
                    for i in range(n)
                )
            candidates = []
            for cy in range(s["ROWS"]):
                for cx in range(s["COLS"]):
                    if s["blocked"][cy * s["COLS"] + cx] or any(
                        t["cx"] == cx and t["cy"] == cy for t in s["towers"]
                    ):
                        continue
                    x, y = (cx + 0.5) * s["T"], (cy + 0.5) * s["T"]
                    coverage = sum(
                        (1 - 0.65 * i / len(path))
                        for i, (px, py) in enumerate(path)
                        if math.hypot(x - px, y - py) < 118
                    )
                    overlap = sum(
                        max(0, 1 - math.hypot(x - t["x"], y - t["y"]) / 180)
                        for t in s["towers"]
                    )
                    candidates.append((coverage / (1 + 0.25 * overlap), cx, cy))
            _, cx, cy = max(candidates)
            self.tower_build = (cx, cy)
            return (
                tap("1"),
                "Select an affordable arrow tower before placing it beside the road.",
                None,
            )
        if s["phase"] == "prep":
            return tap("n"), "Start the next wave after placing defensive towers.", None
        return (
            {"tool": "skip", "params": {}},
            "Let the placed towers attack; monitor lives and collected gold.",
            None,
        )


class ScriptedExpert:
    def __init__(self, folder, game, seed, split):
        self.folder, self.game, self.seed, self.split = folder, game, seed, split
        self.rows = []
        self.plan_value = None
        self.decision = 0
        self.called = False

    def complete(self, request):
        role = request.get("metadata", {}).get("agent_role", "main")
        plan = self.plan_value
        if role == "main" and not self.called and self.decision % 3 == 0:
            callee = ["perceive", "coach", "critic", "skill"][(self.decision // 3) % 4]
            self.called = True
            target = {
                "op": "call",
                "agent": callee,
                "task": "Check the visible scene and recommend the next safe action.",
                "context": {},
            }
        elif role != "main":
            target = {
                "op": "return",
                "result": {"summary": plan["reason"], "action": plan["action"]},
            }
        else:
            target = {"op": "act", **plan["action"]}
            if plan["memory"]:
                target["memory"] = plan["memory"]
        row = record(
            self.folder,
            request,
            target,
            game=self.game,
            kind="success_" + role + "_" + target["op"],
            split=self.split,
            source={
                "seed": self.seed,
                "teacher": "native-state-assisted scripted controller",
                "memory_and_mines": "revealed information only",
                "decision": self.decision,
            },
            proof={
                "native_event_verified": True,
                "scope": "retained only if the complete episode reaches the declared native goal",
            },
            boxes=[plan["box"]] if plan["box"] else None,
        )
        row["role"] = role
        self.rows.append(row)
        return {
            "choices": [
                {
                    "message": {"content": json.dumps(target, separators=(",", ":"))},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "completion_tokens": len(json.dumps(target)) // 4,
                "prompt_tokens": 0,
            },
        }


def collect(game_id, seed, split, out, viewport=(800, 900), max_steps=800):
    folder = out / "episodes" / (game_id + "-" + str(seed))
    folder.mkdir(parents=True, exist_ok=False)
    start = time.time()
    game = teacher_game(game_id, out, viewport)
    frame_step = 2 if game_id == "general_gravity_v1" else 4
    if game_id == "general_tower_v2":
        frame_step = 20
    expert = ScriptedExpert(folder, game_id, seed, split)
    agent = CorrectedDelegatingAgent(
        expert,
        LLMConfig(
            model="scripted-success-expert", max_images=1, max_tokens=160, timeout_s=30
        ),
        DelegationConfig(max_calls=4, max_depth=3, max_tokens=160, max_time_s=30),
    )
    success = False
    reason = None
    steps = 0
    with BrowserEnv(game, max_seconds=240, step_frames=frame_step, seed=seed) as env:
        result = env.reset()
        planner = Planner(env, game_id)
        for step in range(max_steps):
            state = planner.state()
            if planner.success(state):
                success = True
                break
            if result.terminated or result.truncated:
                break
            plan = planner.plan(state)
            # Decimate long idle stretches, while retaining correct productive skip examples.
            expert.plan_value = plan
            expert.decision = step
            expert.called = False
            previous = len(expert.rows)
            action = agent.step(result.observation, env.tools())
            if action.meta.get("source") != "delegating_agent":
                raise RuntimeError(
                    "expert generated invalid delegation: " + str(action.meta)
                )
            result = env.step(action)
            if not result.observation.last_action.get("ok"):
                raise RuntimeError("native input rejected")
            reading = result.info["reading"]
            if step % 5 and action.tool == "skip":
                del expert.rows[previous:]
            steps = step + 1
            if step % 20 == 0:
                dump(
                    folder / "progress.json",
                    {
                        "game": game_id,
                        "seed": seed,
                        "step": step,
                        "reading": reading,
                        "elapsed_wall_s": time.time() - start,
                    },
                )
        else:
            reason = "step cap"
        state = planner.state()
        success = success or planner.success(state)
        (folder / "final.jpg").write_bytes(result.observation.image)
        native = result.info["reading"]
    if success:
        # All calls in a retained episode have an actually executed action and a verified outcome.
        for row in expert.rows:
            row["verification"]["success_goal"] = GOALS[game_id]
        (folder / "rows.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in expert.rows)
        )
    summary = {
        "game": game_id,
        "seed": seed,
        "split": split,
        "viewport": list(viewport),
        "success": success,
        "goal": GOALS[game_id],
        "steps": steps,
        "rows": len(expert.rows) if success else 0,
        "native_final": native,
        "wall_s": round(time.time() - start, 2),
        "reason": reason,
        "teacher_only_assets": str(game.spec.asset_root),
        "student_uses_original_unmodified_game": True,
    }
    dump(folder / "summary.json", summary)
    print(json.dumps(summary), flush=True)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--split", choices=["train", "validation"], default="train")
    ap.add_argument("--out", type=Path, default=ROOT / ".tools/general-success-data-v1")
    ap.add_argument("--viewport", default="800,900")
    ap.add_argument("--max-steps", type=int, default=800)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("PLAYWRIGHT_BROWSERS_PATH", str(ROOT / ".tools/playwright"))
    try:
        collect(
            args.game,
            args.seed,
            args.split,
            args.out,
            tuple(map(int, args.viewport.split(","))),
            args.max_steps,
        )
    except Exception:
        folder = args.out / "episodes" / (args.game + "-" + str(args.seed))
        folder.mkdir(parents=True, exist_ok=True)
        dump(
            folder / "summary.json",
            {
                "game": args.game,
                "seed": args.seed,
                "success": False,
                "error": traceback.format_exc(),
            },
        )
        raise


if __name__ == "__main__":
    main()
