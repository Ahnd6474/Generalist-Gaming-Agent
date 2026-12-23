"""Bounded Maze navigation from ordinary screenshots only; no DOM/native state."""

from collections import deque

import numpy as np

from .visual_motor import components, rgb


def path(grid, start, goal):
    n = len(grid)
    q = deque([tuple(start)])
    prev = {tuple(start): None}
    for_search = [
        (0, -1, 1, "ArrowUp"),
        (1, 0, 2, "ArrowRight"),
        (0, 1, 4, "ArrowDown"),
        (-1, 0, 8, "ArrowLeft"),
    ]
    while q:
        x, y = q.popleft()
        if (x, y) == tuple(goal):
            break
        for dx, dy, wall, key in for_search:
            v = x + dx, y + dy
            if (
                0 <= v[0] < n
                and 0 <= v[1] < n
                and not grid[y][x] & wall
                and v not in prev
            ):
                prev[v] = ((x, y), key)
                q.append(v)
    if tuple(goal) not in prev:
        return None
    keys = []
    p = tuple(goal)
    while prev[p] is not None:
        p0, key = prev[p]
        keys.append(key)
        p = p0
    return keys[::-1]


def scene(obs):
    controls = obs.info.get("controls", "").lower()
    if not ("walls block" in controls and ("cell" in controls or "maze" in controls)):
        return None
    a = np.asarray(rgb(obs.image)).astype(np.int16)
    r, g, b = a[:, :, 0], a[:, :, 1], a[:, :, 2]
    mask = (g - r > 18) & (g - b > 0) & (r < 160) & (g < 220)
    ym = mask.sum(1)
    if ym.max() < 200:
        return None
    ys = np.where(ym >= 0.8 * ym.max())[0]
    top, bottom = int(ys[0]), int(ys[-1])
    xm = mask[top : bottom + 1].sum(0)
    xs = np.where(xm >= 0.8 * xm.max())[0]
    left, right = int(xs[0]), int(xs[-1])
    if right - left < 200 or abs((right - left) - (bottom - top)) > 8:
        return None
    w, h = right - left, bottom - top

    def wall(x, y):
        xx, yy = round(x), round(y)
        return bool(mask[max(0, yy - 2) : yy + 3, max(0, xx - 2) : xx + 3].sum() >= 3)

    candidates = []
    for n in range(5, 32):
        cell = w / n
        if abs(h / n - cell) > 0.4:
            continue
        grid = [[0] * n for _ in range(n)]
        edges = 0
        for yy in range(n):
            for xx in range(n):
                if yy == 0 or wall(left + (xx + 0.5) * cell, top + yy * cell):
                    grid[yy][xx] |= 1
                if xx == n - 1 or wall(left + (xx + 1) * cell, top + (yy + 0.5) * cell):
                    grid[yy][xx] |= 2
                if yy == n - 1 or wall(left + (xx + 0.5) * cell, top + (yy + 1) * cell):
                    grid[yy][xx] |= 4
                if xx == 0 or wall(left + xx * cell, top + (yy + 0.5) * cell):
                    grid[yy][xx] |= 8
                edges += xx < n - 1 and not grid[yy][xx] & 2
                edges += yy < n - 1 and not grid[yy][xx] & 4
        if edges != n * n - 1:
            continue
        if path(grid, (0, 0), (n - 1, n - 1)) is None:
            continue
        # All cells must be reachable; rejects spurious fine grids and broken walls.
        q = deque([(0, 0)])
        seen = {(0, 0)}
        while q:
            x, y = q.popleft()
            for dx, dy, k, opp in [
                (0, -1, 1, 4),
                (1, 0, 2, 8),
                (0, 1, 4, 1),
                (-1, 0, 8, 2),
            ]:
                v = x + dx, y + dy
                if 0 <= v[0] < n and 0 <= v[1] < n and not grid[y][x] & k:
                    if grid[v[1]][v[0]] & opp:
                        break
                    if v not in seen:
                        seen.add(v)
                        q.append(v)
        if len(seen) == n * n:
            candidates.append((n, grid, cell))
    if len(candidates) != 1:
        return None
    n, grid, cell = candidates[0]
    crop = a[top:bottom, left:right]
    rr, gg, bb = crop[:, :, 0], crop[:, :, 1], crop[:, :, 2]

    def locate(color):
        blobs = components(color[::2, ::2], scale=2, minimum=5)
        if not blobs:
            return None
        z = max(blobs, key=lambda v: v[4])
        x = (z[0] + z[2]) / 2
        y = (z[1] + z[3]) / 2
        return [min(n - 1, int(x / cell)), min(n - 1, int(y / cell))]

    player = locate((rr - gg > 35) & (rr - bb > 35) & (rr > 150))
    goal = locate((gg - rr > 20) & (gg - bb > 5) & (gg > 190))
    key = locate((rr > 190) & (gg > 145) & (bb < 145) & (rr - bb > 60))
    if player is None or goal is None:
        return None
    keys = path(grid, player, key if key is not None else goal)
    if keys is None:
        return None
    return {
        "grid_size": n,
        "player": player,
        "goal": goal,
        "key": key,
        "keys": keys,
        "origin": "current_public_pixels",
    }


def action(obs, max_cells=12):
    from gga.protocol import Action, validate

    if type(max_cells) is not int or not 1 <= max_cells <= 16:
        raise ValueError("max_cells must be1..16")
    s = scene(obs)
    if s is None:
        return None, {"status": "maze_not_confidently_visible"}
    if not s["keys"]:
        return None, {"status": "at_visible_waypoint", "scene": s}
    keys = s["keys"][:max_cells]
    steps = []
    for key in keys:
        steps.extend(
            [
                {"keys": [key], "buttons": [], "duration_ms": 50},
                {"keys": [], "buttons": [], "duration_ms": 50},
            ]
        )
    params = validate(
        "sequence", {"steps": steps}, obs.info["width"], obs.info["height"]
    )
    return Action(
        "sequence",
        params,
        {
            "source": "host_tool_maze_nav",
            "bounded_host_input": True,
            "public_maze": {k: v for k, v in s.items() if k != "keys"},
            "tap_count": len(keys),
        },
    ), {
        "status": "public_path_requested",
        "cells": len(keys),
        "duration_ms": 100 * len(keys),
    }
