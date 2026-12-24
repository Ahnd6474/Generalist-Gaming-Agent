"""Small public-pixel skills under a bounded main-agent action lease.

No DOM, native state, game identifiers, rewards or future frames are accepted.
A lease begins only after MAIN selects the corresponding physical action.
"""

from __future__ import annotations

import io
import math
import time
from collections import Counter

import numpy as np
from PIL import Image, ImageFilter

try:
    from gga.protocol import Action
except ModuleNotFoundError:
    # Bootstrap the vendored harness before attempting this import again.
    import importlib

    importlib.import_module("training")
    from gga.protocol import Action

    import training  # noqa: F401


def rgb(data):
    return Image.open(io.BytesIO(data)).convert("RGB")


def components(mask, scale=2, minimum=8):
    h, w = mask.shape
    seen = np.zeros_like(mask, dtype=bool)
    result = []
    for y, x in zip(*np.where(mask)):
        if seen[y, x]:
            continue
        q = [(int(y), int(x))]
        seen[y, x] = True
        x0 = x1 = int(x)
        y0 = y1 = int(y)
        count = 0
        while q:
            yy, xx = q.pop()
            count += 1
            x0, x1, y0, y1 = min(x0, xx), max(x1, xx), min(y0, yy), max(y1, yy)
            for dy, dx in [(0, 1), (0, -1), (1, 0), (-1, 0)]:
                a, b = yy + dy, xx + dx
                if 0 <= a < h and 0 <= b < w and mask[a, b] and not seen[a, b]:
                    seen[a, b] = True
                    q.append((a, b))
        if count >= minimum:
            result.append(
                (x0 * scale, y0 * scale, (x1 + 1) * scale, (y1 + 1) * scale, count)
            )
    return result


def cluster(values, tolerance):
    groups = []
    for value in sorted(values):
        if not groups or value - sum(groups[-1]) / len(groups[-1]) > tolerance:
            groups.append([value])
        else:
            groups[-1].append(value)
    return [sum(g) / len(g) for g in groups]


def card_grid(image):
    """Repeated near-square visual edges; labels/card values are never consulted."""
    w, h = image.size
    scale = max(2, round(w / 400))
    a = np.asarray(image.resize((w // scale, h // scale))).astype(float)
    gray = a.mean(-1)
    g = np.maximum(
        np.abs(np.diff(gray, axis=0, prepend=gray[:1])),
        np.abs(np.diff(gray, axis=1, prepend=gray[:, :1])),
    )
    mask = (
        np.asarray(
            Image.fromarray((g > 4).astype("uint8") * 255).filter(
                ImageFilter.MaxFilter(3)
            )
        )
        > 0
    )
    boxes = [
        b
        for b in components(mask, scale)
        if w * 0.06 < b[2] - b[0] < w * 0.28
        and h * 0.055 < b[3] - b[1] < h * 0.25
        and 0.65 < (b[2] - b[0]) / (b[3] - b[1]) < 1.45
    ]
    if len(boxes) < 6:
        return []
    widths = [b[2] - b[0] for b in boxes]
    typical = float(np.median(widths))
    boxes = [b for b in boxes if 0.8 * typical <= b[2] - b[0] <= 1.2 * typical]
    xs = cluster([(b[0] + b[2]) / 2 for b in boxes], typical * 0.24)
    bottoms = cluster([b[3] for b in boxes], typical * 0.25)
    if not 3 <= len(xs) <= 8 or not 2 <= len(bottoms) <= 8:
        return []
    for values in [xs, bottoms]:
        gaps = np.diff(values)
        if float(gaps.min()) < typical * 0.85 or float(gaps.max()) > typical * 1.4:
            return []
    side = min(typical * 0.92, float(np.median(np.diff(xs))) * 0.9)
    return [
        (
            int(x - side / 2),
            int(y - side - 3 * scale / 2),
            int(x + side / 2),
            int(y - 3 * scale / 2),
        )
        for y in bottoms
        for x in xs
    ]


def face_descriptor(image, box):
    x0, y0, x1, y1 = box
    dx, dy = (x1 - x0) * 0.18, (y1 - y0) * 0.18
    a = np.asarray(
        image.crop((int(x0 + dx), int(y0 + dy), int(x1 - dx), int(y1 - dy)))
    ).astype(float)
    border = np.concatenate(
        [
            a[:3].reshape(-1, 3),
            a[-3:].reshape(-1, 3),
            a[:, :3].reshape(-1, 3),
            a[:, -3:].reshape(-1, 3),
        ]
    )
    bg = np.median(border, axis=0)
    fg = np.max(np.abs(a - bg), axis=-1) > 45
    if fg.sum() < 12:
        return None
    yy, xx = np.where(fg)
    a = a[yy.min() : yy.max() + 1, xx.min() : xx.max() + 1]
    fg = fg[yy.min() : yy.max() + 1, xx.min() : xx.max() + 1]
    a = np.where(fg[..., None], a, 255).astype("uint8")
    return np.asarray(Image.fromarray(a).resize((16, 16))).astype(float) / 255


def descriptor_distance(a, b):
    return float(np.abs(a - b).mean())


class PairMemory:
    def __init__(self):
        self.boxes = []
        self.seen = {}
        self.matched = set()
        self.last = None
        self.repeated = 0
        self.first_open = {}
        self.wait_ticks = 0
        self.failed_pairs = set()
        self.last_pair = None

    def observe(self, image, now=None):
        now = time.monotonic() if now is None else now
        if not self.boxes:
            self.boxes = card_grid(image)
        front = {}
        for i, box in enumerate(self.boxes):
            descriptor = face_descriptor(image, box)
            if descriptor is not None:
                front[i] = descriptor
                self.seen[i] = descriptor
        self.first_open = {i: self.first_open.get(i, now) for i in front}
        stable = [i for i in front if now - self.first_open[i] >= 1.25]
        if len(stable) >= 2:
            self.matched.update(stable)
        open_cards = [i for i in front if i not in self.matched]
        if self.last_pair and all(i not in front for i in self.last_pair):
            if not all(i in self.matched for i in self.last_pair):
                self.failed_pairs.add(frozenset(self.last_pair))
            self.last_pair = None
        if len(open_cards) == 2:
            self.last_pair = tuple(open_cards)
        return front

    def contains(self, x, y):
        return next(
            (
                i
                for i, b in enumerate(self.boxes)
                if b[0] <= x <= b[2] and b[1] <= y <= b[3]
            ),
            None,
        )

    def choose(self, image, requested=None, now=None):
        front = self.observe(image, now)
        if self.wait_ticks:
            self.wait_ticks -= 1
            return Action("skip", {}, {"visual_skill": "wait_for_card_flip_animation"})
        if not self.boxes or len(self.matched) == len(self.boxes):
            return None
        opened = [i for i in front if i not in self.matched]
        if len(opened) >= 2:
            return Action("skip", {}, {"visual_skill": "wait_for_pair_resolution"})
        available = [
            i
            for i in range(len(self.boxes))
            if i not in front and i not in self.matched
        ]
        if opened:
            available = [
                i
                for i in available
                if frozenset((i, opened[0])) not in self.failed_pairs
            ]
        if not available:
            return Action("skip", {}, {"visual_skill": "wait_for_pair_resolution"})
        choice = None
        if opened:
            face = front[opened[0]]
            choice = next(
                (
                    i
                    for i in available
                    if i in self.seen
                    and descriptor_distance(self.seen[i], face) < 0.055
                    and frozenset((i, opened[0])) not in self.failed_pairs
                ),
                None,
            )
        else:
            for i in available:
                if i not in self.seen:
                    continue
                if any(
                    j != i
                    and j in self.seen
                    and descriptor_distance(self.seen[i], self.seen[j]) < 0.055
                    and frozenset((i, j)) not in self.failed_pairs
                    for j in available
                ):
                    choice = i
                    break
        if choice is None and requested:
            index = self.contains(requested.get("x", -1), requested.get("y", -1))
            if index in available and index not in self.seen:
                choice = index
        if choice is None:
            choice = next((i for i in available if i not in self.seen), available[0])
        if requested:
            old = self.contains(requested.get("x", -1), requested.get("y", -1))
            if old is not None and old not in available:
                self.repeated += 1
        box = self.boxes[choice]
        self.wait_ticks = 1
        return Action(
            "click",
            {
                "x": round((box[0] + box[2]) / 2),
                "y": round((box[1] + box[3]) / 2),
                "button": "left",
            },
            {
                "visual_skill": "public_revealed_pair_memory",
                "object_index": choice,
                "known_faces": len(self.seen),
                "matched_cards": len(self.matched),
            },
        )


def moving_targets(image):
    w, h = image.size
    scale = 2
    a = np.asarray(image.resize((w // scale, h // scale))).astype(int)
    chroma = a.max(-1) - a.min(-1)
    mask = (chroma > 85) & (a.max(-1) > 160)
    mask[: int(h * 0.08 / scale)] = False
    # Join the concentric colored rings of a target into one component.
    mask = (
        np.asarray(
            Image.fromarray(mask.astype("uint8") * 255).filter(ImageFilter.MaxFilter(3))
        )
        > 0
    )
    result = []
    for b in components(mask, scale, minimum=12):
        bw, bh = b[2] - b[0], b[3] - b[1]
        if (
            12 <= bw <= min(130, w * 0.18)
            and 12 <= bh <= min(130, h * 0.18)
            and 0.7 <= bw / bh <= 1.4
        ):
            result.append(b)
    return result


def paddle_ball(image, previous=None):
    """Track a small bright colored ball, ignoring top-of-screen HUD text."""
    w, h = image.size
    a = np.asarray(image.resize((w // 2, h // 2))).astype(int)
    mask = (a.max(-1) - a.min(-1) > 35) & (a.max(-1) > 190)
    mask[: int(h * 0.26 / 2)] = False
    candidates = [
        b
        for b in components(mask, 2, 3)
        if 4 <= b[2] - b[0] <= 30
        and 4 <= b[3] - b[1] <= 30
        and 0.5 <= (b[2] - b[0]) / (b[3] - b[1]) <= 1.8
    ]
    if not candidates:
        return None
    anchor = previous or (w / 2, h / 2)
    box = min(
        candidates,
        key=lambda b: math.dist(anchor, ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)),
    )
    return (round((box[0] + box[2]) / 2), round((box[1] + box[3]) / 2))


def pointer_guard(
    raw, proposed, *, confidence, size, box=None, max_shift_px=16, min_confidence=0.55
):
    """A head may refine a selected point; it cannot silently select another object."""
    if not all(math.isfinite(float(v)) for v in [*raw, *proposed, confidence]):
        return tuple(raw), "nonfinite"
    proposed = [max(0, min(limit - 1, float(v))) for v, limit in zip(proposed, size)]
    if confidence < min_confidence:
        return tuple(raw), "low_confidence"
    if math.dist(raw, proposed) > max_shift_px:
        return tuple(raw), "large_displacement"
    if box is not None and not (
        box[0] <= proposed[0] <= box[2] and box[1] <= proposed[1] <= box[3]
    ):
        return tuple(raw), "different_visual_object"
    return tuple(round(v) for v in proposed), "accepted"


class VisualMotor:
    """Public-control capability recognition plus a short, explicitly logged lease."""

    def __init__(self, lease_steps=12):
        from .target_motion import PublicTargetMotion
        self.lease_steps = lease_steps
        self.remaining = 0
        self.kind = None
        self.lease_deadline = 0
        self.ball = None
        self.anchor = None
        self.vertical = False
        self.pairs = PairMemory()
        self.signature = None
        self.stats = Counter()
        self.target_motion=PublicTargetMotion()

    def modes(self, obs):
        text = (
            obs.info.get("description", "") + " " + obs.info.get("controls", "")
        ).lower()
        pair = ("pair" in text or "match" in text) and (
            "card" in text or "flip" in text
        )
        target = (
            "target" in text
            and ("moving" in text or "shoot" in text)
            and "click" in text
        )
        return pair, target

    def observe(self, obs):
        key = (obs.info["description"], obs.info["width"], obs.info["height"])
        if self.signature != key:
            self.__init__(self.lease_steps)
            self.signature = key
        if self.modes(obs)[0]:
            self.pairs.observe(rgb(obs.image), obs.elapsed_s)
        if self.modes(obs)[1]:
            self.target_motion.observe(obs,moving_targets,rgb)

    def prepare(self, action, obs, *, from_main):
        started = time.perf_counter()
        self.observe(obs)
        pair, target = self.modes(obs)
        if from_main:
            self.remaining = 0
            self.kind = None
        result = action
        controls = obs.info.get("controls", "").lower()
        steps = action.params.get("steps", []) if action.tool == "sequence" else []
        if (
            len(steps) == 1
            and "hold" in controls
            and ("fire" in controls or "shoot" in controls)
        ):
            step = steps[0]
            stationary_fire = (
                set(step.get("keys", [])) == {"Space"}
                and not step.get("buttons")
                and "space" in controls
            ) or (
                set(step.get("buttons", [])) == {"left"}
                and not step.get("keys")
                and ("left" in controls or "mouse" in controls)
            )
            if stationary_fire and 500 <= step.get("duration_ms", 0) < 3000:
                step["duration_ms"] = 3000
                result.meta["public_hold_fire_extension_ms"] = 3000
        if action.tool == "click" and pair:
            chosen = self.pairs.choose(rgb(obs.image), action.params, obs.elapsed_s)
            if chosen is not None:
                result = chosen
                self.kind = "pairs"
        elif action.tool == "click" and target:
            boxes = self.target_motion.boxes
            if boxes:
                x, y = (
                    action.params.get("x", obs.info["width"] / 2),
                    action.params.get("y", obs.info["height"] / 2),
                )
                chosen = min(
                    boxes,
                    key=lambda b: math.dist(
                        (x, y), ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
                    ),
                )
                point,motion=self.target_motion.aim(chosen,obs)
                result = Action(
                    "click",
                    {
                        "x": point[0],
                        "y": point[1],
                        "button": "left",
                    },
                    {"visual_skill": "fresh_visible_target", "box": list(chosen[:4]),'public_motion':motion},
                )
                self.kind = "targets"
        description = (obs.info.get("description", "") + " " + controls).lower()
        if (
            action.tool == "move"
            and "paddle" in description
            and ("pointer" in description or "mouse" in description)
        ):
            ball = paddle_ball(rgb(obs.image), self.ball)
            if ball:
                self.ball = ball
                self.anchor = (
                    action.params.get("x", obs.info["width"] / 2),
                    action.params.get("y", obs.info["height"] / 2),
                )
                self.vertical = (
                    "arrowup" in description
                    or "up/down" in description
                    or "vertical" in description
                )
                self.kind = "paddle"
                point = ball
                result = Action(
                    "move",
                    {"x": round(point[0]), "y": round(point[1])},
                    {"visual_skill": "fresh_visible_ball"},
                )
        if from_main and self.kind and action.tool in {"click", "move"}:
            self.remaining = self.lease_steps
            self.lease_deadline = obs.elapsed_s + 3.0
        result.meta.update(
            public_visual_motor_ms=(time.perf_counter() - started) * 1000
        )
        self.stats[result.meta.get("visual_skill", "unmodified")] += 1
        return result

    def cached(self, obs):
        self.observe(obs)
        if self.remaining <= 0 or not self.kind or obs.elapsed_s >= self.lease_deadline:
            return None
        self.remaining -= 1
        if self.kind == "pairs":
            action = self.pairs.choose(rgb(obs.image), now=obs.elapsed_s)
            if action is not None:
                self.stats["cached_pair_steps"] += 1
                return action
        if self.kind == "paddle":
            ball = paddle_ball(rgb(obs.image), self.ball)
            if ball:
                self.ball = ball
                point = ball
                self.stats["cached_paddle_steps"] += 1
                return Action(
                    "move",
                    {"x": round(point[0]), "y": round(point[1])},
                    {"visual_skill": "cached_visible_ball"},
                )
            return Action("skip", {}, {"visual_skill": "wait_for_visible_ball"})
        if self.kind == "targets":
            boxes = self.target_motion.boxes
            if boxes:
                # Largest currently visible target has the widest click margin.
                b = max(boxes, key=lambda q: (q[2] - q[0]) * (q[3] - q[1]))
                self.stats["cached_target_steps"] += 1
                point,motion=self.target_motion.aim(b,obs)
                return Action(
                    "click",
                    {
                        "x": point[0],
                        "y": point[1],
                        "button": "left",
                    },
                    {"visual_skill": "cached_visible_target", "box": list(b[:4]),'public_motion':motion},
                )
            return Action("skip", {}, {"visual_skill": "wait_for_visible_target"})
        return None
