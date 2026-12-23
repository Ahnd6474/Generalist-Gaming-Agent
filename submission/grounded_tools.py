"""Public object state, read deduplication and bounded pixel paddle tracking."""

from __future__ import annotations

import copy
import hashlib
import math
import random

import numpy as np

from .public_tools import SCHEMAS as OLD_SCHEMAS
from .public_tools import PublicToolbox, center
from .visual_motor import PairMemory, components, descriptor_distance, paddle_ball, rgb

SCHEMAS = copy.deepcopy(OLD_SCHEMAS)
SCHEMAS["vision"]["returns"] = (
    "Unordered opaque IDs, boxes, selectable/state/observed face group. List position is not preference."
)
SCHEMAS["track_paddle"] = {
    "args": {"duration_ms": 5000},
    "returns": "Bounded public-pixel ball tracking and paddle interception. Next normal observations only; stop on lost/static scene.",
}
SCHEMAS["navigate_maze"] = {
    "args": {"max_cells": 12},
    "returns": "Visible-maze public-pixel path, at most16 taps with releases. Refuses uncertain geometry; no DOM/native state.",
}
SCHEMAS["hold_pointer"] = {
    "args": {
        "x": 400,
        "y": 300,
        "button": "left",
        "keys": ["ArrowUp"],
        "duration_ms": 2000,
    },
    "returns": "Explicit aim + left-button hold, optionally with documented movement keys, for100..5000ms. Automatically releases all inputs. A new program or release_inputs can interrupt it.",
}
SCHEMAS["release_inputs"] = {
    "args": {},
    "returns": "Cancel the running input program and release every key and mouse button.",
}


def reflected(value, low, high):
    if high <= low:
        return min(max(value, low), high)
    phase = (value - low) % (2 * (high - low))
    return low + (phase if phase <= high - low else 2 * (high - low) - phase)


def paddle_scene(obs):
    text = (
        obs.info.get("description", "") + " " + obs.info.get("controls", "")
    ).lower()
    if "paddle" not in text or not any(x in text for x in ["pointer", "mouse"]):
        return None
    image = rgb(obs.image)
    w, h = image.size
    scale = 2
    a = np.asarray(image.resize((w // scale, h // scale))).astype(float)
    mask = (a.max(-1) - a.min(-1) > 45) & (a.max(-1) > 170)
    mask[: int(h * 0.27 / scale)] = False
    candidates = components(mask, scale, minimum=8)
    vertical = [
        b
        for b in candidates
        if h * 0.04 < b[3] - b[1] < h * 0.3
        and 4 < b[2] - b[0] < w * 0.06
        and (b[3] - b[1]) / (b[2] - b[0]) > 2.7
    ]
    horizontal = [
        b
        for b in candidates
        if w * 0.04 < b[2] - b[0] < w * 0.4
        and 4 < b[3] - b[1] < h * 0.04
        and (b[2] - b[0]) / (b[3] - b[1]) > 2.7
        and center(b)[1] > h * 0.55
    ]
    axis = None
    controlled = None
    opponent = None
    if vertical and ("left" in text or "vertical" in text or "arrowup" in text):
        controlled = min(vertical, key=lambda b: b[0])
        axis = "vertical"
        if center(controlled)[0] > w * 0.35:
            return None
        other = [b for b in vertical if center(b)[0] > w * 0.65]
        opponent = max(other, key=lambda b: b[0]) if other else None
    elif horizontal and ("bottom" in text or "left/right" in text):
        controlled = max(horizontal, key=lambda b: b[3])
        axis = "horizontal"
    if controlled is None:
        return None
    # Court bounds from visible horizontal/vertical border gradients, not HTML.
    gray = np.asarray(image.convert("L"), dtype=float)
    if axis == "vertical":
        edge = np.abs(np.diff(gray[:, int(w * 0.12) : int(w * 0.88)], axis=0)).mean(1)
        top0 = int(h * 0.25)
        top1 = max(top0 + 1, min(controlled[1], int(h * 0.48)))
        bot0 = max(controlled[3], int(h * 0.55))
        bot1 = int(h * 0.94)
        top = top0 + int(np.argmax(edge[top0:top1])) if top1 > top0 else int(h * 0.28)
        bottom = (
            bot0 + int(np.argmax(edge[bot0:bot1])) if bot1 > bot0 else int(h * 0.82)
        )
        if bottom - top < h * 0.25:
            return None
        bounds = [top + 10, bottom - 10]
    else:
        # Horizontal paddle spans the bottom of its court; side borders are
        # inferred from the edge response above the paddle.
        edge = np.abs(
            np.diff(gray[int(h * 0.32) : max(int(h * 0.33), controlled[1])], axis=1)
        ).mean(0)
        left = int(np.argmax(edge[: int(w * 0.25)]))
        right = int(w * 0.75) + int(np.argmax(edge[int(w * 0.75) :]))
        bounds = [left + 10, right - 10]
    ball_mask = (a.max(-1) - a.min(-1) > 35) & (a.max(-1) > 190)
    roi = np.zeros_like(ball_mask, dtype=bool)
    if axis == "vertical":
        x0 = max(0, round((controlled[2] + 2) / scale))
        x1 = min(w // scale, round((opponent[0] - 2 if opponent else w * 0.95) / scale))
        y0 = max(0, round((bounds[0] - 8) / scale))
        y1 = min(h // scale, round((bounds[1] + 8) / scale))
    else:
        x0 = max(0, round((bounds[0] - 8) / scale))
        x1 = min(w // scale, round((bounds[1] + 8) / scale))
        y0 = round(h * 0.27 / scale)
        y1 = round((controlled[1] - 2) / scale)
    roi[y0:y1, x0:x1] = True
    small = [
        b
        for b in components(ball_mask & roi, scale, minimum=3)
        if 4 <= b[2] - b[0] <= 30
        and 4 <= b[3] - b[1] <= 30
        and 0.5 <= (b[2] - b[0]) / max(1, b[3] - b[1]) <= 1.8
    ]
    if small:
        selected = min(small, key=lambda b: math.dist(center(b), (w / 2, h / 2)))
        ball = [round(v) for v in center(selected)]
    else:
        ball = paddle_ball(image)
    if ball is None:
        return None
    return {
        "axis": axis,
        "paddle_box": list(controlled[:4]),
        "opponent_box": list(opponent[:4]) if opponent else None,
        "ball": list(ball),
        "bounds": bounds,
    }


class PaddleTracker:
    def __init__(self):
        self.previous = None
        self.until = None
        self.steps = 0
        self.missing = 0
        self.motion_started = None
        self.last_motion = None

    def act(self, obs, duration_ms=None, scene="detect"):
        from gga.protocol import Action

        if duration_ms is not None:
            self.until = obs.elapsed_s + duration_ms / 1000
            self.steps = 0
        if self.until is None or obs.elapsed_s >= self.until or self.steps >= 64:
            return None, {"status": "lease_complete", "steps": self.steps}
        self.steps += 1
        if scene == "detect":
            scene = paddle_scene(obs)
        if scene is None:
            self.missing += 1
            if self.missing >= 3:
                return None, {
                    "status": "lost_visible_ball_or_paddle",
                    "steps": self.steps,
                }
            return Action("skip", {}, {"source": "host_tool_track_wait"}), None
        self.missing = 0
        ball = scene["ball"]
        velocity = None
        if self.previous:
            old, when = self.previous
            dt = obs.elapsed_s - when
            if 0 < dt <= 1.25:
                velocity = [(ball[i] - old[i]) / dt for i in range(2)]
            if dt > 0 and math.dist(ball, old) > 2:
                self.last_motion = obs.elapsed_s
        if self.motion_started is None:
            self.motion_started = obs.elapsed_s
        if self.last_motion is None and obs.elapsed_s - self.motion_started >= 1.2:
            return None, {
                "status": "no_motion_observed",
                "instruction": "Check the public start/serve controls; tracker never presses a start key itself.",
            }
        self.previous = (ball, obs.elapsed_s)
        box = scene["paddle_box"]
        px, py = center(box)
        aim = list(ball)
        prediction = False
        if scene["axis"] == "vertical":
            aim[0] = px
            if velocity and velocity[0] < -20:
                t = (px + 12 - ball[0]) / velocity[0]
                if 0 < t < 2:
                    hit = reflected(ball[1] + velocity[1] * t, *scene["bounds"])
                    offset = 0
                    if scene["opponent_box"] and t < 0.8:
                        # Aim away from the visible opponent by offsetting the
                        # paddle within its safe contact margin.
                        oy = center(scene["opponent_box"])[1]
                        direction = -1 if oy > sum(scene["bounds"]) / 2 else 1
                        offset = -direction * (box[3] - box[1]) * 0.42
                    aim[1] = hit + offset
                    prediction = True
            half = (box[3] - box[1]) / 2
            aim[1] = max(
                scene["bounds"][0] + half, min(scene["bounds"][1] - half, aim[1])
            )
        else:
            aim[1] = py
            if velocity and velocity[1] > 20:
                t = (py - 10 - ball[1]) / velocity[1]
                if 0 < t < 2:
                    aim[0] = reflected(ball[0] + velocity[0] * t, *scene["bounds"])
                    prediction = True
        x = max(0, min(obs.info["width"] - 1, round(aim[0])))
        y = max(0, min(obs.info["height"] - 1, round(aim[1])))
        meta = {
            "source": "host_tool_paddle_track",
            "tracking": {
                "frame": obs.frame,
                "ball": ball,
                "velocity": velocity,
                "axis": scene["axis"],
                "prediction": prediction,
                "paddle_box": box,
                "bounds": scene["bounds"],
                "until_s": self.until,
            },
        }
        if obs.held.get("keys") or obs.held.get("buttons"):
            action = Action(
                "sequence",
                {
                    "steps": [
                        {"x": x, "y": y, "keys": [], "buttons": [], "duration_ms": 50}
                    ]
                },
                meta,
            )
        else:
            action = Action("move", {"x": x, "y": y}, meta)
        return action, None


class GroundedToolbox(PublicToolbox):
    def schemas(self, obs):
        from .held_pointer import supported

        value = copy.deepcopy(SCHEMAS)
        if paddle_scene(obs) is None:
            value.pop("track_paddle")
        if "walls block" not in obs.info.get("controls", "").lower():
            value.pop("navigate_maze")
        if not supported(obs):
            value.pop("hold_pointer")
        return value

    def __init__(self):
        super().__init__()
        self.pairs = PairMemory()
        self.card_geometry = []
        self.face_groups = []
        self.salt = None
        self.alias = {}
        self.last_vision = None
        self.vision_lease_until = -1
        self.auto_snapshot = None
        self.vision_calls = 0
        self.duplicate_yields = 0
        self.tracker = None
        self.pending_track = None
        self.paddle_available = False
        self.current_paddle_scene = None
        self.pending_maze = None
        self.maze_until = -1

    def detect(self, obs):
        if self.current_paddle_scene is None:
            found = super().detect(obs)
            current = [list(b) for kind, b in found if kind == "card"]
            for box in current:
                if not any(
                    math.dist(center(box), center(old))
                    < max(10, (box[2] - box[0]) * 0.35)
                    for old in self.card_geometry
                ):
                    self.card_geometry.append(box)
            if not self.card_geometry:
                return found
            # Persist only rectangles whose borders are supported by THIS image.
            a = np.asarray(rgb(obs.image).convert("L"), dtype=float)
            h, w = a.shape

            def supported(box):
                x0, y0, x1, y1 = map(int, box)
                ya, yb = max(0, y0 + 8), min(h, y1 - 8)
                xa, xb = max(0, x0 + 8), min(w, x1 - 8)
                if yb <= ya or xb <= xa:
                    return False
                vertical = []
                horizontal = []
                for x in [x0, x1]:
                    strip = a[ya:yb, max(0, x - 10) : min(w, x + 11)]
                    if strip.shape[1] > 1:
                        vertical.append(
                            float(np.abs(np.diff(strip, axis=1)).mean(0).max())
                        )
                for y in [y0, y1]:
                    strip = a[max(0, y - 10) : min(h, y + 11), xa:xb]
                    if strip.shape[0] > 1:
                        horizontal.append(
                            float(np.abs(np.diff(strip, axis=0)).mean(1).max())
                        )
                return max(vertical, default=0) > 1 and max(horizontal, default=0) > 1

            tracked = [("card", box) for box in self.card_geometry if supported(box)]
            return tracked + [(kind, box) for kind, box in found if kind != "card"]
        s = self.current_paddle_scene
        x, y = s["ball"]
        found = [
            ("ball", [x - 6, y - 6, x + 6, y + 6]),
            ("controlled_paddle", s["paddle_box"]),
        ]
        if s["opponent_box"]:
            found.append(("opponent_paddle", s["opponent_box"]))
        return found

    def observe(self, obs):
        if self.last_frame == (obs.frame, obs.elapsed_s):
            return
        self.current_paddle_scene = paddle_scene(obs)
        previous = self.last_frame
        super().observe(obs)
        if previous == (obs.frame, obs.elapsed_s):
            return
        if self.salt is None:
            self.salt = hashlib.sha256(obs.image).hexdigest()[:12]
        image = rgb(obs.image)
        card_objects = [o for o in self.objects if o["kind"] == "card"]
        front = {}
        if self.card_geometry:
            self.pairs.boxes = list(self.card_geometry)
        if card_objects:
            front = self.pairs.observe(image, obs.elapsed_s)
        group_for = {}
        for index, descriptor in self.pairs.seen.items():
            match = next(
                (
                    i
                    for i, d in enumerate(self.face_groups)
                    if descriptor_distance(descriptor, d) < 0.055
                ),
                None,
            )
            if match is None:
                match = len(self.face_groups)
                self.face_groups.append(descriptor)
            group_for[index] = (
                "face_"
                + hashlib.sha256((self.salt + ":" + str(match)).encode()).hexdigest()[
                    :6
                ]
            )
        visible_groups = {}
        for i in front:
            if i in group_for:
                visible_groups.setdefault(group_for[i], []).append(i)
        safe_matched = {
            i
            for members in visible_groups.values()
            if len(members) >= 2
            for i in members
            if i in self.pairs.matched
        }
        for obj in self.objects:
            identifier = obj["id"]
            if identifier.startswith("o") and identifier[1:].isdigit():
                self.alias.setdefault(
                    identifier,
                    "v_"
                    + hashlib.sha256(
                        (self.salt + ":" + identifier).encode()
                    ).hexdigest()[:8],
                )
                obj["id"] = self.alias[identifier]
            obj["selectable"] = True
            if obj["kind"] == "card":
                index = self.pairs.contains(*obj["center"])
                cells = [center(b) for b in self.pairs.boxes]
                xs = sorted({p[0] for p in cells})
                ys = sorted({p[1] for p in cells})
                obj["cell"] = (
                    [ys.index(cells[index][1]), xs.index(cells[index][0])]
                    if index is not None
                    else [-1, -1]
                )
                shown = index in front
                matched = index in safe_matched
                obj.update(
                    state="matched" if matched else ("revealed" if shown else "hidden"),
                    selectable=not (shown or matched),
                    face_group=group_for.get(index),
                    seen_before=index in self.pairs.seen,
                )
        random.Random(
            hashlib.sha256(obs.image + str(obs.frame).encode()).hexdigest()
        ).shuffle(self.objects)
        self.paddle_available = self.current_paddle_scene is not None
        self.auto_snapshot = None
        if obs.elapsed_s <= self.vision_lease_until:
            self.last_vision = (obs.frame, obs.elapsed_s)
            self.auto_snapshot = self.vision_result(obs)
            self.auto_snapshot["origin"] = (
                "requested_vision_lease_on_normal_observation"
            )

    def vision_result(self, obs):
        return {
            "objects": copy.deepcopy(self.objects[:24]),
            "frame": obs.frame,
            "time_s": obs.elapsed_s,
            "order": "arbitrary; never choose by list position",
            "paddle_tracking_available": self.paddle_available,
            "identity": "opaque geometric IDs; card face groups use observed pixels only",
        }

    def call(self, name, args, obs):
        from gga.protocol import Action

        if not isinstance(args, dict):
            raise TypeError("tool args must be an object")
        if name in {"hold_pointer", "release_inputs"}:
            from .held_pointer import hold, release

            if name == "release_inputs" and args:
                raise ValueError("release_inputs takes no arguments")
            action = hold(obs, args) if name == "hold_pointer" else release(obs)
            self.tracker = self.pending_track = self.pending_maze = (
                self.pending_object
            ) = self.wait = None
            self.maze_until = -1
            return {
                "status": "requested",
                "auto_release": True,
                "duration_ms": args.get("duration_ms", 2000)
                if name == "hold_pointer"
                else 0,
            }, action
        if name == "navigate_maze":
            from .maze_pixels import scene

            if set(args) - {"max_cells"}:
                raise ValueError("navigate_maze takes max_cells only")
            count = args.get("max_cells", 12)
            if type(count) is not int or not 1 <= count <= 16:
                raise ValueError("max_cells must be1..16")
            if scene(obs) is None:
                return {"status": "maze_not_confidently_visible"}, None
            self.pending_maze = count
            self.tracker = None
            self.pending_track = None
            self.pending_object = None
            return {"status": "maze_navigation_requested", "max_cells": count}, Action(
                "skip", {}, {"source": "host_tool_maze_yield"}
            )
        if name == "vision":
            if args:
                raise ValueError("vision takes empty args")
            key = (obs.frame, obs.elapsed_s)
            if self.last_vision == key:
                self.duplicate_yields += 1
                result = {
                    "status": "already_inspected",
                    "frame": obs.frame,
                    "instruction": "Use the prior objects, act or track; this yield supplies the next normal observation.",
                    "duplicate_yields": self.duplicate_yields,
                }
                return result, Action(
                    "skip", {}, {"source": "host_tool_duplicate_read_yield"}
                )
            self.last_vision = key
            self.vision_lease_until = obs.elapsed_s + 5
            self.vision_calls += 1
            return self.vision_result(obs), None
        if name == "object_action":
            obj = next(
                (o for o in self.objects if o["id"] == args.get("object_id")), None
            )
            if (
                obj is not None
                and args.get("mode", "click") == "click"
                and obj.get("selectable") is False
            ):
                return {
                    "status": "object_not_actionable",
                    "object_id": obj["id"],
                    "reason": obj.get("state"),
                    "instruction": "Choose a selectable object from the current result; do not re-inspect the same frame.",
                }, None
        if name == "track_paddle":
            if not isinstance(args, dict) or set(args) - {"duration_ms"}:
                raise ValueError("track_paddle accepts duration_ms only")
            duration = args.get("duration_ms", 5000)
            if type(duration) is not int or not 500 <= duration <= 10000:
                raise ValueError("tracking duration must be500..10000ms")
            if not self.paddle_available:
                return {"status": "no_visible_paddle_capability"}, None
            self.pending_track = duration
            self.wait = None
            self.pending_object = None
            return {
                "status": "tracking_requested",
                "duration_ms": duration,
                "instruction": "Track starts on next normal observation; no start/serve key is inferred.",
            }, Action("skip", {}, {"source": "host_tool_track_yield"})
        return super().call(name, args, obs)

    def service(self, obs):
        from gga.protocol import Action

        if self.pending_maze is not None:
            from .maze_pixels import action

            count = self.pending_maze
            self.pending_maze = None
            a, result = action(obs, count)
            if a is not None:
                self.maze_until = obs.elapsed_s + result["duration_ms"] / 1000 + 0.2
            if a is None:
                a = Action("skip", {}, {"source": "host_tool_maze_lost"})
            return a, {"tool": "navigate_maze", "result": result}
        if self.maze_until >= 0 and (
            obs.elapsed_s < self.maze_until or obs.program_left_s > 0
        ):
            return Action("skip", {}, {"source": "host_tool_maze_wait"}), None

        self.maze_until = -1
        if self.pending_track is not None:
            duration = self.pending_track
            self.pending_track = None
            self.tracker = PaddleTracker()
            action, result = self.tracker.act(
                obs, duration, scene=self.current_paddle_scene
            )
            return action, {
                "tool": "track_paddle",
                "result": result,
            } if result else None
        if self.tracker is not None:
            action, result = self.tracker.act(obs, scene=self.current_paddle_scene)
            if action is None:
                self.tracker = None
            return action, {
                "tool": "track_paddle",
                "result": result,
            } if result else None
        if self.pending_object:
            obj = next(
                (o for o in self.objects if o["id"] == self.pending_object["id"]), None
            )
            if (
                obj is not None
                and self.pending_object["mode"] == "click"
                and not obj.get("selectable", True)
            ):
                request = self.pending_object
                self.pending_object = None
                return Action(
                    "skip", {}, {"source": "host_tool_object_not_actionable"}
                ), {
                    "tool": "object_action",
                    "result": {
                        "status": "object_became_unselectable",
                        "object_id": request["id"],
                    },
                }
        return super().service(obs)
