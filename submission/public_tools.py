"""Bounded host tools consuming only ordinary public observations.

No score, native game state, DOM, game identifier or hidden screenshots.
Coordinates are never inferred from a returned note. Object IDs expire/reacquire
from pixels; identity association is geometric and explicitly approximate.
"""

from __future__ import annotations

import math
import re
from collections import OrderedDict

import numpy as np

from .visual_motor import card_grid, components, moving_targets, paddle_ball, rgb

SCHEMAS = {
    "vision": {
        "args": {},
        "returns": "Visible object_id/kind/box/center and observation time; heuristic, not semantic certainty.",
    },
    "effect": {
        "args": {},
        "returns": "Measured screen/local image change since the previous physical action; NOT a success/score detector.",
    },
    "input_program": {
        "args": {"keys": ["ArrowLeft"], "buttons": [], "duration_ms": 500},
        "returns": "Executes only requested documented controls for 100..1500ms; next observation verifies effects.",
    },
    "wait_change": {
        "args": {"timeout_ms": 300},
        "returns": "Wait on normal observations until visible change or 100..1000ms timeout, then report.",
    },
    "notes": {
        "args": {"key": "goal", "value": "optional short observed fact"},
        "returns": "Without value, retrieves a shared note. With value, saves it. Not ground truth.",
    },
    "object_action": {
        "args": {"object_id": "o1", "mode": "click"},
        "returns": "Click/move at that ID on the NEXT normal observation; skip if lost. No stale coordinate fallback.",
    },
}


def gray(image):
    return np.asarray(image.convert("L").resize((64, 40)), dtype=np.float32) / 255


def change(a, b):
    return float(np.abs(gray(a) - gray(b)).mean())


def center(box):
    return [(box[0] + box[2]) / 2, (box[1] + box[3]) / 2]


def documented_key(key, controls):
    if not isinstance(key, str):
        return False
    text = controls.lower()
    if key == 'Enter' and re.search(r'\bpress\s+any\s+key\s+to\s+(?:begin|start)\b',text):
        return True
    if len(key) == 1 and key.lower() in "wasd" and re.search(r"\bwasd\b", text):
        return True
    if key == "Space":
        return bool(re.search(r'\bspace(?:bar)?\b',text))
    if key.startswith("Arrow") and key[5:] in {"Left", "Right", "Up", "Down"}:
        direction = key[5:].lower()
        symbols = {"left": "←", "right": "→", "up": "↑", "down": "↓"}
        return (
            key.lower() in text
            or bool(re.search(r'\b'+direction+r'\s+(?:moves?|rotates?|(?:soft[- ]?)?drops?|thrusts?)\b',text))
            or symbols[direction] in text
            or "arrow keys" in text
            or bool(re.search(r'\barrows\b',text))
            or any(direction in re.findall(r'up|down|left|right',group)
                for group in re.findall(r'\barrow(?:up|down|left|right)(?:\s*/\s*(?:arrow)?(?:up|down|left|right))+\b',text))
            or any(direction in pair and re.search(r'\b'+pair[0]+r'\s*(?:/|\band\b|\bor\b)\s*'+pair[1]+r'\b',text)
                for pair in [('left','right'),('right','left'),('up','down'),('down','up')])
            or bool(re.search(r'\b(?:press|hold|tap|use|keys?)\s+(?:the\s+)?'+direction+
                r'(?=\s*(?:$|[/.,;:]|\bto\b|\bor\b|\band\b))',text))
            or bool(re.search(r'\b'+direction+r'\s+(?:arrow|key)\b',text))
        )
    if re.fullmatch(r'[a-zA-Z0-9]',key):
        # An article such as 'click a card' is not an A-key binding.
        atom=r'(?:Arrow(?:Up|Down|Left|Right)|Space|Enter|Escape|Shift|Control|Left|Right|Up|Down|[a-z0-9])(?![a-z0-9])'
        groups=re.findall(r'\b(?:press|hold|tap|keys?|keyboard|use)\s+(?:the\s+)?('
            +atom+r'(?:\s*(?:/|,|\+|\bor\b|\band\b)\s*'+atom+r'){0,7})'
            +r'(?=\s*(?:$|[.;:]|\bto\b|\bfor\b))',controls,re.I)
        groups+=re.findall(r'(?<![a-z0-9])([a-z0-9](?:\s*/\s*[a-z0-9]){1,7})(?![a-z0-9])',controls,re.I)
        if any(re.search(r'(?<![a-z0-9])'+re.escape(key)+r'(?![a-z0-9])',g,re.I) for g in groups):return True
        return bool(re.search(r'(?<![a-z0-9])'+re.escape(key)+r'\s+(?:to\s+)?'
            r'(?:starts?|restarts?|moves?|fires?|shoots?|jumps?|upgrades?|selects?|cancels?|pauses?|drops?|activates?|interacts?|resets?)\b',controls,re.I)
            or re.search(r'[\'"`]'+re.escape(key)+r'[\'"`]',controls,re.I))
    return key in {'Enter','Escape','Shift','Control','Alt','Tab','Backspace','Delete','Home','End','PageUp','PageDown'} and bool(re.search(r'\b'+re.escape(key)+r'\b',controls,re.I))


class PublicToolbox:
    def __init__(self):
        self.objects = []
        self.next_id = 0
        self.observation = None
        self.previous_image = None
        self.previous_action = None
        self.effect = {"status": "no_previous_physical_action"}
        self.repeats = 0
        self.notes = OrderedDict()
        self.wait = None
        self.pending_object = None
        self.events = []
        self.last_frame = None

    def detect(self, obs):
        image = rgb(obs.image)
        text = (
            obs.info.get("description", "") + " " + obs.info.get("controls", "")
        ).lower()
        boxes = []
        if ("pair" in text or "match" in text) and ("card" in text or "flip" in text):
            boxes += [("card", list(b)) for b in card_grid(image)]
        if "target" in text and ("moving" in text or "shoot" in text):
            boxes += [("target", list(b[:4])) for b in moving_targets(image)]
        if "paddle" in text:
            ball = paddle_ball(image)
            if ball:
                boxes.append(
                    ("ball", [ball[0] - 6, ball[1] - 6, ball[0] + 6, ball[1] + 6])
                )
        # Unlabelled colored rectangles; never claim they are start buttons.
        w, h = image.size
        scale = max(4, math.ceil(w / 300))
        a = np.asarray(image.resize((w // scale, h // scale))).astype(float)
        mask = (a.max(-1) - a.min(-1) > 65) & (a.max(-1) > 100)
        for b in components(mask, scale=scale, minimum=12):
            bw, bh = b[2] - b[0], b[3] - b[1]
            if (
                1.7 < bw / max(bh, 1) < 7
                and w * 0.06 < bw < w * 0.65
                and h * 0.018 < bh < h * 0.16
                and b[4] * scale**2 / (bw * bh) > 0.65
                and len(boxes) < 24
            ):
                boxes.append(("colored_region", list(b[:4])))
        return boxes[:24]

    def observe(self, obs):
        if self.last_frame == (obs.frame, obs.elapsed_s):
            return
        image = rgb(obs.image)
        old = self.objects
        fresh, used = [], set()
        for kind, box in self.detect(obs):
            candidates = []
            for obj in old:
                if obj["id"] in used or obj["kind"] != kind:
                    continue
                distance = math.dist(center(box), obj["center"])
                # Static geometry may retain identity across a slow model call.
                gap = obs.elapsed_s - obj["observed_s"]
                bound = (
                    max(12, 0.025 * obs.info["width"])
                    if kind in {"card", "colored_region"}
                    else max(35, 0.08 * obs.info["width"])
                )
                if distance < bound and (
                    kind in {"card", "colored_region"} or gap <= 0.6
                ):
                    candidates.append((distance, obj))
            if candidates:
                identifier = min(candidates, key=lambda p: p[0])[1]["id"]
            else:
                self.next_id += 1
                identifier = "o" + str(self.next_id)
            used.add(identifier)
            fresh.append(
                {
                    "id": identifier,
                    "kind": kind,
                    "box": box,
                    "center": center(box),
                    "observed_s": obs.elapsed_s,
                }
            )
        self.objects = fresh
        if self.previous_image is not None:
            delta = change(self.previous_image, image)
            local = None
            p = self.previous_action["params"]
            if "x" in p and "y" in p:
                x, y = p["x"], p["y"]
                box = (
                    max(0, x - 24),
                    max(0, y - 24),
                    min(image.width, x + 24),
                    min(image.height, y + 24),
                )
                local = change(self.previous_image.crop(box), image.crop(box))
            self.effect = {
                "status": "measured",
                "screen_change": round(delta, 5),
                "local_change": None if local is None else round(local, 5),
                "same_action_count": self.repeats,
                "ack": {
                    k: obs.last_action[k]
                    for k in ["ok", "error", "dropped"]
                    if k in obs.last_action
                },
                "observed_frame": obs.frame,
                "warning": "No visible response to repeated input; inspect controls or choose another target."
                if self.repeats >= 3 and delta < 0.006
                else "",
                "interpretation": "Pixel change only; animation can change pixels without progress.",
            }
        self.observation = obs
        self.last_frame = (obs.frame, obs.elapsed_s)

    def record_action(self, action, obs):
        if action.tool == "skip" or action.meta.get("source") == "planning_yield":
            return
        request = {"tool": action.tool, "params": dict(action.params)}
        old = self.previous_action
        same = old == request
        if old and old["tool"] == request["tool"] == "click":
            a, b = old["params"], request["params"]
            same = (
                a.get("button") == b.get("button")
                and math.dist((a["x"], a["y"]), (b["x"], b["y"])) <= 24
            )
        self.repeats = self.repeats + 1 if same else 1
        self.previous_action = request
        self.previous_image = rgb(obs.image)

    def call(self, name, args, obs):
        from gga.protocol import Action, validate

        if name not in SCHEMAS or not isinstance(args, dict):
            raise ValueError("unknown tool or non-object args")
        allowed = {
            "vision": set(),
            "effect": set(),
            "input_program": {"keys", "buttons", "duration_ms"},
            "wait_change": {"timeout_ms"},
            "notes": {"key", "value"},
            "object_action": {"object_id", "mode"},
        }
        if set(args) - allowed[name]:
            raise ValueError("unexpected tool arguments")
        if name == "vision":
            return {
                "objects": self.objects[:24],
                "frame": obs.frame,
                "time_s": obs.elapsed_s,
                "identity": "approximate geometric association; may be lost",
            }, None
        if name == "effect":
            return self.effect, None
        if name == "notes":
            key = args.get("key")
            if not isinstance(key, str) or not 1 <= len(key) <= 32:
                raise ValueError("note key must be 1..32 characters")
            if "value" in args:
                value = args["value"]
                if not isinstance(value, str) or len(value) > 300:
                    raise ValueError("note value must be short text")
                self.notes[key] = value
                self.notes.move_to_end(key)
                while len(self.notes) > 12:
                    self.notes.popitem(last=False)
            return {
                "key": key,
                "value": self.notes.get(key),
                "source": "agent_written_unverified",
            }, None
        if name == "input_program":
            keys, buttons = args.get("keys", []), args.get("buttons", [])
            duration = args.get("duration_ms", 500)
            if (
                not isinstance(keys, list)
                or not isinstance(buttons, list)
                or len(keys) > 4
                or len(buttons) > 1
            ):
                raise ValueError("bounded key/button lists required")
            if not keys and not buttons:
                raise ValueError("empty input program; use wait_change")
            if type(duration) is not int or not 100 <= duration <= 1500:
                raise ValueError("duration must be integer 100..1500ms")
            controls = obs.info.get("controls", "")
            if not all(documented_key(k, controls) for k in keys):
                raise ValueError("key absent from public controls")
            if buttons and (
                buttons != ["left"]
                or not any(
                    x in controls.lower() for x in ["click", "mouse", "left button"]
                )
            ):
                raise ValueError("button absent from public controls")
            params = {
                "steps": [{"duration_ms": duration, "keys": keys, "buttons": buttons}]
            }
            params = validate("sequence", params, obs.info["width"], obs.info["height"])
            return {"status": "requested", "duration_ms": duration}, Action(
                "sequence",
                params,
                {"source": "host_tool_input_program", "bounded_host_input": True},
            )
        if name == "wait_change":
            timeout = args.get("timeout_ms", 300)
            if type(timeout) is not int or not 100 <= timeout <= 1000:
                raise ValueError("wait timeout must be integer 100..1000ms")
            self.wait = {
                "until": obs.elapsed_s + timeout / 1000,
                "image": rgb(obs.image),
                "steps": 0,
            }
            return {"status": "waiting", "timeout_ms": timeout}, Action(
                "skip", {}, {"source": "host_tool_wait"}
            )
        identifier, mode = args.get("object_id"), args.get("mode", "click")
        if mode not in {"click", "move"} or not isinstance(identifier, str):
            raise ValueError("object_action requires ID and click/move")
        if not any(x["id"] == identifier for x in self.objects):
            return {"status": "object_not_visible", "object_id": identifier}, None
        self.pending_object = {"id": identifier, "mode": mode}
        return {
            "status": "awaiting_next_normal_observation",
            "object_id": identifier,
        }, Action("skip", {}, {"source": "host_tool_object_yield"})

    def service(self, obs):
        from gga.protocol import Action

        if self.pending_object:
            request = self.pending_object
            self.pending_object = None
            obj = next((x for x in self.objects if x["id"] == request["id"]), None)
            if obj is None:
                return Action("skip", {}, {"source": "host_tool_object_lost"}), {
                    "tool": "object_action",
                    "result": {"status": "lost_no_action", "object_id": request["id"]},
                }
            params = dict(zip(["x", "y"], map(round, obj["center"])))
            if request["mode"] == "click":
                params["button"] = "left"
            return Action(
                request["mode"],
                params,
                {
                    "source": "host_tool_object_action",
                    "public_object": obj,
                    "tool_grounded": True,
                },
            ), {
                "tool": "object_action",
                "result": {
                    "status": "requesting_execution",
                    "object_id": obj["id"],
                    "frame": obs.frame,
                },
            }
        if self.wait:
            state = self.wait
            state["steps"] += 1
            delta = change(state["image"], rgb(obs.image))
            if (
                delta >= 0.012
                or obs.elapsed_s >= state["until"]
                or state["steps"] >= 12
            ):
                self.wait = None
                return None, {
                    "tool": "wait_change",
                    "result": {
                        "status": "changed" if delta >= 0.012 else "timeout",
                        "screen_change": round(delta, 5),
                        "frame": obs.frame,
                    },
                }
            return Action("skip", {}, {"source": "host_tool_wait"}), None
        return None, None
