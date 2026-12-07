"""An explicit, serializable action vocabulary shared by training and inference.

Mouse coordinates are relative in the vocabulary and reconstructed as pixels.
Encoding compares the reconstructed action exactly; unsupported demonstrations
are reported rather than silently assigned to a different action.
"""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

from gga.protocol import Action, normalize_key, validate


def _canonical(action: Action, width: int, height: int) -> dict:
    params = validate(action.tool, deepcopy(action.params), width, height)

    def clean(value):
        if not isinstance(value, dict):
            return value
        result = dict(value)
        if "key" in result:
            result["key"] = normalize_key(result["key"])
        if "keys" in result:
            result["keys"] = sorted({normalize_key(key) for key in result["keys"]})
        if "buttons" in result:
            result["buttons"] = sorted(set(result["buttons"]))
        if "steps" in result:
            result["steps"] = [clean(step) for step in result["steps"]]
        return result

    params = clean(params)
    if action.tool == "press_key":
        params.setdefault("hold_ms", 100)
    if action.tool in {"click", "drag"}:
        params.setdefault("button", "left")
    if action.tool == "sequence":
        for step in params["steps"]:
            step.setdefault("keys", [])
            step.setdefault("buttons", [])
            if "duration_ms" in step and step["duration_ms"] % 50 == 0:
                step["duration_frames"] = step.pop("duration_ms") // 50
    return {"tool": action.tool, "params": params}


def _key(value: dict) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _coordinates(params: dict, width: int, height: int, *, relative: bool) -> dict:
    result = deepcopy(params)
    for name, extent in (("x", width), ("x2", width), ("y", height), ("y2", height)):
        if name in result:
            if relative:
                result[name] = round(result[name] / max(1, extent - 1), 10)
            else:
                value = result[name]
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise TypeError("action vocabulary coordinates must be numbers")
                if not 0 <= value <= 1:
                    raise ValueError(
                        "action vocabulary coordinates must be finite numbers in [0, 1]"
                    )
                result[name] = round(value * (extent - 1))
    if "steps" in result:
        result["steps"] = [
            _coordinates(step, width, height, relative=relative)
            for step in result["steps"]
        ]
    return result


class ActionCatalog:
    def __init__(self, entries=()):
        self.entries = []
        self._keys = set()
        self._lookups = {}
        for entry in entries:
            if not isinstance(entry, dict) or set(entry) != {"tool", "params"}:
                raise ValueError("each action entry must contain tool and params")
            candidate = deepcopy(entry)
            if not isinstance(candidate["params"], dict):
                raise TypeError("action parameters must be an object")
            params = _coordinates(candidate["params"], 1001, 1001, relative=False)
            _canonical(Action(candidate["tool"], params), 1001, 1001)
            key = _key(candidate)
            if key not in self._keys:
                self.entries.append(candidate)
                self._keys.add(key)

    def __len__(self):
        return len(self.entries)

    def add(self, action: Action, width: int, height: int, *, limit=1024) -> bool:
        entry = _canonical(action, width, height)
        entry["params"] = _coordinates(entry["params"], width, height, relative=True)
        key = _key(entry)
        if key in self._keys:
            return True
        if len(self) >= limit:
            return False
        self.entries.append(entry)
        self._keys.add(key)
        self._lookups.clear()
        return True

    def decode(self, index: int, width: int, height: int) -> Action:
        if type(index) is not int or not 0 <= index < len(self):
            raise ValueError("action index is outside the vocabulary")
        entry = self.entries[index]
        params = _coordinates(entry["params"], width, height, relative=False)
        return Action(entry["tool"], validate(entry["tool"], params, width, height))

    def encode(self, action: Action, width: int, height: int) -> int | None:
        size = (width, height)
        if size not in self._lookups:
            lookup = {}
            for index in range(len(self)):
                lookup.setdefault(
                    _key(_canonical(self.decode(index, width, height), width, height)),
                    index,
                )
            self._lookups[size] = lookup
        return self._lookups[size].get(_key(_canonical(action, width, height)))

    def to_dict(self):
        return {
            "version": 1,
            "coordinates": "relative",
            "actions": deepcopy(self.entries),
        }

    @classmethod
    def from_dict(cls, value):
        if (
            not isinstance(value, dict)
            or value.get("version") != 1
            or value.get("coordinates") != "relative"
        ):
            raise ValueError("unsupported action vocabulary format")
        entries = value.get("actions")
        if not isinstance(entries, list) or not 1 <= len(entries) <= 4096:
            raise ValueError("action vocabulary must contain 1 to 4096 entries")
        return cls(entries)

    @classmethod
    def load(cls, path: Path):
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))

    def save(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def default(cls):
        catalog = cls()
        add = lambda action: catalog.add(action, 1001, 1001)
        add(Action("skip"))
        add(Action("wait", {"duration_ms": 200, "release_inputs": True}))
        for key in [
            "ArrowLeft",
            "ArrowRight",
            "ArrowUp",
            "ArrowDown",
            "Space",
            "Enter",
            "r",
            "w",
            "a",
            "s",
            "d",
            "q",
            "e",
            "Escape",
        ]:
            add(Action("press_key", {"key": key}))
        for keys in [
            ["ArrowLeft"],
            ["ArrowRight"],
            ["ArrowUp"],
            ["ArrowDown"],
            ["ArrowLeft", "ArrowUp"],
            ["ArrowRight", "ArrowUp"],
            ["ArrowLeft", "ArrowDown"],
            ["ArrowRight", "ArrowDown"],
            ["w"],
            ["a"],
            ["s"],
            ["d"],
        ]:
            add(
                Action(
                    "sequence",
                    {
                        "steps": [
                            {"keys": keys, "duration_frames": 4},
                            {"keys": [], "buttons": [], "duration_frames": 0},
                        ]
                    },
                )
            )
        for x in (125, 375, 500, 625, 875):
            for y in (125, 375, 500, 625, 875):
                add(Action("click", {"x": x, "y": y}))
                add(Action("move", {"x": x, "y": y}))
                add(
                    Action(
                        "sequence",
                        {
                            "steps": [
                                {
                                    "buttons": ["left"],
                                    "x": x,
                                    "y": y,
                                    "duration_frames": 4,
                                },
                                {"keys": [], "buttons": [], "duration_frames": 0},
                            ]
                        },
                    )
                )
        return catalog
