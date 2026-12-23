"""Corrected tool runtime with explicit object state, read guard and tracking."""

from __future__ import annotations

import copy
import json

from submission.graph_interface import structured_response
from submission.grounded_tools import GroundedToolbox
from submission.public_tools import SCHEMAS as OLD_SCHEMAS

from .tool_namespace import NamespaceBackend, NamespaceToolAgent


class GroundedNamespaceBackend(NamespaceBackend):
    def complete(self, request):
        response = super().complete(request)
        try:
            value = structured_response(response)
        except (ValueError, TypeError):
            return response
        if (
            isinstance(value, dict)
            and value.get("op") == "act"
            and value.get("tool")
            in {"track_paddle", "navigate_maze", "hold_pointer", "release_inputs"}
            and request.get("metadata", {}).get("agent_role") in {"main", "skill"}
        ):
            canonical = {
                "op": "tool",
                "name": value["tool"],
                "args": value.get("args", value.get("params", {})),
            }
            if "memory" in value:
                canonical["memory"] = value["memory"]
            changed = copy.deepcopy(response)
            changed["choices"][0]["message"]["content"] = json.dumps(
                canonical, separators=(",", ":")
            )
            if getattr(self.backend, "calls", None):
                self.backend.calls[-1]["host_alias_normalization"] = {
                    "original": value,
                    "normalized": canonical,
                }
            return changed
        return response


class GroundedToolAgent(NamespaceToolAgent):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.toolbox = GroundedToolbox()
        self.backend = GroundedNamespaceBackend(self.backend.backend)

    def build_agent_request(self, obs, tools, frame, elapsed):
        if self.toolbox.auto_snapshot is not None:
            prior = next(
                (
                    i
                    for i in reversed(range(len(frame.inbox)))
                    if frame.inbox[i].get("tool") == "vision"
                    and frame.inbox[i].get("host_generated")
                ),
                None,
            )
            if prior is not None:
                frame.inbox.pop(prior)
                frame.inbox.append(
                    {
                        "agent": "host_tool",
                        "tool": "vision",
                        "result": copy.deepcopy(self.toolbox.auto_snapshot),
                        "host_generated": True,
                        "origin": "bounded_refresh_of_requested_vision",
                    }
                )
        request = super().build_agent_request(obs, tools, frame, elapsed)
        if frame.agent in {"main", "skill"}:
            old = json.dumps(OLD_SCHEMAS, separators=(",", ":"))
            available = self.toolbox.schemas(obs)
            new = json.dumps(available, separators=(",", ":"))
            if request["messages"][0]["content"].count(old) != 1:
                raise ValueError("host schema upgrade mismatch")
            request["messages"][0]["content"] = request["messages"][0][
                "content"
            ].replace(old, new)
            for part in request["messages"][1]["content"]:
                if part.get("type") != "text":
                    continue
                try:
                    value = json.loads(part["text"])
                except (ValueError, TypeError):
                    continue
                if isinstance(value, dict) and value.get("active_agent") == frame.agent:
                    value["host_tools_available"] = list(available)
                    part["text"] = json.dumps(value)
            request["messages"][0]["content"] += (
                "\nOBJECT/READ CONTRACT: Object order is arbitrary and IDs are opaque. "
                "Select by the task, visible state, selectable flag, face group and geometry; never by first list position. "
                "Do not click revealed/matched cards. Use current returned objects before re-reading. "
                "A repeated vision call on the same observation yields a fresh normal observation instead of another internal model call. "
                "Only the advertised host tools apply to the current public controls and visible scene. "
                "A click is a short tap for UI/buttons/cards. Follow the documented game controls. "
                "Choose a direct physical action when its public control is clear; advisory calls must produce an executable recommendation, not another generic request to inspect. "
                'Emit one JSON object only, starting with {"op":.'
            )
            request["messages"][1]["content"].append(
                {
                    "type": "text",
                    "text": json.dumps(
                        {
                            "public_tool_state": {
                                "already_inspected_this_observation": self.toolbox.last_vision
                                == (obs.frame, obs.elapsed_s),
                                "duplicate_read_yields": self.toolbox.duplicate_yields,
                                "paddle_tracking_available": "track_paddle"
                                in available,
                                "pointer_hold_available": "hold_pointer" in available,
                                "maze_navigation_available": "walls block"
                                in obs.info.get("controls", "").lower(),
                                "tracking_lease_active": self.toolbox.tracker
                                is not None,
                            }
                        }
                    ),
                }
            )
            if "hold_pointer" in available:
                request["messages"][0]["content"] += (
                    " Use hold_pointer for documented continuous left-button firing, optional simultaneous movement and automatic release. release_inputs stops it immediately."
                )
            if "track_paddle" in available:
                request["messages"][0]["content"] += (
                    " For a visible paddle/ball, track_paddle uses a bounded public-pixel control lease; it never starts/serves the game."
                )
            if "navigate_maze" in available:
                request["messages"][0]["content"] += (
                    " navigate_maze plans bounded multi-cell taps from visible pixels."
                )
            request["metadata"]["host_tools_version"] = (
                "grounded-tools-v3-explicit-hold"
            )
        return request

    def step(self, obs, tools):
        if obs.elapsed_s < self.last_elapsed:
            self.toolbox = GroundedToolbox()
            from submission.visual_motor import VisualMotor

            self.motor = VisualMotor(lease_steps=12)
            self.pending_pointer = None
            self._reset()
            self.last_elapsed = -1
        return super().step(obs, tools)
