"""Exact namespace interoperability: normalize formatting, never invent an action."""

from __future__ import annotations

import copy
import json


def normalize(value, physical_names, role):
    if not isinstance(value, dict) or role not in {"main", "skill"}:
        return value, None
    changed = copy.deepcopy(value)
    if value.get("op") == "tool":
        name = value.get("name", value.get("tool"))
        params = value.get("args", value.get("params", {}))
        if name not in physical_names or not isinstance(params, dict):
            return value, None
        changed = {"op": "act", "tool": name, "params": copy.deepcopy(params)}
        if "memory" in value:
            changed["memory"] = value["memory"]
        return changed, "physical_game_tool_requested_in_host_namespace"
    if (
        value.get("op") == "act"
        and value.get("tool") in physical_names
        and "params" not in value
        and isinstance(value.get("args"), dict)
    ):
        changed["params"] = changed.pop("args")
        return changed, "physical_game_args_alias"
    return value, None


class NamespaceBackend:
    def __init__(self, backend):
        self.backend = backend

    def __getattr__(self, name):
        return getattr(self.backend, name)

    def complete(self, request):
        from submission.graph_interface import structured_response

        from .point_head import pointer_slots

        response = self.backend.complete(request)
        try:
            value = structured_response(response)
        except (ValueError, TypeError):
            return response
        metadata = request.get("metadata", {})
        normalized, reason = normalize(
            value, metadata.get("physical_tool_names", []), metadata.get("agent_role")
        )
        if reason is None:
            return response
        converted = copy.deepcopy(response)
        converted["choices"][0]["message"]["content"] = json.dumps(
            normalized, separators=(",", ":")
        )
        calls = getattr(self.backend, "calls", [])
        if calls:
            # Keep the ORIGINAL response / token IDs. Normalization is an explicit
            # deterministic host operation, not a fabricated model sample.
            calls[-1]["namespace_normalization"] = {
                "reason": reason,
                "original": value,
                "normalized": normalized,
            }
        if (
            metadata.get("agent_role") == "main"
            and hasattr(self.backend, "refine")
            and pointer_slots(normalized)
        ):
            self.backend.pointer_request = copy.deepcopy(request)
            self.backend.pointer_value = {
                "op": "act",
                "tool": normalized["tool"],
                "params": normalized.get("params", {}),
            }
            if calls:
                self.backend.pointer_call = calls[-1]
        return converted


from .tool_agent import ToolDelegatingAgent


class NamespaceToolAgent(ToolDelegatingAgent):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.backend = NamespaceBackend(self.backend)

    def build_agent_request(self, obs, tools, frame, elapsed):
        request = super().build_agent_request(obs, tools, frame, elapsed)
        # Public tool availability already appears in the prompt. This metadata
        # scopes the host adapter and does not add instructions/model context.
        request["metadata"]["physical_tool_names"] = [t.name for t in tools]
        return request
