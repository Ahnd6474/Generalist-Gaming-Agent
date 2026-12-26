"""Optional main-selected host tools in the dynamic call-return runtime."""

from __future__ import annotations

import json
import time

from gga.protocol import Action, validate

from submission.delegation import ROLES
from submission.graph_interface import structured_response
from submission.public_tools import SCHEMAS, PublicToolbox
from submission.visual_motor import VisualMotor

from .motor_agent import MotorDelegatingAgent
from .point_head import pointer_slots


class ToolDelegatingAgent(MotorDelegatingAgent):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.toolbox = PublicToolbox()

    def build_agent_request(self, obs, tools, frame, elapsed):
        request = super().build_agent_request(obs, tools, frame, elapsed)
        if frame.agent in {"main", "skill"}:
            extension = (
                "\nHOST TOOL EXTENSION: You may also emit op=tool. "
                "These are local public-observation tools, distinct from GAME tools. "
                'Form: {"op":"tool","name":"vision","args":{}}. '
                "A read tool returns to this SAME role, which must then act/call. "
                "Use vision then object_action for an object you can identify. "
                "Use input_program to hold documented controls rather than repeatedly tap; "
                "use effect after uncertain input; wait_change for animations; notes for shared facts. "
                "Never claim pixel change proves game success. Do not repeatedly inspect unchanged data. "
                "Tools are optional; direct game act/call remains valid. "
                "Additional allowed op: tool. Available host tool schemas: "
                + json.dumps(SCHEMAS, separators=(",", ":"))
                + '\nExamples: {"op":"tool","name":"effect","args":{}}; '
                '{"op":"tool","name":"input_program","args":{"keys":["ArrowLeft"],"duration_ms":500}}. '
                'Return ONE JSON object only, starting with {"op":.'
            )
            request["messages"][0]["content"] += extension
            for part in request["messages"][1]["content"]:
                if part.get("type") != "text":
                    continue
                try:
                    value = json.loads(part["text"])
                except (ValueError, TypeError):
                    continue
                if value.get("active_agent") == frame.agent:
                    value["allowed_operations"].append("tool")
                    value["host_tools_available"] = list(SCHEMAS)
                    part["text"] = json.dumps(value)
            request["metadata"]["host_tools_version"] = "public-tools-v1"
        return request

    def _tool_return(self, frame, name, result):
        # Data returned by a tool is labelled, never promoted to system instructions.
        frame.inbox.append(
            {
                "agent": "host_tool",
                "tool": name,
                "result": result,
                "host_generated": True,
            }
        )

    def _host_action(self, action, obs, result):
        self._begin_step(obs)
        self.decision_id += 1
        if result and self.stack:
            self._tool_return(self.stack[-1], result["tool"], result["result"])
        self.last_trace = {
            "decision_id": self.decision_id,
            "events": [
                {
                    "agent": "host_tool",
                    "operation": "act",
                    "source": action.meta.get("source"),
                    "result": result,
                }
            ],
            "status": "complete",
            "calls": 0,
            "control_owner": self.stack[-1].id if self.stack else None,
            "depth": len(self.stack),
        }
        action.meta["delegation"] = self.last_trace
        self.recent.append(
            {
                "observed_frame": obs.frame,
                "elapsed_s": obs.elapsed_s,
                "requested": {"tool": action.tool, "params": action.params},
                "latency_ms": 0,
            }
        )
        self.toolbox.record_action(action, obs)
        return action

    def step(self, obs, tools):
        from gga.protocol import Action

        started = time.monotonic()
        self.finalization_observation = None
        if obs.elapsed_s < self.last_elapsed:
            self.motor = VisualMotor(lease_steps=12)
            self.pending_pointer = None
            self.toolbox = PublicToolbox()
        self.toolbox.observe(obs)
        service, result = self.toolbox.service(obs)
        if service is not None:
            return self._host_action(service, obs, result)
        if result and self.stack:
            self._tool_return(self.stack[-1], result["tool"], result["result"])
        self.motor.observe(obs)
        pending = self.pending_pointer
        if pending is not None:
            self.pending_pointer = None
            self._begin_step(obs)
            self.decision_id += 1
            cached = self.finalize(pending, obs)
            source = "late_grounded_skill"
        else:
            cached = (
                self.motor.cached(obs) if self.stack and len(self.stack) == 1 else None
            )
            source = "public_pixel_skill"
            if cached is None:
                action = self._model_step(obs, tools)
                if action.meta.get("bounded_host_input") or action.meta.get(
                    "source", ""
                ).startswith("host_tool_"):
                    self.motor.remaining = 0
                    self.toolbox.record_action(action, obs)
                    return action
                if self.pointer_requires_refresh(action, obs):
                    self.pending_pointer = action
                    self.last_trace["deferred_pointer"] = True
                    yield_action = Action(
                        "skip",
                        {},
                        {
                            "source": "planning_yield",
                            "deferred_intent": {
                                "tool": action.tool,
                                "params": dict(action.params),
                            },
                            "instruction": "Refresh through the next normal public observation before physical pointing.",
                        },
                    )
                    if self.recent:
                        self.recent[-1]["requested"] = {"tool": "skip", "params": {}}
                    return yield_action
                # Only stationary documented hold-fire programs may be extended.
                if pointer_slots({'op':'act','tool':action.tool,'params':action.params}):
                    prepared=self.finalize(action,obs)
                    prepared.meta['pointer_timing']={'mode':'immediate_current_observation','frame':obs.frame}
                else:
                    prepared = self.motor.prepare(action, obs, from_main=len(self.stack) == 1)
                self.toolbox.record_action(prepared, obs)
                return prepared
            self._begin_step(obs)
            self.decision_id += 1
            self.stack[0].actions += 1
        self.last_trace = {
            "decision_id": self.decision_id,
            "events": [
                {
                    "agent": "skill",
                    "operation": "act",
                    "backend": "public_pixels",
                    "authorized_by": "previous_main_pointer_action",
                    "remaining_lease_steps": self.motor.remaining,
                }
            ],
            "status": "complete",
            "control_owner": self.stack[-1].id,
            "depth": len(self.stack),
            "calls": 0,
            "latency_ms": (time.monotonic() - started) * 1000,
        }
        cached.meta.update(source=source, delegation=self.last_trace)
        self.recent.append(
            {
                "observed_frame": obs.frame,
                "elapsed_s": obs.elapsed_s,
                "requested": {"tool": cached.tool, "params": cached.params},
                "latency_ms": self.last_trace["latency_ms"],
            }
        )
        self.toolbox.record_action(cached, obs)
        return cached

    def _model_step(self, obs, tools):
        reset = obs.elapsed_s < self.last_elapsed or (
            obs.elapsed_s == self.last_elapsed and not obs.last_action
        )
        reset |= any(
            x.get("code") in {"reload", "relaunch"}
            for x in obs.last_action.get("dropped", [])
        )
        self._begin_step(obs)
        if reset or not self.stack:
            self._reset()
        self.decision_id += 1
        cfg = self.delegation_config
        started = self.clock()
        trace = {"decision_id": self.decision_id, "events": [], "status": "running"}
        self.last_trace = trace
        try:
            if len(self.stack) > 1 and self.stack[-1].actions >= cfg.max_frame_actions:
                child = self._return(
                    {"status": "subtask_action_budget_exhausted"}, host=True
                )
                trace["host_return"] = child.id
            for _ in range(cfg.max_calls):
                elapsed = self.clock() - started
                if elapsed >= cfg.max_time_s:
                    raise ValueError("internal wall-time budget exhausted")
                frame = self.stack[-1]
                request = self.build_agent_request(obs, tools, frame, elapsed)
                response = self.backend.complete(request)
                event = {
                    "frame_id": frame.id,
                    "agent": frame.agent,
                    "parent_id": self.stack[-2].id if len(self.stack) > 1 else None,
                    "sample_id": response.get("_sample_id"),
                    "operation": "invalid",
                }
                trace["events"].append(event)
                value = structured_response(response)
                if not isinstance(value, dict):
                    raise TypeError("internal response must be an object")
                # Read-only compatibility with existing actor responses.
                op = value.get("op", "act" if "tool" in value else None)
                event["operation"] = op
                if self.clock() - started >= cfg.max_time_s:
                    raise ValueError("model reply arrived after internal deadline")
                if "memory" in value:
                    if not isinstance(value["memory"], str):
                        raise ValueError("memory must be text")
                    frame.memory = value["memory"][: cfg.max_context_chars]
                if op == "call":
                    callee, task, context = (
                        value.get("agent"),
                        value.get("task"),
                        value.get("context", {}),
                    )
                    permitted = (
                        set(ROLES)
                        if frame.agent in {"main", "skill"}
                        else {"perceive", "critic"}
                    )
                    if callee not in permitted or callee in {
                        f.agent for f in self.stack
                    }:
                        raise ValueError("invalid or recursive sub-agent call")
                    if len(self.stack) >= cfg.max_depth:
                        raise ValueError("sub-agent depth exceeded")
                    if (
                        not isinstance(task, str)
                        or not task.strip()
                        or not isinstance(context, dict)
                    ):
                        raise ValueError("call needs a task and object context")
                    if len(json.dumps(context)) > cfg.max_context_chars:
                        raise ValueError("subtask context too large")
                    child = self._frame(callee, task[: cfg.max_context_chars], context)
                    self.stack.append(child)
                    event["child_id"] = child.id
                elif op == "return":
                    if len(self.stack) == 1:
                        raise ValueError("main cannot return")
                    result = value.get("result")
                    if (
                        not isinstance(result, dict)
                        or len(json.dumps(result)) > cfg.max_context_chars
                    ):
                        raise ValueError("return needs a bounded object result")
                    child = self._return(result)
                    event["resume_frame_id"] = self.stack[-1].id
                    event["returned_frame_id"] = child.id
                elif op == "tool" or (op == "act" and value.get("tool") in SCHEMAS):
                    if frame.agent not in {"main", "skill"}:
                        raise ValueError(
                            "advisory frames must return, not execute host tools"
                        )
                    name = value.get("name", value.get("tool"))
                    args = value.get("args", value.get("params", {}))
                    event["tool_call"] = {"name": name, "args": args}
                    try:
                        result, physical = self.toolbox.call(name, args, obs)
                    except (ValueError, TypeError) as exc:
                        result, physical = (
                            {"status": "tool_error", "error": str(exc)[:180]},
                            None,
                        )
                    event["tool_result"] = result
                    self._tool_return(frame, name, result)
                    if physical is not None:
                        frame.actions += 1
                        trace.update(
                            status="complete",
                            control_owner=frame.id,
                            depth=len(self.stack),
                            calls=len(trace["events"]),
                        )
                        action = physical
                        action.meta["delegation"] = trace
                        break
                elif op == "act":
                    if frame.agent not in {"main", "skill"}:
                        raise ValueError("advisory sub-agent cannot control the game")
                    tool = value.get("tool")
                    if tool not in {t.name for t in tools}:
                        raise ValueError("unavailable game tool")
                    params = value.get("params", {})
                    if not isinstance(params, dict):
                        raise ValueError("params must be an object")
                    params = validate(
                        tool, params, obs.info["width"], obs.info["height"]
                    )
                    frame.actions += 1
                    trace.update(
                        status="complete",
                        control_owner=frame.id,
                        depth=len(self.stack),
                        calls=len(trace["events"]),
                    )
                    action = Action(
                        tool,
                        params,
                        {"source": "delegating_agent", "delegation": trace},
                    )
                    break
                else:
                    raise ValueError("unknown internal operation")
            else:
                raise ValueError("internal call budget exhausted")
        except Exception as exc:  # noqa: BLE001 - isolate arbitrary model backends
            detail = (
                str(exc)[:200] if isinstance(exc, ValueError) else type(exc).__name__
            )
            self.last_error = detail
            trace.update(status="fallback", error=detail, calls=len(trace["events"]))
            # Do not leave a poisoned advisory frame suspended forever.
            while len(self.stack) > 1:
                self._return({"status": "runtime_error"}, host=True)
            action = Action(
                "skip",
                {},
                {"source": "delegating_fallback", "error": detail, "delegation": trace},
            )
        trace["latency_ms"] = round((self.clock() - started) * 1000, 2)
        action.meta["latency_ms"] = trace["latency_ms"]
        self.recent.append(
            {
                "observed_frame": obs.frame,
                "elapsed_s": obs.elapsed_s,
                "requested": {"tool": action.tool, "params": action.params},
                "latency_ms": trace["latency_ms"],
            }
        )
        if trace["status"] == "complete":
            self.last_error = ""
        return action
