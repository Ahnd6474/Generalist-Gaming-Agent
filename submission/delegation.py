"""Dynamic main/sub-agent call-return execution; no fixed graph router."""

from __future__ import annotations

import copy
import json
import os
import time
from dataclasses import dataclass, field

from gga.protocol import Action, validate

if __package__:
    from .delegation_prompts import (
        PROMPT_VERSION,
        allowed_operations,
        build_role_prompt,
        role_instruction,
    )
    from .graph_interface import structured_response
    from .llm_interface import LLMAgent, LLMConfig
else:
    from delegation_prompts import (
        PROMPT_VERSION,
        allowed_operations,
        build_role_prompt,
        role_instruction,
    )
    from graph_interface import structured_response
    from llm_interface import LLMAgent, LLMConfig

ROLES = {
    "coach": "Return a short plan based on visible evidence and controls.",
    "critic": "Check the caller's proposal against visible evidence; return corrections.",
    "perceive": "Describe only relevant visible state; acknowledge uncertainty.",
    "skill": "Execute the caller's bounded subtask, then return its observed result.",
}


@dataclass(frozen=True)
class DelegationConfig:
    max_calls: int = 6
    max_depth: int = 3
    max_tokens: int = 96
    max_time_s: float = 20
    max_frame_actions: int = 8
    max_context_chars: int = 2000
    strip_public_identity: bool = True
    diagnostic_delegate_first: bool = False

    def __post_init__(self):
        if any(
            type(x) is not int or x < 1
            for x in [
                self.max_calls,
                self.max_depth,
                self.max_tokens,
                self.max_frame_actions,
                self.max_context_chars,
            ]
        ):
            raise ValueError("positive integer execution budgets required")
        if not 0 < self.max_time_s <= 120:
            raise ValueError("invalid call time budget")

    @classmethod
    def load(cls, path):
        return cls(**json.loads(open(path, encoding="utf8").read()))


@dataclass
class Frame:
    id: int
    agent: str
    task: str
    context: dict = field(default_factory=dict)
    inbox: list = field(default_factory=list)
    memory: str = ""
    actions: int = 0


class DelegatingAgent(LLMAgent):
    """Main and skill frames may act; advisory frames return structured results."""

    def __init__(self, backend=None, config=None, delegation_config=None, clock=None):
        super().__init__(
            backend, config or LLMConfig.from_env(default_model="Qwen/Qwen3.5-4B")
        )
        path = os.getenv("GGA_DELEGATION_CONFIG")
        self.delegation_config = delegation_config or (
            DelegationConfig.load(path) if path else DelegationConfig()
        )
        self.clock = clock or time.monotonic
        self.stack = []
        self.next_frame_id = 0
        self.last_trace = {}
        self.decision_id = 0
        self.diagnostic_decision_id = 1

    def _frame(self, agent, task="", context=None):
        self.next_frame_id += 1
        return Frame(self.next_frame_id, agent, task, context or {})

    def _reset(self):
        self.stack = [self._frame("main")]
        self.lessons.clear()
        self.recent.clear()

    def build_agent_request(self, obs, tools, frame, elapsed):
        safe = copy.copy(obs)
        safe.info = dict(obs.info)
        if self.delegation_config.strip_public_identity:
            for key in ["game_id", "title", "genre"]:
                safe.info.pop(key, None)
        self.memory = frame.memory
        request = super().build_request(safe, tools)
        cfg = self.delegation_config
        permitted = (
            list(ROLES) if frame.agent in {"main", "skill"} else ["perceive", "critic"]
        )
        permitted = [a for a in permitted if a not in {f.agent for f in self.stack}]
        if len(self.stack) >= cfg.max_depth:
            permitted = []
        diagnostic = (
            cfg.diagnostic_delegate_first
            and frame.agent == "main"
            and not frame.inbox
            and self.decision_id == self.diagnostic_decision_id
        )
        prompt = build_role_prompt(
            frame.agent,
            permitted,
            [{"name": t.name, "parameters": t.parameters} for t in tools],
            diagnostic=diagnostic,
        )
        request["messages"][0]["content"] = prompt
        request["messages"][1]["content"].append(
            {
                "type": "text",
                "text": json.dumps(
                    {
                        "active_agent": frame.agent,
                        "task": frame.task,
                        "task_context": frame.context,
                        "returned_results": frame.inbox[-3:],
                        "call_depth": len(self.stack),
                        "frame_id": frame.id,
                        "parent_frame_id": self.stack[-2].id
                        if len(self.stack) > 1
                        else None,
                        "inference_elapsed_s": round(elapsed, 3),
                        "remaining_internal_calls": cfg.max_calls
                        - len(self.last_trace.get("events", [])),
                        "allowed_operations": allowed_operations(
                            frame.agent, permitted
                        ),
                        "allowed_callees": permitted,
                        "role_instruction": role_instruction(frame.agent),
                        "output_format": 'JSON only; first characters must be {"op":. No prose or reasoning.',
                    },
                    ensure_ascii=False,
                ),
            }
        )
        for k in ["tools", "tool_choice", "parallel_tool_calls"]:
            request.pop(k, None)
        request.update(
            max_tokens=cfg.max_tokens,
            chat_template_kwargs={"enable_thinking": False},
            metadata={
                "prompt_version": PROMPT_VERSION,
                "agent_role": frame.agent,
                "frame_id": str(frame.id),
                "decision_id": str(self.decision_id),
            },
        )
        return request

    def _return(self, result, host=False):
        child = self.stack.pop()
        self.stack[-1].inbox.append(
            {
                "agent": child.agent,
                "frame_id": child.id,
                "result": result,
                "host_generated": host,
            }
        )
        return child

    def step(self, obs, tools):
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
