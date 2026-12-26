"""Dynamic main/sub-agent execution with a bounded public-pixel skill lease."""

from __future__ import annotations

import json
import time

from submission.visual_motor import VisualMotor

from .behavior_feedback import CorrectedDelegatingAgent
from .point_head import pointer_slots


class MotorDelegatingAgent(CorrectedDelegatingAgent):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.motor = VisualMotor(lease_steps=12)
        self.finalization_observation = None
        self.pending_pointer = None

    def build_agent_request(self, obs, tools, frame, elapsed):
        value = super().build_agent_request(obs, tools, frame, elapsed)
        if self.motor.kind:
            value["messages"][1]["content"].append(
                {
                    "type": "text",
                    "text": json.dumps(
                        {
                            "public_skill_memory": {
                                "kind": self.motor.kind,
                                "matched_visual_objects": sorted(
                                    self.motor.pairs.matched
                                ),
                                "previously_revealed_objects": sorted(
                                    self.motor.pairs.seen
                                ),
                                "observed_mismatch_pairs": [
                                    sorted(x) for x in self.motor.pairs.failed_pairs
                                ],
                                "instruction": (
                                    "Do not click an already revealed card again. Choose another legal object or let the public-pixel skill complete the short action lease."
                                    if self.motor.kind == "pairs"
                                    else "Continue the current pointer-control objective, or change the goal explicitly; the public-pixel skill only executes a short lease."
                                ),
                            }
                        }
                    ),
                }
            )
        return value

    def step(self, obs, tools):
        from gga.protocol import Action

        started = time.monotonic()
        self.finalization_observation = None
        if obs.elapsed_s < self.last_elapsed:
            self.motor = VisualMotor(lease_steps=12)
            self.pending_pointer = None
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
                action = super().step(obs, tools)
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
                    result=self.finalize(action,obs)
                    result.meta['pointer_timing']={'mode':'immediate_current_observation','frame':obs.frame}
                    return result
                return self.motor.prepare(action, obs, from_main=len(self.stack) == 1)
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
        return cached

    def needs_finalize(self, action):
        # Refresh uses skip -> NEXT normal agent.step, never a hidden mid-inference peek.
        return False

    def pointer_requires_refresh(self, action, obs):
        """Refresh detected moving targets, not static UI/cards/map clicks.

        Uses only advertised controls and current public pixels. In particular,
        a menu click never needs a blind extra observation solely for its xy.
        """
        if not pointer_slots({'op':'act','tool':action.tool,'params':action.params}):return False
        if action.tool == 'click':
            return self.motor.modes(obs)[1] and bool(self.motor.target_motion.boxes)
        text=(obs.info.get('description','')+' '+obs.info.get('controls','')).lower()
        return action.tool=='move' and 'paddle' in text and ('mouse' in text or 'pointer' in text)

    def finalize(self, action, fresh_obs):
        self.finalization_observation = fresh_obs
        before = {"tool": action.tool, "params": dict(action.params)}
        action = self.motor.prepare(action, fresh_obs, from_main=len(self.stack) == 1)
        if not action.meta.get("visual_skill") and hasattr(self.backend, "refine"):
            action = self.backend.refine(action, fresh_obs)
        action.meta["late_grounding"] = {
            "public_frame": fresh_obs.frame,
            "elapsed_s": fresh_obs.elapsed_s,
            "before": before,
        }
        if self.recent:
            self.recent[-1]["requested"] = {
                "tool": action.tool,
                "params": action.params,
            }
        return action
