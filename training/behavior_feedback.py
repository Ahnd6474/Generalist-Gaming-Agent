"""Public-observation-only coordinate calibration and stagnation feedback."""

from __future__ import annotations

import io
import json

from PIL import Image

from submission.delegation import DelegatingAgent


def action_signature(value):
    if "requested" in value:
        value = value["requested"]
    return json.dumps([value.get("tool"), value.get("params", {})], sort_keys=True)


def repeated_count(recent):
    if not recent:
        return 0
    last = action_signature(recent[-1])
    n = 0
    for item in reversed(recent):
        if action_signature(item) != last:
            break
        n += 1
    return n


def image_change(first, second):
    a = Image.open(io.BytesIO(first)).convert("L").resize((32, 18))
    b = Image.open(io.BytesIO(second)).convert("L").resize((32, 18))
    return sum(abs(x - y) for x, y in zip(a.tobytes(), b.tobytes())) / (32 * 18 * 255)


def feedback_text(obs, recent):
    n = repeated_count(recent)
    value = {
        "coordinate_system": "absolute pixels of the original screenshot",
        "width": obs.info["width"],
        "height": obs.info["height"],
        "consecutive_same_requests": n,
        "last_execution_ack": obs.last_action,
        "input_program_left_s": obs.program_left_s,
        "controls": obs.info["controls"],
        "instruction": "Locate the visible target before clicking; use its center in original pixels. Follow the public controls, not a remembered key from another game.",
    }
    if n >= 3:
        value["stagnation_review"] = (
            "The same action was requested at least three times. Verify its visible effect. If ineffective, call critic/perceive or choose a different effective action. Do not assume Space fires; check controls. Record a short goal/failure lesson in memory."
        )
    return value


class CorrectedDelegatingAgent(DelegatingAgent):
    def build_agent_request(self, obs, tools, frame, elapsed):
        request = super().build_agent_request(obs, tools, frame, elapsed)
        request["messages"][1]["content"].append(
            {
                "type": "text",
                "text": json.dumps(
                    {"public_action_feedback": feedback_text(obs, list(self.recent))},
                    ensure_ascii=False,
                ),
            }
        )
        return request
