"""An explicit prompt-only candidate; no changes to sampling or game actions."""

from __future__ import annotations

import copy
import json

VARIANTS = ("baseline", "action_first_v1")


def apply_variant(request, variant):
    if variant not in VARIANTS:
        raise ValueError("unknown prompt variant: " + variant)
    value = copy.deepcopy(request)
    if variant == "baseline":
        return value
    role = value.get("metadata", {}).get("agent_role", "main")
    if role == "main":
        instruction = (
            "You are MAIN. Output one executable decision now. If the screenshot shows a start/menu/serve screen, "
            "choose the documented start/serve input or the center of the visible relevant button. "
            "After advice or a host-tool result, use that result to choose the next physical action. "
            "Call a sub-agent only for a concrete unresolved question. MAIN never returns. "
            "Do not use skip merely because the game has not started. "
        )
    elif role == "skill":
        instruction = (
            "You are SKILL. Execute the bounded subtask using advertised inputs/tools, or return its observed result. "
            "Return to the caller when done. "
        )
    elif role in {"coach", "critic", "perceive"}:
        instruction = (
            "You are an advisory child. Return a short result to the caller. "
            "If the public scene supports an action, include that concrete recommendation in result. "
            "Do not execute physical inputs or host tools. "
        )
    else:
        raise ValueError("unknown graph role: " + role)
    instruction += (
        "Use only the supplied screenshots, public controls, memory and returned results. "
        "Coordinates use the original screenshot size. Select objects by visible identity/geometry, never list position. "
        "Repeated unchanged inspection is not progress. Skip is valid when waiting has a visible purpose or an input program is active. "
        'Emit exactly one JSON object beginning with {"op":. Use act/tool/call/return only as allowed for this role. '
        "Copy parameter names and types from the advertised schemas. No prose, Markdown, or thinking block. "
        "Keep the response short enough to close its JSON object within the token budget."
    )
    system = next((m for m in value["messages"] if m["role"] == "system"), None)
    if system is None or not isinstance(system["content"], str):
        raise ValueError("text system prompt required")
    system["content"] += "\nACTION-FIRST CONTRACT:\n" + instruction
    user = next(m for m in reversed(value["messages"]) if m["role"] == "user")
    reminder = (
        "Current role: " + role + ". Produce the single permitted JSON decision now."
    )
    if isinstance(user["content"], list):
        user["content"].append({"type": "text", "text": reminder})
    else:
        user["content"] += "\n" + reminder
    value.setdefault("metadata", {})["harness_prompt_variant"] = variant
    return value


def parse_diagnostic(response):
    """Use the actual runtime parser. Never repair or execute malformed output."""
    from submission.graph_interface import structured_response

    choices = response.get("choices", [])
    choice = choices[0] if len(choices) == 1 and isinstance(choices[0], dict) else {}
    content = choice.get("message", {}).get("content", "")
    result = {
        "finish_reason": choice.get("finish_reason"),
        "response_chars": len(content) if isinstance(content, str) else None,
        "has_thinking_prefix": isinstance(content, str)
        and content.lstrip().startswith("<think>"),
        "json_valid": False,
    }
    try:
        parsed = structured_response(response)
        result.update(json_valid=True, parsed=parsed)
    except (ValueError, TypeError, KeyError) as exc:
        result["parse_error"] = str(exc)
    # This describes parser acceptance, not role/schema acceptance or native success.
    json.dumps(result, allow_nan=False)
    return result
