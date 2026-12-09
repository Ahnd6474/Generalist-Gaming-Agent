"""Lossless, domain-qualified actions for external environments.

These commands execute through the native environment API, not the GGA browser
protocol. In particular Atari minimal-action IDs are never treated as ALE's
global 18-action enumeration or fabricated keyboard presses.
"""

from __future__ import annotations

PROCGEN_COMBOS = [
    ["LEFT", "DOWN"],
    ["LEFT"],
    ["LEFT", "UP"],
    ["DOWN"],
    [],
    ["UP"],
    ["RIGHT", "DOWN"],
    ["RIGHT"],
    ["RIGHT", "UP"],
    ["D"],
    ["A"],
    ["W"],
    ["S"],
    ["Q"],
    ["E"],
]
BABYAI_ACTIONS = ["left", "right", "forward", "pickup", "drop", "toggle", "done"]


def action_count(domain):
    if domain.startswith("atari/") and domain[6:]:
        return 18  # Upper bound only; minimal-action mapping is game dependent.
    if domain.startswith("procgen/") and domain[8:]:
        return 15
    if domain == "coinrun/procgen":
        return 15
    if domain.startswith("babyai/") and domain[7:]:
        return 7
    if domain == "smallworlds/v2":
        return 6
    raise ValueError("unsupported native action domain: " + str(domain))


def encode(domain, action):
    if type(action) is not int or not 0 <= action < action_count(domain):
        raise ValueError("native action out of range")
    return {"tool": "native_step", "params": {"domain": domain, "action": action}}


def decode(command, expected_domain, *, environment_actions=None):
    if not isinstance(command, dict) or set(command) != {"tool", "params"}:
        raise ValueError("invalid native command")
    params = command["params"]
    if command["tool"] != "native_step" or not isinstance(params, dict):
        raise ValueError("expected native_step")
    if set(params) != {"domain", "action"} or params["domain"] != expected_domain:
        raise ValueError("native action domain mismatch")
    action = params["action"]
    encode(expected_domain, action)
    if environment_actions is not None and not 0 <= action < environment_actions:
        raise ValueError("action unavailable in this environment")
    return action


def step(env, command, expected_domain):
    """Gym/Gymnasium scalar-discrete adapter; Gym3 batching belongs to its caller."""
    count = getattr(env.action_space, "n", None)
    if count is None:
        raise ValueError("expected a scalar Discrete action space")
    return env.step(decode(command, expected_domain, environment_actions=count))


def description(domain):
    count = action_count(domain)
    result = {
        "domain": domain,
        "action_ids": list(range(count)),
        "api": "env.step(action)",
    }
    if domain.startswith("procgen/") or domain == "coinrun/procgen":
        result["procgen_combos"] = PROCGEN_COMBOS
    elif domain.startswith("babyai/"):
        result["action_names"] = BABYAI_ACTIONS
    elif domain.startswith("atari/"):
        result["note"] = (
            "Original JAT game-specific IDs; 18 is an upper bound, not ALE global meanings."
        )
    else:
        result["note"] = (
            "Original action_space_version=2 IDs; continuous vectors remain provenance."
        )
    return result
