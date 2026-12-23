"""Explicit timed pointer/button programs from public documented controls."""

import math


def supported(obs):
    text = obs.info.get("controls", "").lower()
    return "hold" in text and "left" in text and ("mouse" in text or "button" in text)


def release(obs):
    from gga.protocol import Action, validate

    params = validate(
        "sequence",
        {"steps": [{"keys": [], "buttons": [], "duration_ms": 0}]},
        obs.info["width"],
        obs.info["height"],
    )
    return Action(
        "sequence",
        params,
        {"source": "host_tool_release_inputs", "bounded_host_input": True},
    )


def hold(obs, args):
    from gga.protocol import Action, validate

    from .public_tools import documented_key

    if set(args) - {"x", "y", "button", "keys", "duration_ms"}:
        raise ValueError("hold_pointer accepts x/y/button/keys/duration_ms only")
    if not supported(obs):
        raise ValueError("continuous left-button hold absent from public controls")
    duration = args.get("duration_ms", 2000)
    keys = args.get("keys", [])
    if type(duration) is not int or not 100 <= duration <= 5000:
        raise ValueError("pointer hold duration must be100..5000ms")
    if args.get("button", "left") != "left":
        raise ValueError("only documented left button is supported")
    if (
        not isinstance(keys, list)
        or len(keys) > 4
        or not all(documented_key(k, obs.info["controls"]) for k in keys)
    ):
        raise ValueError("hold requires at most4 documented movement keys")
    for axis in ["x", "y"]:
        value = args.get(axis)
        if type(value) not in {int, float} or not math.isfinite(value):
            raise ValueError("finite x/y coordinates required")
    params = validate(
        "sequence",
        {
            "steps": [
                {
                    "x": args["x"],
                    "y": args["y"],
                    "keys": keys,
                    "buttons": ["left"],
                    "duration_ms": duration,
                },
                {"keys": [], "buttons": [], "duration_ms": 0},
            ]
        },
        obs.info["width"],
        obs.info["height"],
    )
    return Action(
        "sequence",
        params,
        {
            "source": "host_tool_pointer_hold",
            "bounded_host_input": True,
            "duration_ms": duration,
            "explicit_auto_release": True,
        },
    )
