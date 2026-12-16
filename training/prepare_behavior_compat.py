"""Minimal public observation factory used by synthetic action demonstrations."""

from types import SimpleNamespace


def observation(image, info):
    return SimpleNamespace(
        image=image,
        info=info,
        elapsed_s=0.2,
        frame=4,
        held={"keys": [], "buttons": [], "pointer": None},
        program=[],
        program_left_s=0,
        last_action={},
        history=[],
        frames=[],
    )
