"""Opt-in research entrypoint; the default competition agent is unchanged.

Requires this repository's training runtime plus numpy/Pillow and the GGA harness.
Use a configured backend, or instantiate ToolDelegatingAgent directly with
FastGroundedPolicy to reproduce the local Qwen experiment.
"""

from training.tool_agent import ToolDelegatingAgent as Agent

__all__ = ["Agent"]
