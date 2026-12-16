"""Explicit flat-actor baseline entry point."""

if __package__:
    from .llm_interface import LLMAgent as Agent
else:
    from llm_interface import LLMAgent as Agent

__all__ = ["Agent"]
