"""GGA entry point; ship llm_interface.py alongside this file."""

if __package__:
    from .llm_interface import LLMAgent as Agent
else:
    from llm_interface import LLMAgent as Agent
