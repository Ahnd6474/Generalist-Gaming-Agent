"""Competition entrypoint for the dynamic call-return agent."""

if __package__:
    from .delegation import DelegatingAgent as Agent
else:
    from delegation import DelegatingAgent as Agent

__all__ = ["Agent"]
