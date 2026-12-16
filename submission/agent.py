"""Default GGA entry point: shared-model main/sub-agent call-return runtime."""

if __package__:
    from .delegation import DelegatingAgent as Agent
else:
    from delegation import DelegatingAgent as Agent

__all__ = ["Agent"]
