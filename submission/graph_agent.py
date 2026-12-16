"""Dynamic main/sub-agent official entry point. Legacy: graph_interface.GraphAgent."""

if __package__:
    from .delegation import DelegatingAgent as Agent
else:
    from delegation import DelegatingAgent as Agent

__all__ = ["Agent"]
