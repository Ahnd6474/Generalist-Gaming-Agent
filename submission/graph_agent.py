"""Official graph-agent entry point; ship the three sibling implementation files too."""

if __package__:
    from .graph_interface import GraphAgent as Agent
else:
    from graph_interface import GraphAgent as Agent

__all__ = ["Agent"]
