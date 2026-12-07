"""Set GGA_POLICY_CHECKPOINT, then load this entry point with the GGA harness."""

from training.policy import CheckpointAgent as Agent

__all__ = ["Agent"]
