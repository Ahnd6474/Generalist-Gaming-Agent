"""Preserve coordinate mapping1080 while learning tool use in the language policy."""

from .fast_grounded_policy import FastGroundedPolicy
from .frozen_grounding_policy import FrozenGroundingPolicy


class ToolFrozenGroundingPolicy(FrozenGroundingPolicy):
    grounding_name = "grounding1080"


class FastFrozenToolPolicy(FastGroundedPolicy, ToolFrozenGroundingPolicy):
    """Inference-only fast decoder + guarded refinement through frozen1080."""
