import unittest
from unittest.mock import patch

import torch

from training.frozen_grounding_policy import FrozenGroundingPolicy
from training.grounded_policy import GroundedQwenPolicy
from training.joint_policy import JointQwenPolicy


class AdapterModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.adapters = torch.nn.ParameterDict(
            {
                "default": torch.nn.Parameter(torch.tensor([1.0])),
                "grounding827": torch.nn.Parameter(
                    torch.tensor([2.0]), requires_grad=False
                ),
            }
        )
        self.active_adapter = "default"

    def set_adapter(self, name):
        self.active_adapter = name
        for key, value in self.adapters.items():
            value.requires_grad_(key == name)


class FrozenGroundingTests(unittest.TestCase):
    def policy(self):
        p = object.__new__(FrozenGroundingPolicy)
        p.model = AdapterModel()
        p.point_enabled = True
        return p

    def test_entire_feature_adapter_is_fixed_and_default_mask_restored(self):
        p = self.policy()

        def features(self, *_):
            return self.model.adapters[self.model.active_adapter].detach().clone()

        with patch.object(GroundedQwenPolicy, "features", features):
            first = p.features({}, {}, ())
            with torch.no_grad():
                p.model.adapters["default"].add_(7)
            second = p.features({}, {}, ())
        self.assertTrue(torch.equal(first, second))
        self.assertEqual(p.model.active_adapter, "default")
        self.assertTrue(p.model.adapters["default"].requires_grad)
        self.assertFalse(p.model.adapters["grounding827"].requires_grad)

    def test_error_restores_active_adapter_and_trainable_flags(self):
        p = self.policy()
        with (
            patch.object(
                GroundedQwenPolicy, "features", side_effect=ValueError("probe")
            ),
            self.assertRaises(ValueError),
        ):
            p.features({}, {}, ())
        self.assertEqual(p.model.active_adapter, "default")
        self.assertTrue(p.model.adapters["default"].requires_grad)
        self.assertFalse(p.model.adapters["grounding827"].requires_grad)

    def test_token_scoring_bypasses_deterministic_head_guard(self):
        p = self.policy()
        with patch.object(
            JointQwenPolicy, "log_distribution", return_value="token-distribution"
        ) as score:
            self.assertEqual(
                p.log_distribution("sample", training=False), "token-distribution"
            )
            score.assert_called_once_with(p, "sample", training=False)


if __name__ == "__main__":
    unittest.main()
