"""Exact KL, frozen-reference and optimizer-rollback tests with tiny CPU policies."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from training import ROOT
from training.joint_kl import (
    FrozenReference,
    KLStats,
    ReferenceCache,
    categorical_kl,
    cpu_copy,
    update_policy_kl,
    validate_kl,
    within_target,
)
from training.joint_policy import JointQwenPolicy, Sample, parameter_digest


class TinyReference:
    def __init__(self, policy):
        self.policy = policy
        self.weights = policy.model.weight.detach().clone()

    def distribution(self, sample):
        return torch.nn.functional.linear(sample.inputs["x"], self.weights).log_softmax(
            -1
        )

    def verify(self):
        assert not self.weights.requires_grad
        return {"frozen": True}

    def activate_default(self):
        self.policy.model.eval()


class KLTests(unittest.TestCase):
    def policy(self):
        model = torch.nn.Linear(2, 3, bias=False, dtype=torch.float64)
        model.weight.data.copy_(
            torch.tensor([[0.2, 0.1], [0.1, 0.2], [0, 0]], dtype=torch.float64)
        )
        p = SimpleNamespace(
            torch=torch,
            model=model,
            version=74,
            baselines={},
            stats={"kl_reference": {"policy_version": 71}},
        )
        p.optimizer = torch.optim.AdamW(model.parameters(), lr=0.000321, weight_decay=0)
        p.reference = TinyReference(p)
        p.log_distribution = lambda s, training=True: model(s.inputs["x"]).log_softmax(
            -1
        )
        return p

    def samples(self, p):
        samples = []
        for i, role in enumerate(["main", "coach"]):
            s = Sample(
                i,
                p.version,
                role,
                {"x": torch.tensor([[1.0, float(i)]], dtype=torch.float64)},
                torch.tensor([i]),
                None,
            )
            s.old_logps = (
                p.log_distribution(s).gather(-1, s.tokens[:, None]).squeeze(-1).detach()
            )
            samples.append(s)
        return samples

    def cfg(self, **extra):
        return {
            "beta": 0.02,
            "target_kl": 0.02,
            "max_backtracks": 3,
            "backoff": 0.5,
            **extra,
        }

    def assert_state_equal(self, a, b):
        if isinstance(a, torch.Tensor):
            self.assertTrue(torch.equal(a, b))
        elif isinstance(a, dict):
            self.assertEqual(a.keys(), b.keys())
            for k in a:
                self.assert_state_equal(a[k], b[k])
        elif isinstance(a, (list, tuple)):
            self.assertEqual(len(a), len(b))
            for x, y in zip(a, b):
                self.assert_state_equal(x, y)
        else:
            self.assertEqual(a, b)

    def test_exact_forward_kl_matches_torch_distribution_and_gradient(self):
        x = torch.tensor([[0.5, -0.2, 0.8]], dtype=torch.float64, requires_grad=True)
        q = torch.tensor([[0.1, 0.4, -0.6]], dtype=torch.float64)
        value = categorical_kl(x.log_softmax(-1), q.log_softmax(-1))
        expected = torch.distributions.kl_divergence(
            torch.distributions.Categorical(logits=x),
            torch.distributions.Categorical(logits=q),
        )
        self.assertTrue(torch.allclose(value, expected, atol=1e-12))
        grad = torch.autograd.grad(value.sum(), x, retain_graph=True)[0]
        expected_grad = torch.autograd.grad(expected.sum(), x)[0]
        self.assertTrue(torch.allclose(grad, expected_grad, atol=1e-12))
        self.assertTrue(
            torch.autograd.gradcheck(
                lambda z: categorical_kl(z.log_softmax(-1), q.log_softmax(-1)), (x,)
            )
        )

    def test_kl_detects_drift_in_unsampled_actions(self):
        a, b = torch.tensor([[0.5, 0.4, 0.1]]), torch.tensor([[0.5, 0.1, 0.4]])
        self.assertEqual(a[0, 0], b[0, 0])
        self.assertGreater(float(categorical_kl(a.log(), b.log())), 0.4)

    def test_penalty_reduces_reference_drift_without_reward_gradient(self):
        p = self.policy()
        p.model.weight.data[0, 0] += 0.2
        s = self.samples(p)
        u = update_policy_kl(p, s, [0.0, 0.0], lr=0.001, cfg=self.cfg())
        self.assertTrue(u["updated"])
        self.assertLess(u["kl_after"]["mean"], u["kl_before"]["mean"])
        self.assertEqual(u["policy_loss"], 0)
        self.assertGreater(u["kl_penalty_loss"], 0)
        self.assertEqual(p.version, 75)
        self.assertGreater(u["per_call_gradient_norms"]["main"][0], 0)
        self.assertGreater(u["per_call_gradient_norms"]["coach"][0], 0)

    def test_target_rejection_restores_weights_moments_step_baselines_and_rng(self):
        p = self.policy()
        # Nonempty optimizer state is important: rollback must undo Adam moments/step.
        for v in p.model.parameters():
            v.grad = torch.zeros_like(v)
        p.optimizer.step()
        p.optimizer.zero_grad(set_to_none=True)
        p.baselines = {"main": 0.01}
        before, optimizer = (
            parameter_digest(p.model),
            cpu_copy(p.optimizer.state_dict()),
        )
        rng = torch.get_rng_state().clone()
        u = update_policy_kl(
            p, self.samples(p), [1.0, 0.8], lr=0.001, cfg=self.cfg(target_kl=1e-18)
        )
        self.assertFalse(u["updated"])
        self.assertTrue(u["rollback_verified"])
        self.assertEqual(parameter_digest(p.model), before)
        self.assertEqual(p.version, 74)
        self.assertEqual(p.baselines, {"main": 0.01})
        self.assert_state_equal(optimizer, p.optimizer.state_dict())
        self.assertTrue(torch.equal(torch.get_rng_state(), rng))
        self.assertEqual(len(u["kl_attempts"]), 4)

    def test_backtracking_accepts_smaller_step_and_counts_one_optimizer_update(self):
        probe = self.policy()
        u = update_policy_kl(
            probe,
            self.samples(probe),
            [1.0, 0.8],
            lr=0.001,
            cfg=self.cfg(target_kl=1.0),
        )
        target = u["kl_after"]["max_role_mean"] * 0.75
        p = self.policy()
        result = update_policy_kl(
            p, self.samples(p), [1.0, 0.8], lr=0.001, cfg=self.cfg(target_kl=target)
        )
        self.assertTrue(result["updated"])
        self.assertGreater(result["backtracks"], 0)
        self.assertTrue(within_target(result["kl_after"], target))
        self.assertEqual(p.version, 75)
        self.assertEqual(float(next(iter(p.optimizer.state.values()))["step"]), 1)

    def test_exception_after_optimizer_step_rolls_back(self):
        p = self.policy()
        samples = self.samples(p)
        before, optimizer = (
            parameter_digest(p.model),
            cpu_copy(p.optimizer.state_dict()),
        )
        original = p.log_distribution

        def fail(sample, training=True):
            if not training:
                raise RuntimeError("post-step failure")
            return original(sample, training=training)

        p.log_distribution = fail
        with self.assertRaisesRegex(RuntimeError, "post-step"):
            update_policy_kl(p, samples, [1.0, 0.8], lr=0.001, cfg=self.cfg())
        self.assertEqual(parameter_digest(p.model), before)
        self.assert_state_equal(optimizer, p.optimizer.state_dict())
        self.assertEqual(p.version, 74)
        self.assertEqual(p.baselines, {})

    def test_unmeasured_calls_get_kl_but_not_fabricated_reward(self):
        p = self.policy()
        u = update_policy_kl(p, self.samples(p), [1.0, None], lr=0.001, cfg=self.cfg())
        self.assertEqual(u["reward_samples"], 1)
        self.assertEqual(u["samples"], 2)
        self.assertEqual(u["kl_after"]["tokens"], 2)
        self.assertNotIn("coach", p.baselines)
        p = self.policy()
        self.assertFalse(
            update_policy_kl(
                p, self.samples(p), [None, None], lr=0.001, cfg=self.cfg()
            )["updated"]
        )

    def test_stale_rollout_and_distribution_mismatch_cannot_update(self):
        p = self.policy()
        samples = self.samples(p)
        samples[0].version -= 1
        with self.assertRaisesRegex(ValueError, "stale"):
            update_policy_kl(p, samples, [1.0, 1.0], lr=0.001, cfg=self.cfg())
        samples = self.samples(p)
        samples[0].old_logps -= 2
        before = parameter_digest(p.model)
        with self.assertRaisesRegex(ValueError, "probability mismatch"):
            update_policy_kl(p, samples, [1.0, 1.0], lr=0.001, cfg=self.cfg())
        self.assertEqual(parameter_digest(p.model), before)

    def test_supervised_targets_get_cross_entropy_without_changing_role_baselines(self):
        p = self.policy()
        p.baselines = {"main": 0.25, "coach": 0.5}
        samples = self.samples(p)
        for sample in samples:
            sample.old_logps = None
        before = dict(p.baselines)
        result = update_policy_kl(
            p,
            samples,
            [None, None],
            lr=0.001,
            cfg=self.cfg(),
            objective="supervised",
            teacher_mask=[True, False],
        )
        self.assertTrue(result["updated"])
        self.assertEqual(result["supervised_samples"], 1)
        self.assertEqual(result["reward_samples"], 0)
        self.assertEqual(p.baselines, before)
        self.assertEqual(result["kl_after"]["tokens"], 2)
        self.assertGreater(result["policy_loss"], 0)

    def test_supervised_objective_cannot_smuggle_game_rewards(self):
        p = self.policy()
        with self.assertRaisesRegex(ValueError, "not be represented"):
            update_policy_kl(
                p,
                self.samples(p),
                [1.0, None],
                lr=0.001,
                cfg=self.cfg(),
                objective="supervised",
            )

    def test_parity_failure_quarantines_whole_rollout_without_optimizer_change(self):
        from training.joint_kl import guarded_policy_update

        p = self.policy()
        samples = self.samples(p)
        samples[1].old_logps -= 2
        before = parameter_digest(p.model)
        optimizer = cpu_copy(p.optimizer.state_dict())
        result = guarded_policy_update(p, samples, [1.0, 1.0], lr=0.001, cfg=self.cfg())
        self.assertFalse(result["updated"])
        self.assertIn("quarantined", result["reason"])
        self.assertEqual(parameter_digest(p.model), before)
        self.assertEqual(p.version, 74)
        self.assert_state_equal(optimizer, p.optimizer.state_dict())
        self.assertTrue(all(x.grad is None for x in p.model.parameters()))

    def test_role_cap_cannot_be_hidden_by_overall_mean(self):
        self.assertFalse(within_target({"mean": 0.001, "max_role_mean": 0.03}, 0.02))
        stats = KLStats()
        stats.add("main", torch.tensor([0.01, 0.02]))
        stats.add("coach", torch.tensor([0.03]))
        self.assertAlmostEqual(stats.result()["mean"], 0.02, places=6)

    def test_reference_cache_spills_without_losing_precision_and_cleans_up(self):
        cache = ReferenceCache(memory_mib=0)
        value = torch.randn(3, 8)
        try:
            cache.append(value)
            path = Path(cache.temp.name)
            self.assertTrue(path.is_relative_to(ROOT / ".tools"))
            self.assertTrue(torch.equal(next(iter(cache)), value))
        finally:
            cache.close()
        self.assertFalse(path.exists())

    def test_rejects_invalid_kl_configuration(self):
        for extra in [
            {"beta": 0},
            {"target_kl": float("nan")},
            {"max_backtracks": -1},
            {"backoff": 1},
        ]:
            with self.assertRaises(ValueError):
                validate_kl(self.cfg(**extra))


class ReferenceIntegrationTests(unittest.TestCase):
    def test_loaded_reference_stays_frozen_and_saves_only_learning_adapter(self):
        from unittest.mock import patch

        from peft import LoraConfig, get_peft_model
        from transformers import LlamaConfig, LlamaForCausalLM

        torch.manual_seed(12)
        base = LlamaForCausalLM(
            LlamaConfig(
                vocab_size=32,
                hidden_size=16,
                intermediate_size=32,
                num_hidden_layers=1,
                num_attention_heads=2,
                num_key_value_heads=2,
                max_position_embeddings=64,
            )
        )
        model = get_peft_model(
            base,
            LoraConfig(
                r=2,
                lora_alpha=4,
                lora_dropout=0,
                target_modules=["q_proj", "v_proj"],
                task_type="CAUSAL_LM",
            ),
        )
        p = JointQwenPolicy.__new__(JointQwenPolicy)
        p.torch, p.model, p.version, p.baselines = torch, model, 71, {}
        p.temperature = 0.6
        p.stats = {"rank": 2, "temperature": 0.6, "max_pixels": 65536}
        p.optimizer = torch.optim.AdamW(
            [v for v in model.parameters() if v.requires_grad], lr=1e-6
        )

        class Processor:
            def save_pretrained(self, path):
                Path(path).mkdir(exist_ok=True)

        p.processor = Processor()
        s = Sample(
            0,
            74,
            "main",
            {
                "input_ids": torch.tensor([[1, 2, 3]]),
                "attention_mask": torch.ones(1, 3, dtype=torch.long),
            },
            torch.tensor([4, 5]),
            None,
        )
        with (
            tempfile.TemporaryDirectory(dir=ROOT / ".tools") as td,
            patch.object(torch.cuda, "get_rng_state_all", return_value=[]),
            patch.object(torch.cuda, "set_rng_state_all"),
        ):
            root = Path(td)
            expected_distribution = (
                p.log_distribution(s, training=False).detach().clone()
            )
            p.save(root / "reference")
            metadata = json.loads((root / "reference/policy.json").read_text())
            with (root / "reference/adapter/adapter_model.safetensors").open("rb") as f:
                file_sha = hashlib.file_digest(f, "sha256").hexdigest()
            p.version = 74
            with torch.no_grad():
                for v in model.parameters():
                    if v.requires_grad:
                        v.add_(0.002)
            before = parameter_digest(model)
            rng = torch.get_rng_state().clone()
            p.stats["max_pixels"] *= 4
            expected_ref = {
                "trainable_sha256": metadata["trainable_sha256"],
                "adapter_file_sha256": file_sha,
            }
            with self.assertRaisesRegex(ValueError, "max_pixels"):
                FrozenReference(p, root / "reference", expected_ref)
            p.reference = FrozenReference(
                p, root / "reference", expected_ref, allow_resolution_change=True
            )
            self.assertTrue(torch.equal(torch.get_rng_state(), rng))
            self.assertEqual(parameter_digest(model), before)
            actual = p.reference.distribution(s)
            self.assertTrue(torch.allclose(expected_distribution, actual, atol=1e-6))
            p.score(s).sum().backward()
            self.assertTrue(
                any(v.grad is not None for v in model.parameters() if v.requires_grad)
            )
            p.reference.verify()
            p.optimizer.zero_grad(set_to_none=True)
            p.save(root / "saved")
            self.assertFalse((root / "saved/adapter/reference71").exists())
            with torch.no_grad():
                for v in model.parameters():
                    if v.requires_grad:
                        v.zero_()
            p.restore(root / "saved")
            self.assertEqual(parameter_digest(model), before)
            p.reference.verify()


if __name__ == "__main__":
    unittest.main()
