"""Tiny real autograd proof of shared-role credit; no GPU/model download."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "generalist-gaming-agent")]
try:
    import torch
except ImportError:
    torch = None
from training.joint_policy import Sample, update_policy


@unittest.skipIf(torch is None, "requires prepared torch environment")
class JointGradientTests(unittest.TestCase):
    def policy(self):
        model = torch.nn.Linear(2, 3, bias=False)
        model.weight.data.copy_(torch.tensor([[0.2, 0.1], [0.1, 0.2], [0.0, 0.0]]))
        p = SimpleNamespace(torch=torch, model=model, version=0, baselines={})
        p.optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

        def score(s):
            return (
                model(s.inputs["x"])
                .log_softmax(-1)
                .gather(-1, s.tokens[:, None])
                .squeeze(-1)
            )

        p.score = score
        samples = []
        for i, role in enumerate(["main", "coach"]):
            x = torch.tensor([[1.0, float(i)]])
            tokens = torch.tensor([i])
            s = Sample(i, 0, role, {"x": x}, tokens, None)
            s.old_logps = score(s).detach().clone()
            samples.append(s)
        return p, samples

    def test_main_and_sub_outputs_update_same_parameters(self):
        p, samples = self.policy()
        result = update_policy(p, samples, [0.5, 0.2])
        self.assertTrue(result["updated"])
        self.assertTrue(result["weights_changed"])
        self.assertEqual(result["roles"], {"main": 1, "coach": 1})
        self.assertGreater(result["grad_norm"], 0)
        self.assertEqual(p.version, 1)
        self.assertEqual(result["baseline_before"], {})

    def test_stale_and_unmeasured_calls_cannot_update(self):
        p, samples = self.policy()
        self.assertFalse(update_policy(p, samples, [None, None])["updated"])
        p.version = 1
        with self.assertRaisesRegex(ValueError, "stale"):
            update_policy(p, samples, [1.0, 1.0])

    def test_distribution_mismatch_cannot_take_optimizer_step(self):
        p, samples = self.policy()
        before = p.model.weight.detach().clone()
        samples[0].old_logps -= 2
        with self.assertRaisesRegex(ValueError, "probability mismatch"):
            update_policy(p, samples, [1.0, 1.0])
        self.assertTrue(torch.equal(before, p.model.weight))

    def test_response_mask_matches_full_causal_forward_and_checkpoint_roundtrip(self):
        import tempfile
        from unittest.mock import patch

        from peft import LoraConfig, get_peft_model
        from transformers import LlamaConfig, LlamaForCausalLM

        from training.joint_policy import JointQwenPolicy, parameter_digest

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
        p.torch, p.model, p.version, p.baselines = torch, model, 3, {"main": 0.2}
        p.temperature = 0.8
        p.stats = {"rank": 2, "temperature": 0.8, "max_pixels": 65536}
        p.optimizer = torch.optim.AdamW(
            [v for v in model.parameters() if v.requires_grad], lr=1e-6
        )

        class Processor:
            def save_pretrained(self, path):
                Path(path).mkdir()

        p.processor = Processor()
        sample = Sample(
            1,
            3,
            "main",
            {
                "input_ids": torch.tensor([[1, 2, 3]]),
                "attention_mask": torch.ones(1, 3, dtype=torch.long),
            },
            torch.tensor([4, 5]),
            None,
        )
        logps = p.score(sample)
        full = (
            model(input_ids=torch.tensor([[1, 2, 3, 4, 5]]), use_cache=False)
            .logits[0, 2:4]
            .float()
            / 0.8
        )
        expected = full.log_softmax(-1).gather(-1, torch.tensor([[4], [5]])).squeeze(-1)
        self.assertEqual(logps.numel(), 2)
        self.assertTrue(torch.allclose(logps, expected, atol=1e-6))
        (-logps.sum()).backward()
        p.optimizer.step()
        p.optimizer.zero_grad(set_to_none=True)
        before = parameter_digest(model)
        # The checkpoint contract test is CPU-only; do not initialize a GPU that
        # may be running the user's separate main training.
        with (
            tempfile.TemporaryDirectory() as td,
            patch.object(torch.cuda, "get_rng_state_all", return_value=[]),
            patch.object(torch.cuda, "set_rng_state_all"),
        ):
            path = Path(td) / "saved"
            original_rng = torch.get_rng_state().clone()
            p.distributed_rng_states = {
                "0": {"torch_rng": original_rng, "cuda_rng": []},
                "1": {"torch_rng": original_rng.flip(0), "cuda_rng": []},
            }
            p.save(path)
            for v in model.parameters():
                if v.requires_grad:
                    v.data.zero_()
            p.version = 0
            p.baselines = {}
            p.restore(path)
            old_pixels = p.stats["max_pixels"]
            p.stats["max_pixels"] = old_pixels * 4
            with self.assertRaisesRegex(ValueError, "max_pixels"):
                p.restore(path)
            p.restore(path, allow_resolution_change=True)
            old_temp = p.stats["temperature"]
            p.stats["temperature"] = old_temp + 0.1
            with self.assertRaisesRegex(ValueError, "temperature"):
                p.restore(path, allow_resolution_change=True)
            p.stats["temperature"] = old_temp
            p.stats["max_pixels"] = old_pixels
        self.assertEqual(parameter_digest(model), before)
        self.assertEqual(p.version, 3)
        self.assertEqual(p.baselines, {"main": 0.2})
        self.assertEqual(set(p.restored_distributed_rng), {"0", "1"})
        self.assertTrue(
            torch.equal(p.restored_distributed_rng["0"]["torch_rng"], original_rng)
        )
        self.assertTrue(
            torch.equal(
                p.restored_distributed_rng["1"]["torch_rng"], original_rng.flip(0)
            )
        )


if __name__ == "__main__":
    unittest.main()
