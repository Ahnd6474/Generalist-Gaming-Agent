"""Independent numerical checks of the production SFT objective."""
import copy
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'kaggle'))


class SFTLossContractTest(unittest.TestCase):
    def test_actual_hf_causal_shift_prompt_mask_eos_and_temperature(self):
        import torch
        from transformers import Qwen3Config, Qwen3ForCausalLM
        from training.joint_policy import JointQwenPolicy, Sample

        torch.manual_seed(31)
        model = Qwen3ForCausalLM(Qwen3Config(vocab_size=128, hidden_size=16,
            intermediate_size=32, num_hidden_layers=1, num_attention_heads=2,
            num_key_value_heads=1, head_dim=8, bos_token_id=1, eos_token_id=2, pad_token_id=0))
        policy = SimpleNamespace(torch=torch, model=model, temperature=.6)
        prompt = torch.tensor([[4, 5, 6, 7]])
        target = torch.tensor([8, 9, 2])
        sample = Sample(0, 258, 'main', {'input_ids':prompt.clone(), 'attention_mask':torch.ones_like(prompt)}, target, None)
        actual = JointQwenPolicy.log_distribution(policy, sample, training=True)
        # This is the exact production SFT temperature reversal, without JSON masks.
        actual = (actual * policy.temperature).log_softmax(-1)
        ce = -actual.gather(-1, target[:,None]).mean()
        all_ids = torch.cat([prompt, target[None]], -1)
        labels = torch.cat([torch.full_like(prompt, -100), target[None]], -1)
        hf = model(input_ids=all_ids, labels=labels, use_cache=False)
        torch.testing.assert_close(ce, hf.loss, atol=1e-6, rtol=1e-6)
        expected = hf.logits[0, prompt.shape[1]-1:-1].float().log_softmax(-1)
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)
        self.assertEqual(actual.shape[0], len(target))
        torch.testing.assert_close(sample.inputs['input_ids'], prompt)
        self.assertTrue(torch.isfinite(ce))
        ce.backward()
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters()))

    def test_production_sft_is_equal_row_mean_not_global_token_mean(self):
        import torch
        from pipeline_policy import stream_update
        from tests.test_game_pipeline import PipelineTest
        p, ctx, original, cfg = PipelineTest().toy()
        records = copy.deepcopy(original[:2])
        # Unequal answer lengths distinguish per-row averaging from a global token mean.
        records[1]['sample'].inputs['x'] = records[1]['sample'].inputs['x'].repeat(9,1)
        records[1]['sample'].tokens = records[1]['sample'].tokens.repeat(9)
        losses = []
        for row in records:
            s = row['sample']
            row['weight'] = 1 / s.tokens.numel()
            s.old_logps = None
            losses.append(-p.log_distribution(s).gather(-1,s.tokens[:,None]).mean().item())
        cfg.update(minibatch_calls_per_rank=2)
        report = stream_update(p, ctx, records, cfg, supervised=True)
        self.assertAlmostEqual(report['minibatches'][0]['loss'], sum(losses)/2, places=12)
        self.assertNotAlmostEqual(sum(losses)/2, (losses[0]+9*losses[1])/10, places=6)


if __name__ == '__main__':
    unittest.main()
