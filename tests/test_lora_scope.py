"""Real PEFT/Qwen CPU integration; no weights, Hub downloads, or GPU required."""

import copy
import importlib.util
import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "kaggle"))
from pipeline_policy import (
    LoRAScopeError,
    audit_language_lora,
    exact_lora_targets,
    language_lora_targets,
)

HAS_ML = bool(
    importlib.util.find_spec("peft") and importlib.util.find_spec("transformers")
)


@unittest.skipUnless(
    HAS_ML, "install PEFT/Transformers in the isolated compatibility environment"
)
class RealLoRAScopeTest(unittest.TestCase):
    def base(self, hybrid=False):
        os.environ.update(
            USE_TF="0", USE_FLAX="0", USE_HUB_KERNELS="0", HF_HUB_OFFLINE="1"
        )
        import torch
        from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration

        torch.manual_seed(7)
        config = Qwen3_5Config(
            text_config={
                "vocab_size": 128,
                "hidden_size": 64,
                "intermediate_size": 128,
                "num_hidden_layers": 4,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 16,
                "layer_types": (
                    ["linear_attention"] * 3 + ["full_attention"]
                    if hybrid
                    else ["full_attention"] * 4
                ),
                "linear_key_head_dim": 8,
                "linear_value_head_dim": 8,
                "linear_num_key_heads": 2,
                "linear_num_value_heads": 4,
                "rope_parameters": {
                    "rope_type": "default",
                    "rope_theta": 10000.0,
                    "mrope_section": [2, 3, 3],
                    "partial_rotary_factor": 1.0,
                },
            },
            vision_config={
                "depth": 1,
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_heads": 4,
                "out_hidden_size": 64,
                "patch_size": 2,
                "temporal_patch_size": 1,
                "spatial_merge_size": 1,
                "num_position_embeddings": 16,
            },
            image_token_id=3,
            video_token_id=4,
            vision_start_token_id=5,
            vision_end_token_id=6,
        )
        model = Qwen3_5ForConditionalGeneration(config)
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        return model, language_lora_targets(model, (torch.nn.Linear,))

    def wrap(self, base, targets, rank=8):
        from peft import LoraConfig, get_peft_model

        return get_peft_model(
            base,
            LoraConfig(
                r=rank,
                lora_alpha=16,
                lora_dropout=0,
                target_modules=targets,
                task_type="CAUSAL_LM",
                bias="none",
            ),
        )

    def test_real_peft_compaction_reproduces_old_guard_and_passes_actual_scope_audit(
        self,
    ):
        base, registered = self.base()
        model = self.wrap(base, registered)
        configured = model.peft_config["default"].target_modules
        self.assertTrue(
            any("language_model.layers." not in name for name in configured)
        )
        self.assertLess(len(configured), len(registered))
        actual, report = audit_language_lora(model, registered)
        self.assertEqual(set(actual), set(registered))
        self.assertEqual(report["adapted_modules"], 28)
        self.assertEqual(report["trainable_tensors"], 56)

    def test_vision_adapter_is_rejected_even_when_all_base_weights_are_frozen(self):
        import torch

        base, registered = self.base()
        vision = next(
            n
            for n, m in base.named_modules()
            if n.startswith("model.visual.") and isinstance(m, torch.nn.Linear)
        )
        model = self.wrap(base, [*registered, vision])
        with self.assertRaises(LoRAScopeError) as error:
            audit_language_lora(model, registered)
        self.assertIn(vision, error.exception.detail["unexpected_modules"])

    def test_unfrozen_original_weight_is_rejected(self):
        base, registered = self.base()
        model = self.wrap(base, registered)
        layer = model.get_base_model().get_submodule(registered[0])
        layer.base_layer.weight.requires_grad_(True)
        with self.assertRaisesRegex(LoRAScopeError, "A/B tensors"):
            audit_language_lora(model, registered)

    def test_wrong_rank_is_rejected_with_structured_details(self):
        base, registered = self.base()
        model = self.wrap(base, registered, rank=16)
        with self.assertRaises(LoRAScopeError) as error:
            audit_language_lora(model, registered)
        self.assertEqual(error.exception.detail["rank"], 16)

    def test_checkpoint_with_subset_of_valid_language_targets_remains_supported(self):
        base, registered = self.base()
        selected = [name for name in registered if name.endswith(("q_proj", "v_proj"))]
        model = self.wrap(base, selected)
        actual, _ = audit_language_lora(model, registered, require_all=False)
        self.assertEqual(set(actual), set(selected))
        with self.assertRaises(LoRAScopeError):
            audit_language_lora(model, registered, require_all=True)

    def test_save_reload_exact_anchor_and_real_optimizer_keep_vision_and_reference_frozen(
        self,
    ):
        import torch
        from peft import PeftModel, get_peft_model_state_dict, set_peft_model_state_dict
        from peft.tuners.lora import LoraLayer

        base, registered = self.base()
        model = self.wrap(base, registered)
        with tempfile.TemporaryDirectory(dir=ROOT / ".tools") as tmp:
            model.save_pretrained(tmp, save_embedding_layers=False)
            base, registered = self.base()
            model = PeftModel.from_pretrained(
                base, tmp, is_trainable=True, local_files_only=True
            )
        actual, _ = audit_language_lora(model, registered)
        anchor_config = copy.deepcopy(model.peft_config["default"])
        anchor_config.target_modules = exact_lora_targets(actual)
        model.add_adapter("cycle_old", anchor_config)
        state = get_peft_model_state_dict(model, adapter_name="default")
        set_peft_model_state_dict(model, state, adapter_name="cycle_old")
        model.set_adapter("default")
        anchor_placements = {
            n
            for n, m in model.get_base_model().named_modules()
            if isinstance(m, LoraLayer) and "cycle_old" in m.lora_A
        }
        self.assertEqual(anchor_placements, set(actual))
        for module in model.get_base_model().modules():
            if isinstance(module, LoraLayer) and "default" in module.lora_A:
                torch.testing.assert_close(
                    module.lora_A["default"].weight,
                    module.lora_A["cycle_old"].weight,
                    rtol=0,
                    atol=0,
                )
                torch.testing.assert_close(
                    module.lora_B["default"].weight,
                    module.lora_B["cycle_old"].weight,
                    rtol=0,
                    atol=0,
                )
        audit_language_lora(model, registered)
        frozen = {
            n: p.detach().clone()
            for n, p in model.named_parameters()
            if not p.requires_grad
        }
        optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad], lr=1e-3
        )
        ids = torch.tensor([[10, 11, 12, 13]])
        loss = model(input_ids=ids, labels=ids, use_cache=False).loss
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(
            any(
                p.grad is not None and p.grad.abs().sum() > 0
                for p in model.parameters()
                if p.requires_grad
            )
        )
        optimizer.step()
        for name, parameter in model.named_parameters():
            if name in frozen:
                self.assertIsNone(parameter.grad)
                torch.testing.assert_close(parameter, frozen[name], rtol=0, atol=0)

    def test_hybrid_qwen_decoder_scope_and_backward(self):
        import torch

        base, registered = self.base(hybrid=True)
        self.assertTrue(any("linear_attn" in name for name in registered))
        model = self.wrap(base, registered)
        audit_language_lora(model, registered)
        ids = torch.tensor([[10, 11, 12, 13]])
        loss = model(input_ids=ids, labels=ids, use_cache=False).loss
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertFalse(
            any(
                p.grad is not None
                for n, p in model.named_parameters()
                if "model.visual." in n
            )
        )


if __name__ == "__main__":
    unittest.main()
