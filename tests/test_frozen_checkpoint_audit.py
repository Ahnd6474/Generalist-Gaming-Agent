import hashlib
from types import SimpleNamespace
import unittest
import torch
from human_play.paths import configure_runtime
configure_runtime()
from frozen_checkpoint_audit import loaded_digest


class FrozenFingerprintTests(unittest.TestCase):
    def fixture(self):
        names=['base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_A.default.weight',
            'base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_B.default.weight']
        tensors=[torch.tensor([[1.,2.]]),torch.tensor([[3.],[4.]])];h=hashlib.sha256()
        for name,tensor in zip(names,tensors):h.update(name.encode());h.update(tensor.float().numpy().tobytes())
        return names,tensors,{'names':list(names),'parameters':4,'digest':h.hexdigest()}
    def test_frozen_digest_matches_legacy_training_order_and_dtype(self):
        names,tensors,manifest=self.fixture();model=SimpleNamespace(named_parameters=lambda:list(zip(names,tensors)))
        self.assertEqual(loaded_digest(model,manifest),manifest['digest'])
        self.assertTrue(all(not t.requires_grad for t in tensors))
    def test_changed_weights_and_reordered_registration_are_rejected(self):
        names,tensors,manifest=self.fixture();tensors[0][0,0]+=1
        with self.assertRaises(ValueError):loaded_digest(SimpleNamespace(named_parameters=lambda:list(zip(names,tensors))),manifest)
        names,tensors,manifest=self.fixture()
        with self.assertRaises(ValueError):loaded_digest(SimpleNamespace(named_parameters=lambda:list(zip(names,tensors))[::-1]),manifest)
    def test_extra_adapter_or_trainable_tensor_is_rejected(self):
        names,tensors,manifest=self.fixture();tensors[0].requires_grad_(True)
        with self.assertRaises(ValueError):loaded_digest(SimpleNamespace(named_parameters=lambda:list(zip(names,tensors))),manifest)
        names,tensors,manifest=self.fixture();names.append('vision.lora_A.default.weight');tensors.append(torch.ones(1))
        with self.assertRaises(ValueError):loaded_digest(SimpleNamespace(named_parameters=lambda:list(zip(names,tensors))),manifest)


if __name__=='__main__':unittest.main()
