import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'kaggle'))
from masked_policy import categorical_kl, mask_distribution, restore_contracts
from structured_actions import operation_schema, tokenizer_data


class MaskedPolicyTest(unittest.TestCase):
    def policy_and_sample(self):
        import torch
        from training.joint_policy import Sample

        class Tokenizer:
            eos_token_id=0
            all_special_ids=list(range(32))+[127]
            def __len__(self): return 128
            def encode(self,s,**kwargs): return list(s.encode('ascii'))
            def decode(self,tokens,**kwargs): return ''.join(chr(int(t)) for t in tokens)

        tok=Tokenizer()
        policy=SimpleNamespace(_json_tokenizer_data=tokenizer_data(tok,128))
        schema=operation_schema({'skip':{'parameters':{'type':'object','properties':{},
            'required':[],'additionalProperties':False}}},[],'main')
        schema['oneOf'][0]['properties'].pop('memory')
        tokens=torch.tensor(tok.encode('{"op":"tool","name":"skip","args":{}}'))
        sample=Sample(7,258,'main',{'input_ids':torch.tensor([tok.encode('prompt')])},tokens,None)
        sample.response_schema=schema
        return policy,sample

    def test_masked_kl_is_finite_exact_and_has_finite_gradients(self):
        import torch
        x=torch.tensor([[1.,2.,3.],[4.,2.,1.]],requires_grad=True)
        a=x.masked_fill(torch.tensor([[False,True,False],[False,True,False]]),-torch.inf).log_softmax(-1)
        b=torch.tensor([[.5,0.,1.],[0.,1.,.5]]).masked_fill(~torch.isfinite(a),-torch.inf).log_softmax(-1)
        kl=categorical_kl(a,b)
        expected=torch.stack([(a[i,[0,2]].exp()*(a[i,[0,2]]-b[i,[0,2]])).sum() for i in range(2)])
        torch.testing.assert_close(kl,expected)
        kl.sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertTrue(torch.equal(x.grad[:,1],torch.zeros(2)))
        torch.testing.assert_close(categorical_kl(a,a.detach()),torch.zeros(2))

    def test_actual_prefix_masks_normalize_and_reject_off_support_tokens(self):
        import torch
        p,s=self.policy_and_sample()
        logits=torch.randn(len(s.tokens),128,requires_grad=True)
        d=mask_distribution(p,s,logits.log_softmax(-1))
        torch.testing.assert_close(d.exp().sum(-1),torch.ones(len(s.tokens)))
        chosen=d.gather(-1,s.tokens[:,None]).squeeze(-1)
        self.assertTrue(torch.isfinite(chosen).all())
        (-chosen.sum()).backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        s.tokens[0]=ord('G')
        with self.assertRaisesRegex(ValueError,'outside'):
            mask_distribution(p,s,logits.log_softmax(-1))

    def test_different_supports_fail_and_cache_restores_exact_schema(self):
        import torch
        with self.assertRaisesRegex(ValueError,'different schema supports'):
            categorical_kl(torch.tensor([[0.,-torch.inf]]),torch.tensor([[-1.,-1.]]))
        _,s=self.policy_and_sample()
        schema=s.response_schema
        del s.response_schema
        with tempfile.TemporaryDirectory(dir=ROOT/'.tools') as temp:
            p=Path(temp)/'transitions.jsonl'
            # The actual runtime flattens request messages and strips request.
            p.write_text(json.dumps({'calls':[{'sample_id':7,'response_schema':schema,
                'structured_decoding':{'mask_replay':True}}]})+'\n')
            restore_contracts([s],temp)
            self.assertEqual(s.response_schema,schema)
            p.write_text(json.dumps({'calls':[]})+'\n')
            with self.assertRaisesRegex(ValueError,'no recorded'):
                restore_contracts([s],temp)


if __name__=='__main__': unittest.main()
