import copy,json,sys,unittest
from pathlib import Path
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'kaggle'))
import training
from eval_inference import complete_batch,merge_inputs
from structured_actions import complete,operation_schema


def toy_policy():
    import torch
    from transformers import BatchEncoding,Qwen3Config,Qwen3ForCausalLM
    class Tokenizer:
        eos_token_id=0;all_special_ids=list(range(32))+[127]
        def __len__(self):return 128
        def encode(self,text,**kwargs):return list(text.encode('ascii'))
        def decode(self,ids,skip_special_tokens=False):
            return ''.join(chr(int(i)) for i in ids if not skip_special_tokens or i not in self.all_special_ids)
    torch.manual_seed(71)
    model=Qwen3ForCausalLM(Qwen3Config(vocab_size=128,hidden_size=16,intermediate_size=32,
        num_hidden_layers=1,num_attention_heads=2,num_key_value_heads=1,head_dim=8,eos_token_id=0,pad_token_id=0))
    model.eval();tokenizer=Tokenizer()
    def encode(request):
        ids=torch.tensor([tokenizer.encode(request.get('prefix','assistant\n<think>\n'))])
        return BatchEncoding({'input_ids':ids,'attention_mask':torch.ones_like(ids)})
    return SimpleNamespace(torch=torch,model=model,processor=SimpleNamespace(tokenizer=tokenizer),
        encode=encode,temperature=.6,next_id=0,version=712,samples=[],calls=[],supports_tool_ppo=False)


def request(name='skip',**extra):
    schema=operation_schema({name:{'parameters':{'type':'object','properties':{},'required':[],
        'additionalProperties':False}}},[],'main')
    for branch in schema['oneOf']:branch['properties'].pop('memory',None)
    return {'response_schema':schema,'metadata':{'agent_role':'main'},'max_tokens':100,**extra}


class EvaluationInferenceTest(unittest.TestCase):
    def test_mixed_schemas_padding_stopping_and_training_experience_omission(self):
        policy=toy_policy();requests=[request(),request('vision',prefix='longer user context\nassistant\n<think>\n'),request(max_tokens=4)]
        responses,records=complete_batch(policy,requests,[51,52,53])
        for i,name in enumerate(('skip','vision')):
            self.assertEqual(json.loads(responses[i]['choices'][0]['message']['content']),{'op':'tool','name':name,'args':{}})
            self.assertEqual(responses[i]['choices'][0]['finish_reason'],'stop')
            self.assertIsNone(policy.samples[i].inputs);self.assertIsNone(policy.samples[i].old_logps)
            self.assertIsNone(records[i]['behavior_logps']);self.assertTrue(records[i]['evaluation_only'])
        self.assertNotEqual(responses[0]['usage']['prompt_tokens'],responses[1]['usage']['prompt_tokens'])
        self.assertEqual(policy.samples[0].tokens[-1].item(),ord('}'))
        self.assertEqual(responses[2]['choices'][0]['finish_reason'],'length')
        self.assertEqual(responses[2]['usage']['completion_tokens'],4)

    def test_multimodal_image_order_and_types_are_not_mixed(self):
        import torch
        a={'input_ids':torch.tensor([[1,2]]),'attention_mask':torch.ones(1,2,dtype=torch.long),
            'pixel_values':torch.ones(3,4),'image_grid_thw':torch.tensor([[1,1,3]])}
        b={'input_ids':torch.tensor([[3]]),'attention_mask':torch.ones(1,1,dtype=torch.long),
            'pixel_values':torch.full((2,4),2.),'image_grid_thw':torch.tensor([[1,1,2]])}
        batch=merge_inputs([a,b],torch,0)
        self.assertEqual(batch['input_ids'].tolist(),[[1,2],[0,3]])
        self.assertEqual(batch['image_grid_thw'].tolist(),[[1,1,3],[1,1,2]])
        self.assertEqual(batch['pixel_values'][:,0].tolist(),[1,1,1,2,2])
        with self.assertRaises(ValueError):merge_inputs([{**a,'unknown_image_field':torch.ones(1)}],torch,0)

    def test_eval_guard_and_legacy_profile_preserve_ppo_capture(self):
        policy=toy_policy();policy.supports_tool_ppo=True
        with self.assertRaises(ValueError):complete_batch(policy,[request()],[1])
        policy.profile_inference=True;policy.torch.manual_seed(55)
        response=complete(policy,request())
        self.assertEqual(response['choices'][0]['finish_reason'],'stop')
        self.assertTrue(policy.samples[-1].inputs)
        self.assertTrue(policy.torch.isfinite(policy.samples[-1].old_logps).all())
        self.assertIn('score_and_token_copy_s',policy.calls[-1]['inference_profile'])

    def test_request_random_stream_is_independent_of_batch_position(self):
        policy=toy_policy();req=request()
        req['response_schema']['oneOf']+=copy.deepcopy(request('vision')['response_schema']['oneOf'])
        single,_=complete_batch(policy,[req],[123])
        batch,_=complete_batch(policy,[request('vision',prefix='different length'),req],[987,123])
        self.assertEqual(single[0]['choices'],batch[1]['choices'])


if __name__=='__main__':unittest.main()
