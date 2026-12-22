import copy
import io
import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'kaggle'))
import training  # noqa: F401
from gga.protocol import Action
from structured_actions import close_thinking, complete, operation_schema
from ui_grounding import rectangles, refine_click


class StructuredActionsTest(unittest.TestCase):
    def image(self, boxes):
        from PIL import Image, ImageDraw
        im = Image.new('RGB', (800, 900), '#e1e7ef')
        draw = ImageDraw.Draw(im)
        for box in boxes:
            draw.rounded_rectangle(box, radius=10, fill='#c9dcea', outline='#5795c1', width=2)
        b = io.BytesIO()
        im.save(b, format='JPEG', quality=95)
        return b.getvalue()

    def test_geometry_follows_public_rectangle_when_moved_and_keeps_far_clicks(self):
        for box in [(330, 510, 470, 550), (120, 250, 260, 290)]:
            data = self.image([box])
            found = rectangles(data)
            self.assertEqual(len(found), 1)
            expected = [(box[0]+box[2])//2, (box[1]+box[3])//2]
            self.assertLessEqual(max(abs(a-b) for a,b in zip(found[0]['center'], expected)), 3)
            obs = SimpleNamespace(image=data, frame=17)
            action = refine_click(Action('click', {'x': box[0]+20, 'y': box[3]+3}), obs)
            self.assertEqual([action.params['x'], action.params['y']], found[0]['center'])
            self.assertEqual(action.meta['ui_grounding']['frame'], 17)
            far = Action('click', {'x': 700, 'y': 700})
            self.assertEqual(refine_click(far, obs).params, {'x': 700, 'y': 700})

    def test_blank_scene_never_invents_button_or_changes_click(self):
        data = self.image([])
        self.assertEqual(rectangles(data), [])
        action = Action('click', {'x': 447, 'y': 556})
        self.assertEqual(refine_click(action, SimpleNamespace(image=data, frame=1)).params,
                         {'x': 447, 'y': 556})

    def test_actual_kaggle_tower_near_miss_is_grounded_without_game_identity(self):
        path = ROOT / '.tools/kaggle-gga-v1/v2-output/gga-harness-v2-eval/rank-0/harness-eval-general_tower_v2-1775001/images/ac574384b6c6b385ca79a6518d378b8489ec1d30d545e69260f20b0c7cc1eb32.jpg'
        if not path.exists():
            self.skipTest('private evaluation preview is not distributed with the repository')
        obs = SimpleNamespace(image=path.read_bytes(), frame=28)
        action = refine_click(Action('click', {'x': 447, 'y': 556}), obs)
        self.assertEqual(action.params, {'x': 401, 'y': 533})
        self.assertEqual(action.meta['ui_grounding']['requested'], [447, 556])

    def test_role_and_tool_schemas_reject_prose_unlisted_tools_and_main_return(self):
        from lmformatenforcer import JsonSchemaParser
        schema = operation_schema({'skip': {'parameters': {'type': 'object', 'properties': {},
            'required': [], 'additionalProperties': False}}}, [], 'main')
        parser = JsonSchemaParser(schema)
        self.assertNotIn('G', parser.get_allowed_characters())
        for char in '{"op":"tool","name":"skip","args":{}}':
            self.assertIn(char, parser.get_allowed_characters())
            parser = parser.add_character(char)
        self.assertTrue(parser.can_end())
        self.assertNotIn('return', json.dumps(schema))
        self.assertNotIn('imaginary_tool', json.dumps(schema))
        self.assertIn('return', json.dumps(operation_schema({}, [], 'coach')))
        self.assertIn('coach', json.dumps(operation_schema({}, ['coach'], 'main')))

    def test_actual_transformers_generation_is_json_and_closes_thinking_prefix(self):
        import torch
        from transformers import BatchEncoding, Qwen3Config, Qwen3ForCausalLM

        class Tokenizer:
            eos_token_id = 0
            all_special_ids = list(range(32)) + [127]
            def __len__(self): return 128
            def encode(self, text, **kwargs): return list(text.encode('ascii'))
            def decode(self, ids, skip_special_tokens=False):
                return ''.join(chr(int(i)) for i in ids if not skip_special_tokens or i not in self.all_special_ids)

        tokenizer = Tokenizer()
        model = Qwen3ForCausalLM(Qwen3Config(vocab_size=128, hidden_size=16, intermediate_size=32,
            num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1, head_dim=8,
            eos_token_id=0, pad_token_id=0))
        prefix = 'assistant\n<think>\n'
        def encode(request):
            ids = torch.tensor([tokenizer.encode(prefix)])
            return BatchEncoding({'input_ids': ids, 'attention_mask': torch.ones_like(ids)})
        policy = SimpleNamespace(torch=torch, model=model, processor=SimpleNamespace(tokenizer=tokenizer),
            encode=encode, temperature=.6, next_id=0, version=258, samples=[], calls=[])
        inputs, closed = close_thinking(encode({}), tokenizer, torch)
        self.assertTrue(closed)
        before = inputs['input_ids'].clone()
        inputs, closed = close_thinking(inputs, tokenizer, torch)
        self.assertFalse(closed)
        self.assertTrue(torch.equal(before, inputs['input_ids']))
        request = {'response_schema': operation_schema({'skip': {'parameters': {'type': 'object',
            'properties': {}, 'required': [], 'additionalProperties': False}}}, [], 'main'),
            'metadata': {'agent_role': 'main'}, 'max_tokens': 100}
        # A byte/character tokenizer needs one token per memory character;
        # constrain this smoke case to the compact operation, tested separately.
        for branch in request['response_schema']['oneOf']:
            branch['properties'].pop('memory', None)
        torch.manual_seed(53)
        response = complete(policy, copy.deepcopy(request))
        raw = response['choices'][0]['message']['content']
        self.assertEqual(json.loads(raw), {'op': 'tool', 'name': 'skip', 'args': {}})
        self.assertEqual(response['choices'][0]['finish_reason'], 'stop')
        self.assertEqual(tokenizer.decode(policy.samples[0].tokens, skip_special_tokens=True), raw)
        self.assertTrue(torch.isfinite(policy.samples[0].old_logps).all())
        self.assertTrue(policy.calls[0]['structured_decoding']['thinking_prefix_closed'])
        from training.joint_policy import JointQwenPolicy
        from masked_policy import mask_distribution

        sample=policy.samples[0]
        recomputed=mask_distribution(policy,sample,JointQwenPolicy.log_distribution(policy,sample,training=False))
        selected=recomputed.gather(-1,sample.tokens[:,None]).squeeze(-1).detach()
        torch.testing.assert_close(selected,sample.old_logps,atol=2e-5,rtol=2e-5)
        # Exercise the production optimizer with actual HF-generated masked tokens.
        from tests.test_game_pipeline import PipelineTest
        from pipeline_policy import stream_update
        _,ctx,_,cfg=PipelineTest().toy()
        policy.optimizer=torch.optim.AdamW(model.parameters(),lr=.001)
        policy.log_distribution=lambda s,training=True:mask_distribution(policy,s,JointQwenPolicy.log_distribution(policy,s,training=training))

        class View:
            def snapshot(self):
                self.model=copy.deepcopy(policy.model)
                for p in self.model.parameters():p.requires_grad_(False)
            def distribution(self,s,training=False):
                owner=SimpleNamespace(torch=torch,model=self.model,temperature=policy.temperature,
                    _json_tokenizer_data=policy._json_tokenizer_data)
                with torch.no_grad():
                    return mask_distribution(owner,s,JointQwenPolicy.log_distribution(owner,s,training=training)).detach()
            def verify(self):
                assert all(p.grad is None and not p.requires_grad for p in self.model.parameters())
                return {'frozen':True}
            def activate_default(self):policy.model.eval()
        policy.anchor=View();policy.anchor.snapshot()
        policy.reference=View();policy.reference.snapshot()
        frozen=copy.deepcopy(policy.reference.model.state_dict())
        cfg.update(structured_decoding=True,ppo_epochs=1,minibatch_calls_per_rank=1,learning_rate=.001)
        report=stream_update(policy,ctx,[{'sample':sample,'weight':1/sample.tokens.numel(),
            'advantage':1.,'game':'native-public-screenshot'}],cfg)
        self.assertTrue(report['updated'])
        self.assertNotEqual(report['before'],report['after'])
        for key,value in frozen.items():torch.testing.assert_close(value,policy.reference.model.state_dict()[key],rtol=0,atol=0)


if __name__ == '__main__':
    unittest.main()
