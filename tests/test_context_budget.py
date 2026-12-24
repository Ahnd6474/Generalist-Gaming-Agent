import copy,json,sys,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'kaggle'))
from context_budget import compact,encode_with_budget


def request():
    tracks=[{'track_id':f'track_{i}','object_id':f'card_{i}','kind':'card','state':'hidden',
        'face_group':None if i%2 else 'seen_pair','selectable':bool(i%3),'visible':True,
        'center':[10+i*7.123456789,30.987654321],'box':[i,20,i+10,40],
        'velocity_px_s':[1.123456789,2.123456789],'predicted_center':[33.123456789,44.123456789],
        'identity':'approximate association, not semantic certainty'} for i in range(32)]
    result={'agent':'host_tool','tool':'track_objects','result':{'tracks':tracks,'observed_frame':12}}
    child={'agent':'perceive','result':{'summary':'Do not choose the first card.','detail':{'value':0.123456789}}}
    state={'game':{'width':800,'height':600,'controls':'Click a covered card.'},'frame':12,
        'memory':'Keep the known pair at (120,220) and (400,220).','task_context':{'objective':'match'},
        'returned_results':[copy.deepcopy(result),child,copy.deepcopy(result)]}
    return {'messages':[{'role':'system','content':'Use public evidence.'},{'role':'user','content':[
        {'type':'text','text':json.dumps(state)},{'type':'image_url','image_url':{'url':'data:image/png;base64,UNCHANGED'}},
        {'type':'text','text':'NEXT RESPONSE: one JSON operation.'}]}],
        'max_tokens':192,'metadata':{'agent_role':'main'},'response_schema':{'enum':['act','read']}}


def state(req):return json.loads(req['messages'][1]['content'][0]['text'])


class ContextBudgetTests(unittest.TestCase):
    def test_dedup_keeps_all_entities_child_findings_memory_image_and_schema(self):
        original=request();before=copy.deepcopy(original);value,changes=compact(original)
        self.assertEqual(original,before)
        a,b=state(original),state(value)
        self.assertEqual(a['memory'],b['memory']);self.assertEqual(a['task_context'],b['task_context'])
        self.assertEqual(b['returned_results'][0],a['returned_results'][1])
        self.assertEqual(len(b['returned_results'][-1]['result']['tracks']),32)
        self.assertEqual(value['messages'][1]['content'][1:],original['messages'][1]['content'][1:])
        self.assertEqual(value['response_schema'],original['response_schema'])
        self.assertTrue(changes)

    def test_table_preserves_missing_null_false_and_every_id(self):
        original=request();state0=state(original)
        del state0['returned_results'][-1]['result']['tracks'][3]['face_group']
        original['messages'][1]['content'][0]['text']=json.dumps(state0)
        normal,_=compact(original);packed,_=compact(original,2)
        table=state(packed)['returned_results'][-1]['result']['tracks_table']
        restored=[{k:v for k,v,bit in zip(table['columns'],row,present) if bit=='1'}
            for row,present in zip(table['rows'],table['present'])]
        self.assertEqual(restored,state(normal)['returned_results'][-1]['result']['tracks'])
        self.assertEqual(len(restored),32)

    def test_encoded_bound_reserves_generation_and_thinking_and_records_effective_request(self):
        import torch
        def encode(req):
            size=len(req['messages'][1]['content'][0]['text'])//2+100
            return {'input_ids':torch.arange(size)[None,:]}
        req=request();initial=encode(req)['input_ids'].shape[-1]
        packed,_=compact(req,2);target=encode(packed)['input_ids'].shape[-1]+200
        result=encode_with_budget(req,encode,target)
        self.assertLessEqual(result['input_ids'].shape[-1]+200,target)
        audit=req['metadata']['context_budget']
        self.assertEqual(audit['before_tokens'],initial)
        self.assertEqual(audit['representation_level'],2)
        self.assertEqual(audit['after_tokens'],encode(req)['input_ids'].shape[-1])
        self.assertFalse(audit['memory_truncated']);self.assertFalse(audit['token_ids_sliced'])

    def test_under_budget_request_is_identical_and_irreducible_input_is_not_mutated(self):
        from types import SimpleNamespace
        req=request();before=copy.deepcopy(req)
        encode=lambda r:{'input_ids':SimpleNamespace(shape=(1,10))}
        encode_with_budget(req,encode,500);self.assertEqual(req,before)
        with self.assertRaisesRegex(ValueError,'irreducible public context'):
            encode_with_budget(req,lambda r:{'input_ids':SimpleNamespace(shape=(1,10000))},8192)
        self.assertEqual(req,before)


class ReadGuardTests(unittest.TestCase):
    def test_reads_are_not_reoffered_on_same_pixels_without_input_but_restore_after_input(self):
        import training  # noqa: F401 -- Registers the official protocol import path.
        from agent_runtime import make_agent,payloads
        from tests.test_interaction_harness import Backend,observation
        from gga.protocol import tools
        backend=Backend([{'op':'tool','name':'track_objects','args':{}},
            {'op':'tool','name':'skip','args':{}},
            {'op':'tool','name':'press_key','args':{'key':'Enter'}},
            {'op':'tool','name':'press_key','args':{'key':'Enter'}}])
        agent=make_agent(backend,interaction=True)
        agent.step(observation(),tools(200,160))
        agent.step(observation(4,ack={'tool':'skip','ok':True}),tools(200,160))
        second=payloads(backend.requests[-1]['messages'])[0]
        self.assertNotIn('track_objects',second['response_contract']['allowed_tools'])
        self.assertIn('track_objects',second['interaction_state']['reuse_supplied_tools'])
        agent.step(observation(8,ack={'tool':'press_key','ok':True}),tools(200,160))
        third=payloads(backend.requests[-1]['messages'])[0]
        self.assertIn('track_objects',third['response_contract']['allowed_tools'])

    def test_changed_pixels_allow_fresh_tracking_and_two_reads_reserve_input(self):
        import training  # noqa: F401 -- Registers the official protocol import path.
        from skill_runtime import install_classes
        from tests.test_interaction_harness import observation
        _,Tool=install_classes();box=Tool();obs=observation();box.observe(obs)
        box.call('scene_snapshot',{'name':'before'},obs)
        self.assertNotIn('scene_snapshot',box.cards(obs))
        box.call('track_objects',{},obs)
        self.assertFalse(set(box.cards(obs)) & {'track_objects','scene_snapshot','skill_library'})
        changed=observation(4,x=40,ack={'tool':'skip','ok':True});box.observe(changed)
        self.assertFalse(box.redundant_reads(changed,{'track_objects'}))
        self.assertIn('track_objects',box.cards(changed))


if __name__=='__main__':unittest.main()
