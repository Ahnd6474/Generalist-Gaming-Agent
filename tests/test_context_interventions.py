import copy,json,sys,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'kaggle'))
from context_interventions import transform,profiles_factorial


class ContextInterventionsTest(unittest.TestCase):
    def request(self):
        state={'game':{'controls':'Click Start','width':800,'height':900},'memory':'Start screen',
            'reusable_lessons':['old observation'],'returned_results':[{'agent':'coach','result':{'summary':'wait'}}],
            'last_action':{'tool':'click','ok':False},'interface_error':'failed',
            'public_effect':{'screen_change':0},'public_action_feedback':{'consecutive_same_requests':3},
            'held':{'keys':[]},'program_left_s':0,'remaining_internal_calls':3,
            'public_ui':{'rectangles':[]},'public_tool_state':{'already_inspected_this_observation':True},
            'execution_flow':{'last_input_acknowledged':False,'consecutive_skip_decisions':6,
                'stagnation_warning':'stuck','start_hint':{'tool':'click'},'active_program':False,
                'next_operation':'use returned evidence'}}
        return {'messages':[{'role':'system','content':'same prompt'}, {'role':'user','content':[
            {'type':'text','text':json.dumps(state)}, {'type':'image_url','image_url':{'url':'data:image/jpeg;base64,original'}},
            {'type':'text','text':json.dumps({'public_crop':{'box':[1,2,3,4]}})},
            {'type':'image_url','image_url':{'url':'data:image/jpeg;base64,crop'}}]}],
            'response_schema':{'oneOf':['fixed']},'metadata':{'agent_role':'main'}}

    def state(self,r):return json.loads(r['messages'][1]['content'][0]['text'])

    def test_one_channel_changes_no_other_channel_or_schema(self):
        raw=self.request();saved=copy.deepcopy(raw)
        full,_=transform(raw,());self.assertEqual(full,raw)
        a,audit=transform(raw,('memory',));state=self.state(a)
        self.assertNotIn('memory',state);self.assertNotIn('reusable_lessons',state)
        self.assertEqual(state['returned_results'],self.state(raw)['returned_results'])
        self.assertEqual(state['last_action'],self.state(raw)['last_action'])
        self.assertEqual(a['response_schema'],raw['response_schema'])
        self.assertEqual(a['messages'][1]['content'][1],raw['messages'][1]['content'][1])
        self.assertEqual(raw,saved)

    def test_results_ablation_removes_only_derived_crop_image(self):
        raw=self.request();a,_=transform(raw,('results',));state=self.state(a)
        self.assertNotIn('returned_results',state)
        self.assertEqual(state['memory'],'Start screen')
        images=[p for p in a['messages'][1]['content'] if p['type']=='image_url']
        self.assertEqual([p['image_url']['url'] for p in images],['data:image/jpeg;base64,original'])

    def test_feedback_preserves_current_held_controls_start_hint_and_budget(self):
        raw=self.request();a,_=transform(raw,('feedback',));state=self.state(a)
        self.assertNotIn('last_action',state);self.assertNotIn('public_effect',state)
        self.assertNotIn('consecutive_skip_decisions',state['execution_flow'])
        self.assertEqual(state['remaining_internal_calls'],3)
        self.assertIn('start_hint',state['execution_flow']);self.assertIn('held',state)
        self.assertEqual(state['memory'],'Start screen');self.assertIn('returned_results',state)

    def test_factorial_has_all_eight_combinations(self):
        self.assertEqual(len(profiles_factorial()),8)
        self.assertEqual({frozenset(v) for v in profiles_factorial().values()},
            {frozenset(c for i,c in enumerate(['memory','results','feedback']) if n&(1<<i)) for n in range(8)})


if __name__=='__main__':unittest.main()
