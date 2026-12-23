import copy,json,sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'kaggle'))
from context_feedback import adapt,VARIANTS
from tests import test_context_freshness as support


class ContextFeedbackTest(unittest.TestCase):
    def request(self):
        request=support.ContextFreshnessTest.request(self)
        state=json.loads(request['messages'][1]['content'][0]['text'])
        state.update(last_action={'tool':'click','ok':False,'error':'out of bounds','frame':12},
            interface_error='invalid x',recent_requests_not_confirmed_execution=[{'requested':{'tool':'skip'}}],
            public_effect={'status':'measured','observed_frame':12,'screen_change':.2,'local_change':.1},
            execution_flow={'consecutive_skip_decisions':8,'active_program':False,'remaining_calls':4})
        request['messages'][1]['content'][0]['text']=json.dumps(state)
        return request

    def test_compact_preserves_errors_pixels_memory_results_and_action_support(self):
        from agent_runtime import payloads
        request=self.request();saved=copy.deepcopy(request);out=adapt(request,'compact')
        old,_,_=payloads(request['messages']);state,_,_=payloads(out['messages'])
        for key in ('memory','returned_results','held','program_left_s','game'):self.assertEqual(state[key],old[key])
        self.assertNotIn('recent_requests_not_confirmed_execution',state)
        self.assertEqual(state['execution_flow'],{'active_program':False,'remaining_calls':4})
        feedback=json.loads(out['messages'][1]['content'][-1]['text'])['execution_feedback']
        self.assertEqual(feedback['current_interface_error'],'invalid x')
        self.assertFalse(feedback['dispatch']['ok']);self.assertEqual(feedback['dispatch']['error'],'out of bounds')
        self.assertEqual(feedback['pixel_measurement']['screen_change'],.2)
        self.assertEqual(out['response_schema'],request['response_schema'])
        self.assertEqual(out['messages'][1]['content'][1],request['messages'][1]['content'][1])
        self.assertEqual(request,saved)

    def test_subfield_interventions_do_not_remove_other_feedback(self):
        from agent_runtime import payloads
        request=self.request();state,_,_=payloads(adapt(request,'drop_history')['messages'])
        self.assertEqual(state['interface_error'],'invalid x')
        self.assertIn('last_action',state);self.assertIn('public_effect',state)
        state,_,_=payloads(adapt(request,'drop_flow')['messages'])
        self.assertNotIn('consecutive_skip_decisions',state['execution_flow'])
        self.assertEqual(state['execution_flow']['remaining_calls'],4)
        self.assertIn('public_action_feedback',state)
        self.assertEqual(adapt(request,'full'),request)
        self.assertEqual(len(VARIANTS),10)


if __name__=='__main__':unittest.main()
