import copy,json,sys,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'kaggle'))
from context_freshness import ContextScope


class ContextFreshnessTest(unittest.TestCase):
    def request(self,frame=10,elapsed=.5):
        return {'messages':[{'role':'system','content':'same base prompt'},{'role':'user','content':[
            {'type':'text','text':json.dumps({'game':{'controls':'click'},'frame':frame,'elapsed_s':elapsed,
                'memory':'Start visible','last_action':{'ok':True},'held':{},'program_left_s':0,
                'returned_results':[{'agent':'coach','frame_id':2,'result':{'summary':'Wait','action':{'tool':'skip'}}},
                    {'agent':'host_tool','tool':'notes','host_generated':True,'result':{'value':'card1=leaf'}}],
                'public_action_feedback':{'stagnation_review':'Record a failure lesson in memory.'}})},
            {'type':'image_url','image_url':{'url':'data:image/jpeg;base64,same'}}]}],
            'response_schema':{'oneOf':['unchanged']}}

    def state(self,r):return json.loads(r['messages'][1]['content'][0]['text'])

    def test_unchanged_note_does_not_renew_provenance(self):
        scope=ContextScope();raw=self.request();saved=copy.deepcopy(raw)
        scope.apply(raw,frame_id=1)
        out=scope.apply(self.request(30,1.5),frame_id=1)
        note=self.state(out)['historical_model_note']
        self.assertEqual(note['observed_frame'],10);self.assertEqual(note['age_s'],1.)
        self.assertEqual(raw,saved)
        self.assertEqual(out['response_schema'],raw['response_schema'])
        self.assertEqual(out['messages'][1]['content'][1],raw['messages'][1]['content'][1])

    def test_old_recommendation_expires_but_note_and_same_frame_reply_remain(self):
        scope=ContextScope();first=scope.apply(self.request(),frame_id=1)
        self.assertEqual(len(self.state(first)['returned_results']),2)
        same=scope.apply(self.request(),frame_id=1)
        self.assertEqual(len(self.state(same)['returned_results']),2)
        later=scope.apply(self.request(30,1.5),frame_id=1);state=self.state(later)
        self.assertEqual(len(state['returned_results']),1)
        self.assertEqual(state['returned_results'][0]['tool'],'notes')
        self.assertNotIn('action',state['historical_results'][0])

    def test_input_ack_is_not_reported_as_progress_and_wait_stays_available(self):
        out=ContextScope().apply(self.request(),frame_id=1);state=self.state(out)
        self.assertTrue(state['input_ack_semantics']['accepted'])
        self.assertIn('not established',state['input_ack_semantics']['means'])
        self.assertEqual(out['response_schema'],self.request()['response_schema'])

    def test_disabled_channels_are_unchanged_including_prompt(self):
        raw=self.request();scope=ContextScope()
        self.assertEqual(scope.apply(raw,frame_id=1,memory=False,results=False,feedback=False),raw)
        out=scope.apply(raw,frame_id=1,memory=True,results=False,feedback=False)
        state=self.state(out);original=self.state(raw)
        self.assertEqual(state['returned_results'],original['returned_results'])
        self.assertEqual(state['public_action_feedback'],original['public_action_feedback'])
        self.assertNotIn('input_ack_semantics',state)
        self.assertNotIn('historical_results are expired',out['messages'][0]['content'])

    def test_real_agent_keeps_model_wait_then_executes_next_model_input(self):
        from tests.test_model_harness import HarnessTest
        from context_freshness import scoped_agent_class
        env,obs=HarnessTest.environment(self)
        replies=[HarnessTest.response(self,{'op':'tool','name':'skip','args':{},'memory':'Start visible'}),
            HarnessTest.response(self,{'op':'tool','name':'press_key','args':{'key':'Enter','hold_ms':50}})]
        backend=HarnessTest.backend(self,replies)
        agent=scoped_agent_class()(backend)
        wait=agent.step(obs,env.tools())
        self.assertEqual(wait.tool,'skip')
        self.assertEqual(agent.last_trace['status'],'complete')
        next_obs=env.step(wait).observation
        action=agent.step(next_obs,env.tools())
        self.assertEqual(action.tool,'press_key');self.assertEqual(action.params['key'],'Enter')
        self.assertEqual(agent.last_trace['status'],'complete')
        state=next(json.loads(p['text']) for p in backend.requests[1]['messages'][1]['content']
            if p.get('type')=='text' and p['text'].startswith('{') and '"game"' in p['text'])
        self.assertEqual(state['memory'],'')
        self.assertEqual(state['historical_model_note']['observed_frame'],obs.frame)
        self.assertEqual(state['historical_model_note']['text'],'Start visible')


if __name__=='__main__':unittest.main()
