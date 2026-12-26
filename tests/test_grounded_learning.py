import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'kaggle'),str(ROOT)]
from tests.test_branch_credit import request
from grounded_candidates import proposal_pool
from branch_credit import Candidate, root_advantages, ppo_record
from correction_data import teacher_winner, data_gate, deduplicate


class GroundedLearningTests(unittest.TestCase):
    def test_one_documented_menu_key_is_not_padded_with_hold_variants(self):
        from unittest.mock import patch
        from structured_actions import operation_schema
        cards={'press_key':{'parameters':{'type':'object','properties':{'key':{'enum':['Enter']},
            'hold_ms':{'type':'integer','minimum':1,'maximum':500}},'required':['key','hold_ms'],
            'additionalProperties':False}}}
        state={'frame':0,'game':{'width':100,'height':100,'controls':'Press Enter to start.'}}
        evidence={'state':state,'info':state['game'],'frame':0,'objects':[],
            'labels':[{'text':'Start','center':[50,50],'box':[40,40,60,60]}],
            'rectangles':[],'image_sha256':'public'}
        req={'response_schema':operation_schema(cards,['skill'],'main'),'metadata':{'agent_role':'main'}}
        with patch('grounded_candidates.public_evidence',return_value=evidence):
            proposals,_=proposal_pool(req)
        enter=[p for p in proposals if p['value'].get('name')=='press_key']
        self.assertEqual(len(enter),1)
        self.assertEqual(enter[0]['category'],'start')

    def test_clicks_follow_current_objects(self):
        proposals,_=proposal_pool(request())
        clicks=[p['value']['args'] for p in proposals if p['value'].get('name')=='click']
        self.assertEqual({(v['x'],v['y']) for v in clicks},{(15,15),(35,15),(55,15),(75,15)})
        self.assertFalse(any(p['value'].get('name') in {'crop','scroll'} for p in proposals))

    def test_stale_objects_do_not_become_coordinates(self):
        r=request();state=json.loads(r['messages'][0]['content'][0]['text'])
        state['frame']=10
        r['messages'][0]['content'][0]['text']=json.dumps(state)
        proposals,evidence=proposal_pool(r)
        self.assertEqual(evidence['objects'],[])
        self.assertFalse(any(p['value'].get('name')=='click' for p in proposals))

    def test_no_schema_padding_when_evidence_is_missing(self):
        from branch_credit import make_candidates
        r=request();r['messages']=[]
        with self.assertRaisesRegex(ValueError,'insufficient'):
            make_candidates(r,{'op':'tool','name':'skip','args':{}},[],count=4)

    def test_default_button_alias_is_not_extra_candidate(self):
        from branch_credit import action_key
        self.assertEqual(action_key({'op':'tool','name':'click','args':{'x':1,'y':2}}),
            action_key({'op':'tool','name':'click','args':{'x':1,'y':2,'button':'left'}}))

    def test_loo_preserves_duplicates_and_excludes_forced(self):
        cs=[Candidate({'a':0},'factual'),Candidate({'a':1},'policy',[0,1]),Candidate({'a':2},'forced')]
        outcomes={c.key:[{'task_return':v,'cost':0,'valid':True,'replay_verified':True}] for c,v in zip(cs,[1,0,100])}
        a=root_advantages(cs,outcomes,[{'a':1},{'a':1}])
        self.assertGreater(a[0],0);self.assertLess(a[1],0);self.assertEqual(a[1],a[2])
        outcomes[cs[2].key][0]['task_return']=-100
        self.assertEqual(a,root_advantages(cs,outcomes,[{'a':1},{'a':1}]))

    def test_equal_native_roots_cannot_learn_cost_shortcut(self):
        cs=[Candidate({'a':0},'factual'),Candidate({'a':1},'policy',[0,1])]
        outcomes={c.key:[{'task_return':0,'cost':v}] for c,v in zip(cs,[1,0])}
        self.assertEqual(root_advantages(cs,outcomes,[{'a':1},{'a':1}]),[0,0,0])

    def test_policy_root_requires_actual_sampling_and_replay(self):
        sample=SimpleNamespace(old_logps=[-.1],collection_origin='auxiliary')
        with self.assertRaises(ValueError):ppo_record(sample,'game',1,origin='policy-root',root_verified=True)
        sample.collection_origin='policy-root'
        with self.assertRaises(ValueError):ppo_record(sample,'game',1,origin='policy-root')
        self.assertEqual(ppo_record(sample,'game',1,origin='policy-root',root_verified=True)['credit_method'],'policy-root-mc-loo')

    def test_teacher_winner_requires_paired_consistent_gain(self):
        cs=[Candidate({'a':0},'factual'),Candidate({'a':1},'forced')]
        row=lambda v:dict(task_return=v,valid=True,replay_verified=True)
        outcomes={cs[0].key:[row(.2),row(.4)],cs[1].key:[row(.5),row(.3)]}
        self.assertIsNone(teacher_winner(cs,outcomes,.001))
        outcomes[cs[1].key][1]=row(.6)
        self.assertEqual(teacher_winner(cs,outcomes,.001),cs[1])

    def test_repeated_rows_cannot_pass_data_gate(self):
        row={'id':'same','game':'game','seed':1,'role':'main','native_verified':True,
            'ppo_eligible':False,'supervision_kind':'root-correction'}
        cfg=dict(min_rows=2,min_root_corrections=2,min_rows_per_game=2,min_seeds_per_game=2)
        self.assertFalse(data_gate([row]*100,['game'],cfg)['passed'])
        self.assertEqual(len(deduplicate([row]*100)),1)

    def test_teacher_rows_never_enter_real_ppo_optimizer(self):
        from tests.test_game_pipeline import PipelineTest
        from pipeline_policy import stream_update
        policy,ctx,records,cfg=PipelineTest().toy()
        records[0]['ppo_eligible']=False
        with self.assertRaises(ValueError):stream_update(policy,ctx,records,cfg)

    def test_native_highwater_cannot_farm_reset_or_cost(self):
        from branch_timing import native_return
        from unittest.mock import patch
        game=SimpleNamespace(spec=SimpleNamespace(scoring={},id='game'))
        readings=[{'frame':f,'reading':v} for f,v in [(0,0),(20,.5),(40,0),(60,.5),(80,1)]]
        with patch('branch_rollout.task_value',side_effect=lambda v,*_:v):
            self.assertAlmostEqual(native_return(readings,0,0,game,{'branch':{'discount_per_second':.9}}),.5*.9+.5*.9**4)


if __name__=='__main__':unittest.main()
