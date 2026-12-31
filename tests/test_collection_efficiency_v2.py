import copy
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'kaggle'),str(ROOT)]
from branch_rollout import response_for
from branch_credit import Candidate
from collection_efficiency import screened_comparisons
from correction_data import teacher_winner
from tests.test_model_tool_branches import request


class EfficientCollectionTests(unittest.TestCase):
    def test_compact_four_still_compare_direct_action_tools_and_a_subagent(self):
        from model_candidates import generate_candidates
        values=[{'op':'tool','name':'click','args':{'x':15,'y':15}},
            {'op':'tool','name':'scene_snapshot','args':{'name':'before'}},
            {'op':'call','agent':'skill','task':'Test one documented input, verify it, act and return.','context':{}}]
        class View:
            def __init__(self,*args):self.calls=[];self.samples=[];self.i=0
            def complete(self,req):
                v=values[self.i];self.i+=1;self.calls.append({'sampling_seed':self.i});return response_for(v)
        with patch('eval_inference.EvaluationPolicyView',View):
            cs,_=generate_candidates(SimpleNamespace(version=1110),request(),{'op':'tool','name':'skip','args':{}},
                count=4,seed=1,cfg={'candidate_plan':'compact-diverse'})
        self.assertEqual(len(cs),4)
        self.assertEqual([c.value.get('name',c.value.get('agent')) for c in cs],['skip','click','scene_snapshot','skill'])

    def test_screening_keeps_exact_two_seed_winner_and_saves_losing_confirmations(self):
        cs=[Candidate({'i':i},'factual' if i==0 else 'forced') for i in range(4)]
        returns=[[.3,.3],[.1,.9],[.5,.4],[.3,.8]]
        def execute(c,rep):return {'valid':True,'replay_verified':True,'task_return':returns[c.value['i']][rep]},[]
        full,_,a=screened_comparisons(cs,execute,margin=.0001,screen=False)
        short,_,b=screened_comparisons(cs,execute,margin=.0001,screen=True)
        self.assertEqual(teacher_winner(cs,full,.0001).key,teacher_winner(cs,short,.0001).key)
        self.assertEqual(a['executed_comparisons'],8);self.assertEqual(b['executed_comparisons'],6)
        self.assertEqual(len(short[cs[2].key]),2)

    def test_completed_positive_suffix_is_persisted_before_another_comparison_times_out(self):
        from grounded_collection import collect_teacher_corrections
        req=request();v={'op':'tool','name':'click','args':{'x':15,'y':15}}
        cs=[Candidate({'op':'tool','name':'skip','args':{}},'factual'),
            *[Candidate({'op':'tool','name':'click','args':{'x':x,'y':15}},'forced') for x in [15,35,55]]]
        record={'sample_id':7,'step':0,'request':req,'target':v,'evidence':{'source':'test'}}
        actions=[{'trace':{'status':'complete','events':[{'sample_id':7,'operation':'act'}]}}]
        good={'valid':True,'replay_verified':True,'task_return':.2,'suffix_seed':1,'continuation_source':'policy','actions':actions}
        cfg={'deadline_unix':1e20,'sampling_seed':1,'initial_trainable_sha256':'fixed',
            'branch':{'nodes_per_episode':1,'candidates':4,'min_margin':.0001},
            'collection_optimization':{'continuation':'policy','policy_draws':0,'harvest_positive_suffixes':True,'stream_positive_suffixes':True}}
        factual={'seed':1,'version':1110,'calls':[{'request':req,'response':response_for(cs[0].value)}]};saved=[]
        def commit(report,rows):saved[:]=copy.deepcopy(rows)
        with (patch('grounded_collection.select_failures',return_value=[{'index':0}]),
              patch('grounded_collection.make_candidates',return_value=cs),
              patch('policy_continuation.make_continuation',return_value=SimpleNamespace(records=[record])),
              patch('grounded_collection.replay_fork',side_effect=[good,InterruptedError('budget')])):
            with self.assertRaises(InterruptedError):collect_teacher_corrections(SimpleNamespace(version=1110),
                SimpleNamespace(spec=SimpleNamespace(id='a')),factual,cfg,None,commit)
        self.assertEqual(len(saved),1)
        self.assertEqual(saved[0]['supervision_kind'],'verified-positive-demonstration')
        self.assertFalse(saved[0]['evidence']['individual_call_causal_effect_verified'])

    def test_demonstrations_are_positive_observations_not_optimal_root_labels(self):
        from model_demonstrations import positive_rows
        req=request();target={'op':'tool','name':'click','args':{'x':15,'y':15}}
        records=[{'sample_id':7,'step':0,'request':req,'target':target,'evidence':{}}]
        factual={'version':1110,'initial':{'reading':{'state':'playing','metric_valid':True,'value':0}},
            'outcome':.22,'steps':[{'trace':{'status':'complete','events':[{'sample_id':7,'operation':'act'}]},
                'action':{'tool':'click'},'after':{'last_action':{'tool':'click','ok':True}}}],
            'calls':[{'step':0,'response':response_for(target,7)}]}
        game=SimpleNamespace(spec=SimpleNamespace(id='a',scoring={'reference':1,'floor':0,'direction':'maximize'}))
        cfg={'initial_trainable_sha256':'fixed','sampling_seed':10}
        rows,report=positive_rows(records,factual,game,cfg,1001)
        self.assertEqual(len(rows),1);self.assertFalse(report['paired_root_improvement_claimed'])
        self.assertFalse(rows[0]['evidence']['prefix_verified'])
        self.assertTrue(rows[0]['evidence']['factual_observed'])
        self.assertEqual(rows[0]['supervision_kind'],'verified-positive-demonstration')
        factual['outcome']=.02
        self.assertEqual(positive_rows(records,factual,game,cfg,1001)[0],[])

    def test_independent_validation_seeds_and_requested_roles_are_preserved(self):
        from model_demonstrations import validation_schedule
        cfg={'train_games':['a','b','c'],'branch_validation_seeds':[3001,3002],
             'validation_demonstration_games':['c','a'],'validation_demonstration_phases':['observe','delegate']}
        self.assertEqual(list(validation_schedule(cfg)),[('c',3201,'observe'),('a',3001,'delegate'),('c',3202,'observe'),('a',3002,'delegate')])

    def test_curriculum_can_start_with_observation_or_executable_delegation(self):
        from tool_curriculum import ToolCurriculum
        c=ToolCurriculum('delegate');r=c.prepare(request())
        self.assertEqual(r['response_schema']['oneOf'][0]['properties']['agent']['enum'],['skill'])
        c.observe_choice({'op':'call','agent':'skill'});self.assertEqual(c.phase,'observe')
        c.observe_choice({'op':'tool','name':'scene_snapshot'});self.assertEqual(c.phase,'probe')


if __name__=='__main__':unittest.main()
