import copy
from pathlib import Path
import sys
import unittest

ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'kaggle'),str(ROOT)]
from branch_rollout import factual_replay_config,verify_fingerprint,ReplayMismatch
from collection_efficiency import screened_comparisons
from branch_credit import Candidate


class ReplayBudgetRepairTests(unittest.TestCase):
    def test_reused85second_episode_reconstructs_without_changing_new105second_config(self):
        cfg={'branch':{'train_seconds':105,'step_frames':4}}
        old={'initial':{'frame':0,'info':{'remaining_s':85.,'fps':20,'grid_frames':4}}}
        actual=factual_replay_config(cfg,old)
        self.assertEqual(actual['branch']['train_seconds'],85)
        self.assertEqual(cfg['branch']['train_seconds'],105)
        fresh=copy.deepcopy(old);fresh['initial']['info']['remaining_s']=105
        self.assertEqual(factual_replay_config(cfg,fresh)['branch']['train_seconds'],105)

    def test_bad_timing_and_changed_pixels_still_fail_closed(self):
        cfg={'branch':{'train_seconds':105,'step_frames':4}}
        for info in [{'remaining_s':float('nan')},{'remaining_s':85,'grid_frames':5},{'remaining_s':-1}]:
            with self.subTest(info=info),self.assertRaises(ValueError):factual_replay_config(cfg,{'initial':{'info':info}})
        with self.assertRaises(ReplayMismatch):verify_fingerprint({'pixels':'changed'},{'pixels':'recorded'},'reset')

    def test_invalid_baseline_stops_before_wasting_other_model_suffixes(self):
        cs=[Candidate({'a':i},'factual' if i==0 else 'forced') for i in range(6)];calls=[]
        def execute(candidate,rep):
            calls.append((candidate.key,rep));return {'valid':False,'replay_verified':False},[]
        outcomes,_,stats=screened_comparisons(cs,execute,margin=.001,screen=False,abort_invalid_baseline=True)
        self.assertEqual(len(calls),2);self.assertTrue(stats['aborted_invalid_baseline'])
        self.assertTrue(all(not outcomes[c.key] for c in cs[1:]))

    def test_known_empty_library_is_not_a_candidate_or_reused_corrective_label(self):
        import json
        from tests.test_model_tool_branches import request
        from model_candidates import useful_schema,information_free
        from correction_data import correction_row
        from branch_reuse import checked_rows
        req=request();part=req['messages'][0]['content'][0]
        state=json.loads(part['text']);state['interaction_state']={'option_count':0};part['text']=json.dumps(state)
        schema=useful_schema(req,'reflect')
        self.assertFalse(any(b['properties']['name']['enum']==['skill_library'] for b in schema['oneOf']))
        self.assertTrue(information_free(req,{'op':'tool','name':'skill_library','args':{}}))
        row=correction_row(req,{'op':'tool','name':'skill_library','args':{}},'a',1001,kind='root-correction',
            evidence={'prefix_verified':True,'paired_gains':[.2,.2],'continuation_source':'policy','continuation_weights_sha256':'fixed'})
        cfg={'train_games':['a'],'branch_train_seeds':[1001],'branch_validation_seeds':[2001],
             'initial_trainable_sha256':'fixed','branch':{'min_margin':.0001},
             'collection_optimization':{'continuation':'policy','exclude_information_free_queries':True}}
        self.assertEqual(checked_rows([row],cfg,'train'),[])


if __name__=='__main__':unittest.main()
