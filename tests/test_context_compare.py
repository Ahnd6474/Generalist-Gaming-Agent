import copy,sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'kaggle'))
from context_compare import comparison_plan,matched_results


class ContextComparisonTest(unittest.TestCase):
    def config(self):
        return {'fix_features':{'memory':True,'results':False,'feedback':False},
            'comparison_games':['tower','memory'],'comparison_seeds':[1905001,1905002],
            'diagnostic_seeds':[1775001,1775002],'comparison_sampling_seed':1910000,
            'base_config':{'eval_games':['tower','memory'],'eval_seconds':60,'eval_seconds_by_game':{'tower':120}}}

    def test_plan_pairs_rng_and_budget_and_counterbalances_order(self):
        plan=comparison_plan(self.config())
        self.assertEqual(len(plan),8)
        for i in range(0,len(plan),2):
            a,b=plan[i:i+2]
            self.assertEqual({a['condition'],b['condition']},{'baseline','freshness'})
            for key in ('game','seed','seconds','sampling_seed'):self.assertEqual(a[key],b[key])
        self.assertEqual([plan[i]['condition'] for i in (0,2,4,6)],['baseline','freshness','freshness','baseline'])
        self.assertEqual(plan[0]['seconds'],120);self.assertEqual(plan[4]['seconds'],60)

    def test_reused_diagnostic_seeds_are_rejected(self):
        cfg=self.config();cfg['comparison_seeds']=[1775001]
        with self.assertRaises(ValueError):comparison_plan(cfg)

    def test_paired_delta_keeps_missing_scores_missing_and_rejects_rng_mismatch(self):
        old={'game':'tower','seed':1,'condition':'baseline','policy_version':712,
            'sampling_seed':22,'seconds':120,'raw_score':None,'normalized_score':0,
            'started':False,'non_skip_steps':0,'latency_mean_s':.5,'latency_p95_s':.8}
        new={**copy.deepcopy(old),'condition':'freshness','raw_score':0,'started':True,'non_skip_steps':3}
        pair=matched_results([old,new])[0]
        self.assertIsNone(pair['delta']['raw_score']);self.assertEqual(pair['delta']['started'],1)
        self.assertEqual(pair['delta']['non_skip_steps'],3)
        new['sampling_seed']=23
        with self.assertRaises(ValueError):matched_results([old,new])


if __name__=='__main__':unittest.main()
