import copy,sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'kaggle'))
from score_estimation import GAMES,estimate_public_score

def reports(base_values,our_values):
    result=[]
    for model,values in [('gemma4-31b-starter-v4',base_values),('qwen3-vl-4b-policy1110',our_values)]:
        result.append({'model':model,'completed':True,'official_score':False,'minutes':10,
            'seeds_per_game':1,'seed_salt':'public-test','results':[
                {'game_id':game,'seed':100+i,'score':value,'normalized_score':value,'status':'ok'}
                for i,(game,value) in enumerate(zip(sorted(GAMES),values))]})
    return result

class ScoreEstimationTests(unittest.TestCase):
    def test_known_delta_and_ratio_and_range_are_scenarios(self):
        a,b=reports([.05,.1,.15,.1],[.1,.2,.3,.2]);saved=copy.deepcopy((a,b))
        r=estimate_public_score(a,b)
        self.assertAlmostEqual(r['scenarios']['unchanged_other12'],.118)
        self.assertAlmostEqual(r['scenarios']['same_additive_delta_on_other12'],.193)
        self.assertAlmostEqual(r['scenarios']['same_ratio_on_other12'],.186)
        self.assertIsNone(r['confidence_interval']);self.assertEqual((a,b),saved)
    def test_zero_baseline_does_not_divide_or_fabricate_ratio(self):
        r=estimate_public_score(*reports([0]*4,[.1]*4))
        self.assertNotIn('same_ratio_on_other12',r['scenarios'])
        self.assertAlmostEqual(r['scenarios']['unchanged_other12'],.118)
    def test_inconsistent_anchor_blocks_additive_prediction(self):
        r=estimate_public_score(*reports([1]*4,[0]*4))
        self.assertFalse(r['anchor_consistent_with_local_subset'])
        self.assertFalse(r['estimate_usable'])
        self.assertFalse(r['scenarios']);self.assertIsNone(r['scenario_range'])
    def test_partial_or_different_seeds_are_rejected(self):
        a,b=reports([.1]*4,[.1]*4);b['completed']=False
        with self.assertRaises(ValueError):estimate_public_score(a,b)
        b['completed']=True;b['results'][0]['seed']+=1
        with self.assertRaises(ValueError):estimate_public_score(a,b)
    def test_missing_reader_is_not_zero(self):
        a,b=reports([0]*4,[0]*4);a['results'][0]['score']=None
        with self.assertRaisesRegex(ValueError,'missing reader'):estimate_public_score(a,b)
    def test_clipping_never_erases_observed_subset_contribution(self):
        a,b=reports([.3]*4,[0,.01,.01,.01]);r=estimate_public_score(a,b)
        self.assertTrue(r['anchor_consistent_with_local_subset'])
        self.assertTrue(all(v>=sum(x['normalized_score'] for x in b['results'])/16 for v in r['scenarios'].values()))
    def test_reader_loss_blocks_forecast_despite_retained_nonzero_score(self):
        a,b=reports([.05,.1,.15,.1],[.1,.2,.3,.2])
        a['results'][2]['render_stats']={'reader_lost':{'at_s':159.2,'reason':'unsupported world layout'},
            'state_s':{'unavailable':440.6}}
        r=estimate_public_score(a,b)
        self.assertFalse(r['estimate_usable']);self.assertEqual(r['scenarios'],{})
        self.assertIsNone(r['scenario_range']);self.assertEqual(len(r['measurement_issues']),1)
        self.assertAlmostEqual(r['provisional_retained_score_scenarios']['unchanged_other12'],.118)

if __name__=='__main__':unittest.main()
