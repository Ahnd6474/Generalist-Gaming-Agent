import json
import math
import unittest

from human_play.paths import ROOT,configure_runtime
configure_runtime()
from novel_skill_cycle import batch
from novel_skill_data import load,request
from sft_loss import field_name


class NovelSkillTests(unittest.TestCase):
    def test_retention_cycles_all_games_and_new_lessons_are_primary(self):
        native=[{'game':str(g),'id':str(g)} for g in range(37)]
        novel=[{'kind':k,'game':'new'} for k in ['select_region','use_prediction','direct_action']]
        seen=set()
        for step in range(13):
            rows=batch(native,novel,step,907)
            self.assertEqual(len(rows),8)
            self.assertEqual(sum(r['game']=='new' for r in rows),5)
            self.assertEqual(rows[0]['kind'],'select_region')
            self.assertEqual(rows[1]['kind'],'use_prediction')
            seen.update(r['game'] for r in rows if r['game']!='new')
        self.assertEqual(seen,{str(g) for g in range(37)})

    def test_region_selection_coordinates_have_coordinate_loss(self):
        self.assertEqual(field_name(('args','box',0)),'coordinates')
        self.assertEqual(field_name(('args','horizon_s')),'arguments')

    def test_generated_labels_have_honest_result_and_no_oracle_initial_input(self):
        root=ROOT/'.tools/novel-skill-sft-v1/curriculum'
        if not (root/'manifest.json').exists():self.skipTest('private snapshot dataset unavailable')
        data,manifest=load(root)
        self.assertEqual(len(data['train']),200)
        self.assertEqual(len(data['validation']),51)
        for split,rows in data.items():
            self.assertTrue(any(r['kind']=='direct_action' for r in rows))
            for r in rows:
                state=r['state'];proof=r['proof']
                self.assertNotIn('public_selected_region',state)
                self.assertNotIn('native_future_xy',state)
                self.assertNotIn('native_target_id',json.dumps(state))
                self.assertFalse(r['ppo_eligible'])
                self.assertFalse(proof['actual_play_success_claimed'])
                if r['kind']=='use_prediction':
                    result=state['returned_results'][0]['result']
                    xy=[r['target']['args'][k] for k in ['x','y']]
                    self.assertEqual(xy,result['xy'])
                    self.assertLess(math.dist(xy,proof['native_future_xy']),proof['labelled_radius']*.55)
                elif r['kind']=='direct_action':
                    xy=[r['target']['args'][k] for k in ['x','y']]
                    self.assertLess(math.dist(xy,proof['native_future_xy']),proof['labelled_radius']*.4)
                else:
                    self.assertGreater(proof['center_error'],proof['labelled_radius'])
                    req=request(r,root)
                    user=json.loads(req['messages'][1]['content'][0]['text'])
                    self.assertEqual(user['returned_results'],[])
                    self.assertNotIn('box',user)
                    self.assertNotIn('native_future_xy',user)


if __name__=='__main__':unittest.main()
