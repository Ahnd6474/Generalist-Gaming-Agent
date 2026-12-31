import copy
import json
import unittest

from human_play.paths import configure_runtime
configure_runtime()
from observation_recall import Archive,decorate
from human_play.repair_curriculum import transform
from human_repair_cycle import balanced_batch
from sft_loss import field_name


class RecallTests(unittest.TestCase):
    def test_recall_only_returns_selected_past_public_frames(self):
        a=Archive(3)
        for i in range(4):a.observe(i,float(i),bytes([i]))
        self.assertEqual([r['frame'] for r in a.available(3)],[1,2])
        for ids in [[0],[3],[4],[1,1],[]]:
            with self.assertRaises(ValueError):a.recall(ids,3)
        r=a.recall([2],3)
        self.assertFalse(r['input_executed']);self.assertFalse(r['semantic_matching_performed'])
        self.assertEqual(a.selected,[2]);self.assertNotIn('cards',r)

    def test_episode_archive_and_selection_do_not_cross_instances(self):
        a=Archive();a.observe(1,1,b'image');b=Archive()
        self.assertEqual(b.available(2),[])
        with self.assertRaises(ValueError):b.recall([1],2)

    def test_same_decorator_preserves_current_image_and_labels_recalled_images(self):
        req={'messages':[{'role':'system','content':'contract'}, {'role':'user','content':[
            {'type':'text','text':json.dumps({'frame':8,'memory':{}})}, {'type':'image_url','image_url':{'url':'data:image/jpeg;base64,current'}}]}]}
        original=copy.deepcopy(req)
        out=decorate(req,[{'frame':2,'elapsed_s':1.}], [{'frame':2,'elapsed_s':1.,'image':b'old'}])
        self.assertEqual(req,original)
        self.assertEqual(out['messages'][1]['content'][1],req['messages'][1]['content'][1])
        self.assertIn('not the current screen',out['messages'][1]['content'][-2]['text'])
        self.assertEqual(json.loads(out['messages'][1]['content'][0]['text'])['recalled_public_frames'],[{'frame':2,'elapsed_s':1.}])


class CurriculumTests(unittest.TestCase):
    def test_same_game_schedule_despite_different_source_pool_lengths(self):
        import random
        n=[{'game':g} for g in ['a','b','c'] for _ in range(2)]
        h=[{'game':g} for g in ['a','b'] for _ in range(11)]
        for step in range(25):
            a=balanced_batch(n,[],8,random.Random(901+step),focus_games=['a','b'])
            b=balanced_batch(n,h,8,random.Random(901+step),focus_games=['a','b'])
            self.assertEqual([r['game'] for r in a],[r['game'] for r in b])

    def test_mined_future_outcome_proof_is_not_in_actor_prompt(self):
        from human_play.paths import ROOT
        from human_repair_data import load,request
        root=ROOT/'human_play/sft/repair-curriculum-v5'
        if not root.exists():self.skipTest('generated private recording curriculum unavailable')
        rows,_=load(root)
        tower=[r for r in rows['train'] if r['game']=='general_tower_v2' and r['proof'].get('tower_chain_evidence')]
        self.assertTrue(tower)
        for row in tower:
            text=json.dumps(request(row,root)['messages'])
            self.assertNotIn('minimum_kill_points',text)
            self.assertNotIn('tower_chain_evidence',text)
        start=next(r for r in tower if r['proof'].get('manual_ui_review'))
        steps=start['target']['args']['steps']
        self.assertTrue(any(s.get('buttons')==['left'] for s in steps))
        self.assertEqual(steps[-1]['buttons'],[])
        self.assertFalse(start['ppo_eligible'])

    def test_image_coordinate_transform_preserves_press_release_and_hold(self):
        target={'op':'tool','name':'sequence','args':{'steps':[{'x':1440,'y':765,'keys':[],'buttons':['left'],'duration_ms':83},
            {'x':1440,'y':765,'keys':[],'buttons':[],'duration_ms':0}]}}
        t=transform(target,(2880,1530));self.assertEqual(t['args']['steps'][0]['x'],400)
        self.assertEqual(t['args']['steps'][0]['y'],450)
        self.assertEqual([s['buttons'] for s in t['args']['steps']],[['left'],[]])
        self.assertEqual([s['duration_ms'] for s in t['args']['steps']],[83,0])

    def test_balanced_control_and_human_arm_have_same_batch_size(self):
        import random
        n=[{'game':'a','source_weight':1},{'game':'b','source_weight':1}];h=[{'game':'a','source_weight':.5}]
        a=balanced_batch(n,[],8,random.Random(1),focus_games=['a']);b=balanced_batch(n,h,8,random.Random(1),focus_games=['a'])
        self.assertEqual(len(a),8);self.assertEqual(len(b),8)
        self.assertEqual([r['game'] for r in a],[r['game'] for r in b])
        self.assertEqual(sum(r['source_weight']==.5 for r in b),4)

    def test_recall_frame_selection_has_its_own_memory_loss(self):
        self.assertEqual(field_name(('args','frame_ids',0)),'memory')
        self.assertEqual(field_name(('args','steps',0,'x')),'coordinates')


if __name__=='__main__':unittest.main()
