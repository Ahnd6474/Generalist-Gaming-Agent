from types import SimpleNamespace
import unittest
import numpy as np
from human_play.game_units import candidate_windows, control_window, split_candidates
from human_play.game_evidence import DigitBank, target_at


def event(i,kind,t,buttons=(),keys=()):
    return {'event_id':i,'kind':kind,'t':t,'keys':list(keys),'buttons':list(buttons),'button':0,
        'pointer':[10,20],'viewport':{'width':100,'height':100},'active_segment':0,'trusted':True}


def recording(events,game='general_memory_v1'):
    frame={'seq':0,'t':0.,'end_t':.05,'image_size':[200,200],'capture_after':{'viewport':{'width':100,'height':100}}}
    return SimpleNamespace(id='one',meta={'game':game},events=events,before=lambda t:frame,
        episode=lambda f:{'id':'one:ep0','start_s':0.,'end_s':10.},frames=[frame|{'t':10.}])


class GameUnitTests(unittest.TestCase):
    def test_element_focus_blur_keeps_actual_down_and_up_not_blur_release(self):
        rec=recording([event(1,'pointerdown',1,['left']),event(2,'blur',1.001),event(3,'pointerup',1.1)])
        unit,error=list(candidate_windows(rec))[0]
        self.assertIsNone(error)
        self.assertEqual(unit['ambiguous_immediate_blur_ids'],[2])
        self.assertEqual(unit['target']['args']['steps'][0]['buttons'],['left'])
        self.assertEqual(unit['target']['args']['steps'][0]['duration_ms'],100)
        self.assertEqual(unit['target']['args']['steps'][-1]['buttons'],[])

    def test_real_or_unresolved_focus_loss_and_missing_release_are_not_repaired(self):
        rec=recording([event(1,'pointerdown',1,['left']),event(2,'blur',1.04),event(3,'pointerup',1.1)])
        self.assertIn('focus',list(candidate_windows(rec))[0][1])
        rec=recording([event(1,'pointerdown',1,['left'])])
        self.assertIn('pointerup',list(candidate_windows(rec))[0][1])

    def test_closed_loop_prefix_does_not_invent_release_at_its_end(self):
        rec=recording([event(1,'keydown',.5,keys=['ArrowRight']),event(2,'keyup',2.)],'off_line')
        unit=control_window(rec,.75,1.5)
        self.assertFalse(unit['closed'])
        self.assertEqual(unit['target']['args']['steps'][-1]['keys'],['ArrowRight'])
        unit=control_window(rec,1.5,2.25)
        self.assertTrue(unit['closed'])
        self.assertEqual(unit['target']['args']['steps'][0]['keys'],['ArrowRight'])
        self.assertEqual(unit['target']['args']['steps'][-1]['keys'],[])

    def test_whole_attempt_holdout_and_temporal_purge_are_distinct(self):
        rec=SimpleNamespace(id='one',episodes=[{'id':'a','start_s':0},{'id':'b','start_s':50}])
        rows=[{'source_episode':ep,'start_s':t,'outcome_end_s':t+1} for ep,t in [('a',5),('a',10),('b',55),('b',60)]]
        p=split_candidates('g',rows,rec)
        self.assertIn('whole-attempt',p['method']);self.assertEqual([r['split'] for r in rows],['train','train','validation','validation'])
        rows=[{'source_episode':'a','start_s':t,'outcome_end_s':t+1} for t in [1,10,20,30,40,60,80]]
        p=split_candidates('g',rows,rec)
        self.assertGreaterEqual(p['validation_actions_start_s']-p['train_outcomes_end_by_s'],12)
        self.assertFalse(p['independent_recording'])

    def test_target_color_geometry_handles_purple_and_ignores_blank(self):
        a=np.zeros((300,300,3),dtype=np.int16)+220
        a[180:200,100:120]=[170,50,210]
        self.assertTrue(target_at(a,[110,190]));self.assertFalse(target_at(a,[220,190]))

    def test_unreadable_numeric_field_does_not_turn_into_zero(self):
        bank=DigitBank.__new__(DigitBank);bank.examples={}
        self.assertIsNone(bank.read_glyphs('score',[]))
        self.assertIsNone(bank.read_glyphs('score',[np.ones((20,10),dtype=bool)]))


if __name__=='__main__':unittest.main()
