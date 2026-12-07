import sys
from pathlib import Path
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from index_miniwob import coordinate_candidate,action_candidate

class CoordinateTests(unittest.TestCase):
    def test_right_click_and_single_key_are_explicit_candidates(self):
        action,_=action_candidate({'action':'right_click','coordinate':[500,500]},480,630)
        self.assertEqual(action,{'tool':'click','params':{'x':240,'y':315,'button':'right'}})
        action,_=action_candidate({'action':'key','keys':['backspace']},480,630)
        self.assertEqual(action,{'tool':'press_key','params':{'key':'backspace'}})
        self.assertIsNone(action_candidate({'action':'key','keys':['ctrl','v']},480,630)[0])
    def test_center_uses_actual_dimensions(self):
        a,_=coordinate_candidate({'action':'left_click','coordinate':[500,500]},480,630)
        self.assertEqual(a,{'tool':'click','params':{'x':240,'y':315}})
    def test_edges_stay_inside_viewport(self):
        a,_=coordinate_candidate({'action':'mouse_move','coordinate':[1000,1000]},480,630)
        self.assertEqual(a['params'],{'x':479,'y':629})
    def test_bad_coordinates_and_unmapped_actions_are_not_fabricated(self):
        for xy in ([1001,0],[-1,0],[float('nan'),0],[True,0],['500',0],[]):
            self.assertIsNone(coordinate_candidate({'action':'left_click','coordinate':xy},480,630)[0])
        self.assertIsNone(coordinate_candidate({'action':'key','text':'CTRL+A'},480,630)[0])

if __name__=='__main__':unittest.main()
