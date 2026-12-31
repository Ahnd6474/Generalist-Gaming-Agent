import copy
import json
import unittest
from pathlib import Path
import tempfile
import numpy as np
from PIL import Image
from human_play.curate_learning import decide,covered_key,terminal_recovery,target_contains
from human_play.paths import ROOT


def row(event='pointerdown'):
    return {'source_recording':'one','source_episode':'ep','source_event':3,'game':'general_target_v1',
        'supervision':{'raw_event_kind':event,'timing':{'terminal_state_persists':False}},
        'messages':[{'content':[{'type':'text','text':json.dumps({'held':{'keys':[],'buttons':[]},
            'game':{'controls':'Space jumps. Enter continues after death or a completed level.'}})}]}],
        'target':{'name':'sequence','args':{'steps':[{'keys':[],'buttons':['left'],'x':30,'y':40,'duration_ms':50}]}}}


class HumanCurationTests(unittest.TestCase):
    def test_focus_loss_is_not_a_gameplay_teacher(self):
        self.assertEqual(decide(row('blur'),{},set()),('exclude','window_focus_event'))

    def test_covered_release_is_recording_scoped(self):
        r=row();covered={covered_key(r,3)}
        self.assertEqual(decide(r,{},covered)[0],'exclude')
        other=copy.deepcopy(r);other['source_recording']='other'
        self.assertEqual(decide(other,{'visible_target':True},covered)[0],'train')

    def test_censored_hold_and_unknown_failure_stay_review_not_negative(self):
        r=row();r['supervision']['timing']['terminal_state_persists']=True
        self.assertEqual(decide(r,{},set())[0],'review')
        self.assertEqual(decide(row(),{'near_failure':True,'visible_target':True},set())[0],'review')

    def test_empty_release_and_real_held_release_have_different_disposition(self):
        r=row('keyup');r['target']['args']['steps']=[{'keys':[],'buttons':[],'duration_ms':0}]
        self.assertEqual(decide(r,{},set())[0],'exclude')
        state=json.loads(r['messages'][0]['content'][0]['text']);state['held']['keys']=['Space']
        r['messages'][0]['content'][0]['text']=json.dumps(state)
        self.assertEqual(decide(r,{},set())[1],'observed_release_from_held_state')

    def test_target_click_requires_geometry_and_duplicates_are_not_retaught(self):
        self.assertEqual(decide(row(),{'visible_target':True},set())[0],'train')
        self.assertEqual(decide(row(),{'visible_target':False},set())[0],'review')
        self.assertEqual(decide(row(),{'visible_target':True,'repeated':True},set())[0],'exclude')

    def test_documented_jump_is_not_misread_as_restart(self):
        r=row('keydown');r['target']['args']['steps']=[{'keys':['Space'],'buttons':[],'duration_ms':50}]
        self.assertFalse(terminal_recovery(r,[]))
        r['target']['args']['steps'][0]['keys']=['Enter']
        self.assertTrue(terminal_recovery(r,[]))

    def test_click_without_isolated_effect_is_reviewed(self):
        r=row();r['game']='general_memory_v1'
        self.assertEqual(decide(r,{'isolated':False,'visible_change':True},set())[0],'review')
        self.assertEqual(decide(r,{'isolated':True,'visible_change':False},set())[0],'review')
        self.assertEqual(decide(r,{'isolated':True,'visible_change':True},set())[0],'train')

    def test_visible_ring_geometry_is_serializable_and_does_not_accept_far_click(self):
        y,x=np.indices((200,200));distance=(x-100)**2+(y-100)**2
        pixels=np.full((200,200,3),240,dtype=np.uint8)
        pixels[(distance>=18**2)&(distance<=24**2)]=[255,50,50]
        with tempfile.TemporaryDirectory(dir=ROOT/'.tools') as tmp:
            path=Path(tmp)/'synthetic-target.png';Image.fromarray(pixels).save(path)
            matched,boxes=target_contains(path,(100,100))
            self.assertTrue(matched);json.dumps(boxes)
            self.assertFalse(target_contains(path,(170,170))[0])


if __name__=='__main__': unittest.main()
