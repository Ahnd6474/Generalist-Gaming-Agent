"""Pause timing/segmentation tests; not a user-data audit stage."""
import json
from pathlib import Path
import tempfile
import unittest

from human_play.paths import ROOT
from human_play.pause import PlayClock,patch_pause_source
from human_play.recording import convert_plays
from human_play.tests import test_recording as recording_tests


class PauseTests(unittest.TestCase):
    def test_paused_time_never_consumes_the_active_limit(self):
        c=PlayClock(0)
        self.assertTrue(c.set_paused(True,3))
        self.assertFalse(c.set_paused(True,8))
        self.assertEqual(c.elapsed(100),3)
        self.assertEqual(c.paused_seconds(100),97)
        self.assertTrue(c.set_paused(False,100));self.assertEqual(c.segment,1)
        self.assertEqual(c.elapsed(105),8)
        c.stop(105);self.assertEqual(c.elapsed(500),8)
        self.assertFalse(c.set_paused(True,501))

    def test_stop_while_paused_keeps_remaining_time_frozen(self):
        c=PlayClock(10);c.set_paused(True,12);c.stop(30)
        self.assertEqual(c.elapsed(100),2);self.assertEqual(c.paused_seconds(100),18)

    def test_pause_probe_is_read_only_and_does_not_patch_unrecognized_assets(self):
        source="window.__ggaGeneralRead=()=>({value:G.score});"
        patched=patch_pause_source('general_tower_v2',source)
        self.assertIn('__humanPauseSource=()=>(Boolean(G.paused))',patched)
        self.assertIn(source,patched)
        self.assertEqual(patch_pause_source('unknown',source),source)
        self.assertEqual(patch_pause_source('general_tower_v2','unknown source'),'unknown source')

    def test_pause_and_resume_controls_stay_out_of_play_targets(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'.tools') as temp:
            root=Path(temp);raw=recording_tests.HumanRecordingTests().fixture(root)
            events=[{'event_id':0,'kind':'keydown','keys':['ArrowLeft'],'buttons':[],'view_seq':0,
                'input_seq':1,'active_elapsed_s':0.,'active_segment':0,'performance_ms':0},
                {'event_id':1,'kind':'keydown','keys':['ArrowLeft','Space'],'buttons':[],'view_seq':0,
                'input_seq':2,'active_elapsed_s':.2,'active_segment':0,'performance_ms':200},
                {'event_id':2,'kind':'pause_state','paused':True,'trigger_input_seq':2,'view_seq':0,
                'active_elapsed_s':.2,'active_segment':0,'performance_ms':201},
                {'event_id':3,'kind':'pause_state','paused':False,'view_seq':0,
                'active_elapsed_s':.2,'active_segment':1,'performance_ms':20000},
                {'event_id':4,'kind':'keyup','keys':[],'buttons':[],'view_seq':0,
                'input_seq':4,'active_elapsed_s':.3,'active_segment':1,'performance_ms':20100}]
            path=raw/'events.jsonl';original=''.join(json.dumps(e)+'\n' for e in events);path.write_text(original,encoding='utf-8')
            result=convert_plays([raw],root/'converted')
            rows=[json.loads(s) for s in (root/'converted/train.jsonl').read_text(encoding='utf-8').splitlines()]
            self.assertEqual(len(rows),2);self.assertEqual(result['pause_control_events'],3)
            self.assertEqual(rows[0]['target']['args']['steps'][0]['duration_ms'],200)
            self.assertEqual(path.read_text(encoding='utf-8'),original)


if __name__=='__main__':unittest.main()
