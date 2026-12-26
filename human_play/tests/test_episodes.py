"""Episode/temporal supervision boundaries, independent of real user recordings."""
import json
from pathlib import Path
import tempfile
import unittest

from human_play.episodes import build_index,describe_screen,source_signature,trajectory_chunks
from human_play.paths import ROOT
from human_play.recording import convert_plays
from human_play.tests import test_recording as fixtures


def frames(n=10):
    return [{'seq':i,'elapsed_wall_s':i,'active_elapsed_s':i,'active_segment':0,
             'image_size':[100,80],'capture_after':{'viewport':{'width':100,'height':80}}} for i in range(n)]


class EpisodeTests(unittest.TestCase):
    def test_terminal_restart_splits_and_initial_menu_is_not_an_extra_episode(self):
        obs=[{'frame_seq':0,'phase':'menu'},{'frame_seq':1,'phase':'play'},
             {'frame_seq':4,'phase':'result_success'}, {'frame_seq':6,'phase':'play'}]
        result=build_index({'id':'s','game':'unknown'},frames(),[],obs)
        self.assertEqual([(e['start_frame'],e['end_frame']) for e in result['episodes']],[(0,5),(6,9)])
        self.assertEqual(result['episodes'][0]['outcome'],'result_success')
        self.assertEqual(result['episodes'][1]['outcome'],'unknown')
        self.assertEqual(result['boundaries'][0]['uncertainty_frames'],[4,6])
        self.assertEqual(result['boundaries'][0]['confidence'],'provisional')

    def test_pause_and_unknown_do_not_split_a_run(self):
        fs=frames();fs[5]['active_segment']=1
        obs=[{'frame_seq':0,'phase':'play'},{'frame_seq':3,'phase':'paused'},
             {'frame_seq':4,'phase':'unknown'},{'frame_seq':5,'phase':'play'}]
        result=build_index({'id':'s','game':'unknown'},fs,[],obs)
        self.assertEqual(len(result['episodes']),1)
        self.assertGreater(len(result['situations']),1)

    def test_visible_counter_reset_is_provisional_not_a_claim_of_success(self):
        obs=[{'frame_seq':0,'phase':'play','counters':{'moves':20}},
             {'frame_seq':5,'phase':'play','counters':{'moves':2}}]
        result=build_index({'id':'s','game':'general_memory_v1'},frames(),[],obs)
        self.assertEqual(len(result['episodes']),2)
        self.assertTrue(all(e['outcome']=='unknown' for e in result['episodes']))

    def test_visible_restart_control_grounds_boundary_in_its_actual_input(self):
        obs=[{'frame_seq':0,'phase':'play'},
             {'frame_seq':4,'phase':'result_success','texts':[{'text':'Play Again','score':1,'box':[10,10,40,40]}]},
             {'frame_seq':8,'phase':'play'}]
        events=[{'event_id':12,'kind':'pointerdown','pointer':[20,20],'view_seq':6}]
        result=build_index({'id':'s','game':'general_memory_v1'},frames(),events,obs)
        self.assertEqual(result['episodes'][1]['start_frame'],6)
        self.assertEqual(result['boundaries'][0]['event_id'],12)

    def test_low_confidence_ocr_does_not_invent_win(self):
        self.assertEqual(describe_screen('unknown',[{'text':'You Win!','score':.2}])['phase'],'unknown')
        self.assertEqual(describe_screen('unknown',[{'text':'TIME UP','score':1}])['phase'],'result_end')

    def test_no_observations_is_explicitly_unknown_and_covers_every_frame(self):
        result=build_index({'id':'s','game':'unknown'},frames(),[],[])
        self.assertEqual(len(result['episodes']),1)
        self.assertTrue(all(s['phase']=='unknown' for s in result['situations']))
        self.assertEqual(sum(s['end_frame']-s['start_frame']+1 for s in result['situations']),10)

    def test_real_restart_click_is_not_duplicated_by_a_coarse_reset(self):
        obs=[{'frame_seq':0,'phase':'play','counters':{'moves':20}},
             {'frame_seq':8,'phase':'play','counters':{'moves':1}}]
        events=[{'event_id':12,'kind':'ui_action','trusted':True,'target_ui':{'text':'Restart'},'view_seq':6}]
        result=build_index({'id':'s','game':'general_memory_v1'},frames(),events,obs)
        self.assertEqual(len(result['episodes']),2)
        self.assertEqual(result['episodes'][1]['start_frame'],6)
        self.assertEqual(result['boundaries'][0]['confidence'],'supported')

    def test_uncertain_boundary_frames_never_form_multi_step_history(self):
        rows=[{'id':str(i),'game':'g','source_recording':'r','source_episode':'e','situation_id':'s',
            'source_event':i,'episode_boundary_uncertain':True,'messages':[{'role':'user','content':'visible'}],
            'target':{'op':'skip'}} for i in range(3)]
        self.assertEqual([len(c['source_events']) for c in trajectory_chunks(rows)],[1,1,1])

    def test_blinking_terminal_ocr_is_not_a_restart_without_required_key(self):
        obs=[{'frame_seq':0,'phase':'play'},{'frame_seq':2,'phase':'result_failure'},
             {'frame_seq':3,'phase':'play'},{'frame_seq':4,'phase':'result_failure'},
             {'frame_seq':7,'phase':'play'}]
        result=build_index({'id':'s','game':'independent_pixel_hop_v1'},frames(),[],obs)
        self.assertEqual(len(result['episodes']),1)
        result=build_index({'id':'s','game':'independent_pixel_hop_v1'},frames(),[
            {'event_id':7,'view_seq':5,'kind':'keydown','key':'Enter','repeat':False}],obs)
        self.assertEqual(len(result['episodes']),2)
        self.assertEqual(result['episodes'][1]['start_frame'],5)

    def test_converter_writes_trajectory_views_without_future_result_in_prompts(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'.tools') as tmp:
            root=Path(tmp);raw=fixtures.HumanRecordingTests().fixture(root)
            before=source_signature(raw);result=convert_plays([raw],root/'out',make_zip=False,annotations=root/'none')
            rows=[json.loads(x) for x in (root/'out/train.jsonl').read_text(encoding='utf-8').splitlines()]
            chunks=[json.loads(x) for x in (root/'out/trajectory-chunks.jsonl').read_text(encoding='utf-8').splitlines()]
            self.assertEqual(result['episode_count'],1);self.assertEqual(source_signature(raw),before)
            self.assertEqual(rows[0]['source_episode'],'session1:ep0000')
            self.assertEqual(len(chunks[0]['messages']),8)
            self.assertNotIn('outcome_evidence_frame',json.dumps(chunks[0]['messages']))
            self.assertEqual(chunks[0]['source_events'],[0,1,2,3])

    def test_chunks_cannot_cross_episode_situation_or_pause_segment(self):
        rows=[]
        for i,(ep,sit,segment) in enumerate([('a','a0',0),('a','a0',0),('a','a1',0),('b','b0',0),('b','b0',1)]):
            rows.append({'id':str(i),'game':'g','source_recording':'r','source_episode':ep,
                'situation_id':sit,'active_segment':segment,'source_event':i,'active_elapsed_s':i,
                'messages':[{'role':'user','content':'visible-'+str(i)}],'target':{'op':'skip'}})
        chunks=list(trajectory_chunks(rows))
        self.assertEqual([c['source_events'] for c in chunks],[[0,1],[2],[3],[4]])
        self.assertNotIn('visible-2',json.dumps(chunks[0]['messages']))


if __name__=='__main__':unittest.main()
