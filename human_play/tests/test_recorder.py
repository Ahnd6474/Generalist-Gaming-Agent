from pathlib import Path
import tempfile
import unittest

from human_play.record import ROOT,event_record,safe_folder


class HumanRecorderTests(unittest.TestCase):
    def frames(self):return [{'image':'images/0.jpg','sha256':'verified-image','game_frame':12}]

    def test_input_uses_an_existing_prior_image_and_never_claims_training_approval(self):
        row=event_record({'type':'keydown','key':'ArrowLeft','frame_seq':0,'capture_pending':False},self.frames())
        self.assertEqual(row['source_game_frame'],12)
        self.assertFalse(row['sft_approved']);self.assertFalse(row['replay_verified'])
        self.assertEqual(row['alignment'],'last-completed-frame')

    def test_future_image_references_and_unknown_events_are_rejected(self):
        for event in [{'type':'keydown','frame_seq':1},{'type':'keydown','frame_seq':-1},
                      {'type':'screenshot','frame_seq':0}]:
            with self.subTest(event=event),self.assertRaises(ValueError):event_record(event,self.frames())

    def test_capture_race_is_kept_explicit_and_not_silently_declared_aligned(self):
        row=event_record({'type':'mousedown','frame_seq':0,'capture_pending':True},self.frames())
        self.assertEqual(row['alignment'],'during-frame-capture')

    def test_recording_cannot_escape_workspace_or_reuse_a_session_folder(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'.tools') as temp:
            a=safe_folder(Path(temp),'general_tower_v2',1);b=safe_folder(Path(temp),'general_tower_v2',1)
            self.assertNotEqual(a,b)
            with self.assertRaises(ValueError):safe_folder(Path(temp),'../../escape',1)


if __name__=='__main__':unittest.main()
