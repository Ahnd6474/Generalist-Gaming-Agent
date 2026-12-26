"""Human-input authorization, causal timing/context and mixed sampling."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'kaggle'))
from human_sft_data import action_duration,choose_rows,load_human,sha
from human_sft_cycle import fixed_validation,training_schedule


class HumanMixedSFTTests(unittest.TestCase):
    def test_hover_does_not_shorten_a_real_key_hold_and_repeat_is_not_a_new_press(self):
        event={'kind':'keydown','keys':['w'],'buttons':[],'active_elapsed_s':1.,'active_segment':0}
        future=[{'kind':'pointermove','keys':['w'],'active_elapsed_s':1.02},
                {'kind':'keydown','keys':['w'],'repeat':True,'active_elapsed_s':1.1},
                {'kind':'keyup','keys':[],'active_elapsed_s':1.8}]
        duration,proof=action_duration(event,future)
        self.assertEqual(duration,800);self.assertTrue(proof['held_state_change_observed'])

    def test_pause_limits_a_hold_and_next_pause_segment_is_not_used_for_timing(self):
        event={'kind':'keydown','keys':['w'],'active_elapsed_s':1.,'active_segment':0}
        duration,_=action_duration(event,[{'kind':'pause_state','paused':True,'active_elapsed_s':1.2}])
        self.assertEqual(duration,200)
        duration,_=action_duration(event,[{'kind':'keyup','active_elapsed_s':20,'active_segment':1}])
        self.assertEqual(duration,1000)

    def test_drafts_cannot_enter_human_loader_without_explicit_authorization(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'.tools') as tmp:
            with self.assertRaisesRegex(ValueError,'authorization'):load_human(Path(tmp))

    def test_human_loader_keeps_verification_false_and_rejects_corrupt_files(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'.tools') as tmp:
            root=Path(tmp);row={'human_observed_input':True,'native_event_verified':False,'ppo_eligible':False,
                'supervision':{'future_results_in_prompt':False},'messages':[]}
            (root/'train.jsonl').write_text(json.dumps(row)+'\n',encoding='utf-8')
            spec={'schema':'gga-human-observed-sft-v1','rows':1,'files_sha256':{'train.jsonl':sha(root/'train.jsonl')}}
            (root/'manifest.json').write_text(json.dumps(spec),encoding='utf-8')
            loaded,_=load_human(root,allow_human_observed_inputs=True)
            self.assertIs(loaded[0]['native_event_verified'],False)
            (root/'train.jsonl').write_text('{}\n',encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'changed'):load_human(root,allow_human_observed_inputs=True)

    def test_sampling_is_bounded_by_game_and_situation_not_success(self):
        events={};rows=[]
        for game in ['a','b']:
            events[game]={}
            for i in range(100):
                events[game][i]={'kind':'keydown','repeat':i%2==1}
                rows.append({'id':f'{game}-{i}','game':game,'source_recording':game,'source_event':i,
                    'source_episode':game,'situation_id':f'{game}-{i//10}','active_elapsed_s':i})
        selected=choose_rows(rows,events,per_game=7,per_situation=2)
        self.assertEqual(len(selected),14)
        self.assertTrue(all(int(r['source_event'])%2==0 for r in selected))

    def test_schedule_visits_all_human_and_teacher_rows_without_changing_source_labels(self):
        batches=training_schedule([{}]*10,[{}]*3,4,74)
        self.assertEqual(sorted(i for b in batches for i in b),list(range(13)))
        self.assertEqual(batches,training_schedule([{}]*10,[{}]*3,4,74))

    def test_fixed_validation_is_deterministic_and_covers_every_available_game(self):
        rows=[{'id':str(i),'game':str(i%3)} for i in range(18)]
        result=fixed_validation(rows,2,19)
        self.assertEqual(len(result),6);self.assertEqual(result,fixed_validation(rows,2,19))
        self.assertEqual({r['game'] for r in result},{'0','1','2'})


if __name__=='__main__':unittest.main()
