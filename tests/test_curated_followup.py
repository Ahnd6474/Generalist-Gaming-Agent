import copy
import json
from pathlib import Path
import tempfile
import unittest

from human_play.paths import ROOT,configure_runtime
configure_runtime()
from scripts.prepare_opponent_aux import measured_target
from scripts.continue_curated_followup import choose,parse_followup
from curated_followup_cycle import load_opponent
from human_sft_data import sha


def report():
    games=[f'game{i}' for i in range(38)]
    before=[{'game':g,'seed':s,'status':'complete','raw_score':1,'normalized_score':.1,
        'started':True,'valid_action_steps':1} for g in games for s in [1,2]]
    return {'schema':'gga-paired-sft-evaluation-v1','official_kaggle_score':False,
        'condition':{'eval_seeds':[1,2]},'games':[{'game':g} for g in games],
        'before':before,'after':copy.deepcopy(before),'before_weights_sha256':'base','after_weights_sha256':'trained'}


class CuratedFollowupTests(unittest.TestCase):
    def test_startup_check_does_not_allow_ppo(self):
        from curated_followup_cycle import run
        with self.assertRaisesRegex(ValueError,'PPO is held'):run({'ppo_enabled':True,'_startup_check':True},Path('.'))

    def test_persisted_logs_keep_input_and_gpu_status_distinct_from_model_loading(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'.tools') as tmp:
            path=Path(tmp)/'log'
            r={'arm':'before-human','game':'general_pong_v1','seed':1}
            path.write_text(json.dumps([{'time':1,'data':'ALLOCATED_GPU RTX PRO 6000\nCURATED_INPUT_VERIFIED {}\nCURATED_STARTUP_CHECK_OK 4961 157\nGROUNDED_REAL_GAME '+json.dumps(r)+'\n'}]))
            result=parse_followup(path)
            self.assertTrue(result['input_verified']);self.assertTrue(result['worker_startup_passed'])
            self.assertEqual(result['allocated_gpu'],'RTX PRO 6000');self.assertEqual(result['before_completed'],1)
            self.assertFalse(result.get('model_loaded',False))
    def test_incomplete_actual_evaluation_cannot_select_or_launch(self):
        r=report();r['after'].pop()
        with self.assertRaisesRegex(ValueError,'must finish'):choose(r)

    def test_start_success_is_prioritized_over_large_score_on_other_games(self):
        r=report();r['after'][0]['started']=False
        for row in r['after']:row.update(raw_score=999,normalized_score=.9)
        self.assertEqual(choose(r)['selected']['trainable_sha256'],'base')

    def test_missing_score_is_not_imputed_as_zero(self):
        r=report();r['before'][0]['raw_score']=None;r['after'][1]['raw_score']=None
        result=choose(r)
        self.assertEqual(result['common_valid_cases'],74)
        self.assertFalse(result['missing_scores_are_zero'])

    def test_opponent_future_motion_is_prediction_not_key_input(self):
        current={'opponent_box':[20,40,30,80]};future={'opponent_box':[20,30,30,70]}
        self.assertEqual(measured_target(current,future,.2)['direction'],'up')
        self.assertEqual(measured_target(current,current,.2)['direction'],'hold')
        with self.assertRaises(ValueError):measured_target(current,future,0)

    def test_opponent_loader_rejects_future_frame_in_model_input(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'.tools') as tmp:
            root=Path(tmp);row={'messages':[{'content':[{'type':'image','path':'images/0000003.jpg'}]}],
                'human_observed_input':False,'native_event_verified':False,'ppo_eligible':False,'opponent_observation':True,
                'supervision':{'future_results_in_prompt':False,'input_frames':[1,2],'future_label_frame':3}}
            (root/'train.jsonl').write_text(json.dumps(row)+'\n')
            spec={'schema':'gga-opponent-visual-sft-v1','rows':1,'files_sha256':{'train.jsonl':sha(root/'train.jsonl')}}
            (root/'manifest.json').write_text(json.dumps(spec))
            with self.assertRaisesRegex(ValueError,'provenance'):load_opponent(root,sha(root/'manifest.json'))

    def test_focused_evaluation_is_counted_separately_from_the_38_games(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'.tools') as tmp:
            path=Path(tmp)/'log'
            values=[]
            for arm in ['before-human','after-human','before-focused','after-focused']:
                r={'arm':arm,'game':'general_pong_v1','seed':1}
                values.append('data: '+json.dumps({'data':'GROUNDED_REAL_GAME '+json.dumps(r)+'\n','time':1}))
            path.write_text('\n'.join(values));result=parse_followup(path)
            self.assertEqual(result['before_completed'],1);self.assertEqual(result['after_completed'],1)
            self.assertEqual(result['focus_before_completed'],1);self.assertEqual(result['focus_after_completed'],1)


if __name__=='__main__':unittest.main()
