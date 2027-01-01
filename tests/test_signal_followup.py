import json,tempfile,unittest
import zipfile
from pathlib import Path
from unittest.mock import patch
from human_play.paths import ROOT
from scripts import prepare_signal_quality_ppo as prepare
from scripts import continue_signal_quality_ppo as followup
from scripts import run_critic_ppo as launch


def put(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(obj),encoding='utf8')


class FollowupTests(unittest.TestCase):
    def test_recovered_rounds_use_their_own_pre_action_capture_and_policy(self):
        from scripts.audit_signal_quality import load
        with tempfile.TemporaryDirectory(dir=ROOT/'.tools') as t:
            root=Path(t);(root/'output').mkdir()
            with zipfile.ZipFile(root/'output/training-audit.zip','w') as z:
                for i in [0,1]:
                    folder=f'round-{i}-0-game-1';aux=[float(i)]*12
                    z.writestr(folder+'/transitions.jsonl',json.dumps({'calls':[{'sample_id':1,
                        'value_capture':{'public_aux':aux,'role':0,'prefix_only':True,'future_response_in_features':False}}]}))
                    z.writestr(folder+'/call-value-credit.json',json.dumps({'calls':[{'sample_id':1,'episode':folder}]}))
            records=load(root,rounds=(0,1),policy_by_round={0:200420,1:210421})
            self.assertEqual([r['policy'] for r in records],[200420,210421])
            self.assertEqual([r['public_aux'][0] for r in records],[0.,1.])

    def test_focus_seed_replay_keeps_known_successes_without_old_action_sampling(self):
        status={'success_progress':[{'games':{'general_tower_v2':{'successful_seeds':[1,6,9,11]},
            'general_target_v1':{'successful_seeds':[21]}}}]}
        cases=prepare.focus_cases({'eval_seeds':[9000]},status,200420)
        self.assertEqual([c['seed'] for c in cases['general_tower_v2']],[1,6,9,11])
        self.assertTrue(all(set(c)=={'seed'} for rows in cases.values() for c in rows))
        with self.assertRaisesRegex(ValueError,'evaluation seed'):prepare.focus_cases({'eval_seeds':[21]},status,200420)

    def fixture(self,root,*,regression=False):
        original=root/'original';control=root/'control'
        before=[{'game':g,'seed':i,'policy_version':200420,'normalized_score':.2} for g in ['a','b','c','d'] for i in range(3)]
        after=[{**r,'policy_version':210422,'normalized_score':.1 if regression and r['game']=='a' else .3} for r in before]
        put(original/'output/sequential-state.json',{'checkpoint':'checkpoints/paused','baseline':before})
        put(original/'deployment.json',{'config':{'initial_cost_multipliers':{'a':.2}}})
        put(control/'output/comparison.json',{'before':before,'after':after})
        put(control/'output/sequential-state.json',{'status':'complete','identity':{'policy':210422},'checkpoint':'checkpoints/final','cost_multipliers':{'a':.21}})
        return original,control

    def test_model_selection_preserves_original_on_any_game_mean_regression(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'.tools') as t:
            original,control=self.fixture(Path(t),regression=True)
            with patch.object(prepare,'ORIGINAL',original),patch.object(prepare,'CONTROL',control):choice=prepare.choose()
            self.assertEqual(choice['policy'],200420)

    def test_latest_source_requires_complete_dominating_comparison(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'.tools') as t:
            original,control=self.fixture(Path(t))
            with patch.object(prepare,'ORIGINAL',original),patch.object(prepare,'CONTROL',control):choice=prepare.choose()
            self.assertEqual(choice['policy'],210422);self.assertEqual(len(choice['baseline']),12)

    def test_controller_waits_for_verified_retrieval_and_rejects_control_error(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'.tools') as t:
            control=Path(t);put(control/'latest-status.json',{'kernel_status':{'status':'RUNNING'}})
            with patch.object(followup,'CONTROL',control):
                self.assertFalse(followup.ready())
                put(control/'latest-status.json',{'kernel_status':{'status':'COMPLETE'}})
                put(control/'retrieval.json',{'download_errors':[{'file':'checkpoint'}]})
                with self.assertRaisesRegex(RuntimeError,'recovery has errors'):followup.ready()

    def test_pending_draft_cannot_launch(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'.tools') as t:
            root=Path(t);put(root/'deployment.json',{'control_evaluation_pending':True});put(root/'preflight.json',{})
            with patch.object(launch,'OUT',root):
                with self.assertRaisesRegex(ValueError,'pending-control'):launch.submit()


if __name__=='__main__':unittest.main()
