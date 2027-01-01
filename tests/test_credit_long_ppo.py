import copy,json,tempfile,unittest
from pathlib import Path
from human_play.paths import ROOT,configure_runtime
configure_runtime()
from sequential_ppo_cycle import evaluation_cases
from synchronous_ppo import SequentialLoop
from tests.test_synchronous_ppo import config


class ContinuationTests(unittest.TestCase):
    def panel(self):
        return {'sequential_eval_games':['target','tower','memory','asteroid'],
            'sequential_eval_seed':101,'sequential_eval_sampling_seed':500,
            'repair_eval_seeds':[101,102,103],'eval_seeds':[101,102,103,201,202,203],
            'eval_seconds':60,'eval_seconds_by_game':{'tower':120}}

    def test_append_holdouts_preserves_every_original_sampling_seed(self):
        cfg=self.panel();old=evaluation_cases(cfg)
        cfg['evaluation_seed_groups']=[{'name':'existing','seeds':[101,102,103],'sampling_seed':500},
                                      {'name':'new','seeds':[201,202,203],'sampling_seed':1500}]
        new=evaluation_cases(cfg)
        self.assertEqual(old,new[:12]);self.assertEqual(len(new),24)
        self.assertEqual(len({(c['game'],c['seed']) for c in new}),24)
        self.assertTrue(all(c['eval_group']=='new' for c in new[12:]))
        self.assertEqual([r['sampling_seed'] for r in new[3:6]],[503,504,505])
        cfg['evaluation_seed_groups'][1]['seeds']=[101]
        with self.assertRaisesRegex(ValueError,'overlapping'):evaluation_cases(cfg)

    def test_new_holdout_must_be_excluded_from_training(self):
        cfg=self.panel();cfg['evaluation_seed_groups']=[{'name':'new','seeds':[999],'sampling_seed':100}]
        with self.assertRaisesRegex(ValueError,'exclusions'):evaluation_cases(cfg)

    def test_warm_bank_preserves_visits_success_and_priority_without_aliasing(self):
        cfg=config();bank={'version':'fixture','games':{'target':{'123':{'visits':7,'success':True,'priority':.4,'last_round':-1}}}}
        cfg.update(level_replay={'version':'fixture'},initial_level_replay_state=copy.deepcopy(bank))
        with tempfile.TemporaryDirectory(dir=ROOT/'.tools') as t:
            loop=SequentialLoop(cfg,t,identity=lambda:{'policy':230601},collect=None,update=None,evaluate=None,
                                checkpoint=None,may_start=lambda seconds:True)
            self.assertEqual(loop.state['level_replay_state'],bank)
            loop.state['level_replay_state']['games']['target']['123']['visits']=8
            self.assertEqual(cfg['initial_level_replay_state']['games']['target']['123']['visits'],7)

    def test_account_handoff_rejects_paused_or_incomplete_game_update(self):
        from scripts.continue_credit_long_ppo import verify_complete
        with tempfile.TemporaryDirectory(dir=ROOT/'.tools') as t:
            root=Path(t);(root/'output').mkdir()
            (root/'retrieval.json').write_text(json.dumps({'download_errors':[]}))
            state={'status':'paused','round':2,'optimizer_steps':2,'identity':{'policy':230603}}
            p=root/'output/sequential-state.json';p.write_text(json.dumps(state))
            with self.assertRaisesRegex(ValueError,'recovery incomplete'):verify_complete(root,2,230603)
            state.update(status='complete',round_reports=[{'coverage':{'one_game':{'eligible_calls':7}}}])
            p.write_text(json.dumps(state))
            with self.assertRaisesRegex(ValueError,'omitted game'):verify_complete(root,2,230603)


if __name__=='__main__':unittest.main()
