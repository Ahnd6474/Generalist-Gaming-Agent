import copy,unittest
from types import SimpleNamespace
from human_play.paths import configure_runtime
configure_runtime()
from level_replay import initial,plan,observe,VERSION
from synchronous_ppo import all_game_cases


def config():
    games=[str(i) for i in range(37)]
    return dict(train_games=games,train_seed=1000,sampling_seed=2000,train_seconds=60,
        episodes_per_game=2,sequential_eval_seed=9000,eval_seeds=[9001],
        level_replay=dict(version=VERSION,fresh_probability=.2,staleness_mix=.2,
            initial_levels={g:[10,11,12] for g in games}))


class ReplayTests(unittest.TestCase):
    def test_all37_fresh_first_pass_and_seed_only_replay(self):
        cfg=config();state=initial(cfg);cases=plan(all_game_cases(cfg,0),cfg,state,0)
        self.assertEqual(len(cases),74)
        self.assertTrue(all(c['level_source']=='fresh' for c in cases[:37]))
        self.assertGreater(sum(c['level_source']=='replay' for c in cases),0)
        self.assertEqual(cases,plan(all_game_cases(cfg,0),cfg,state,0))
        self.assertTrue(all('actions' not in c and 'records' not in c for c in cases))
        for part in [cases[:37],cases[37:]]:self.assertEqual({c['game'] for c in part},set(cfg['train_games']))

    def test_eval_seeds_rejected(self):
        cfg=config();cfg['level_replay']['initial_levels']['0'].append(9001)
        with self.assertRaises(ValueError):initial(cfg)

    def test_priority_uses_value_error_not_high_score_and_is_next_round_only(self):
        cfg=config();state=initial(cfg);old=copy.deepcopy(state)
        rows=[dict(game='0',episode='a',eligible=True,mc_return=.6,raw_task_value_old=.2,
            sample=SimpleNamespace(old_values={'mlp':.2}))]
        new,report=observe(state,rows,[dict(game='0',label='a',seed=1000,raw_score=999)],0)
        self.assertEqual(state,old);self.assertEqual(report['levels_updated'],1)
        self.assertAlmostEqual(new['games']['0']['1000']['priority'],.4)
        self.assertFalse(report['old_actions_reused'])

    def test_interrupted_collection_restores_same_plan_and_never_partial_game_update(self):
        import tempfile
        from human_play.paths import ROOT
        from synchronous_ppo import SequentialLoop
        from tests.test_synchronous_ppo import records
        cfg=config();cfg.update(training_rounds=1,sequential_contract={'test':1},
            sequential_eval_cases=[{'game':'0','seed':9000,'seconds':1}],require_all_game_gradients=True,
            collection_max_attempts=1)
        with tempfile.TemporaryDirectory(dir=ROOT/'.tools') as tmp:
            budget=[1];updates=[];seen=[]
            def collect(case,label):
                seen.append(dict(case));budget[0]-=1
                rs=records(case['game'],label,count=1)
                if case['game']=='0':rs[0]['eligible']=False
                return rs,{**case,'status':'complete','label':label}
            kw=dict(identity=lambda:{'policy':1},collect=collect,update=lambda rs:updates.append(rs),
                evaluate=lambda c,l:{**c,'status':'complete'},checkpoint=lambda l,s:l)
            loop=SequentialLoop(cfg,tmp,may_start=lambda sec:budget[0]>0,**kw)
            state=loop.run();saved=copy.deepcopy(state['planned_cases'])
            self.assertEqual(state['status'],'paused');self.assertFalse(updates)
            loop=SequentialLoop(cfg,tmp,may_start=lambda sec:True,**kw)
            state=loop.run()
            self.assertEqual(saved,state['planned_cases']);self.assertEqual(len(seen),74)
            self.assertEqual(state['status'],'paused');self.assertIn('0',state['missing_gradient_games'])
            self.assertFalse(updates)


if __name__=='__main__':unittest.main()
