import random,unittest
from types import SimpleNamespace
from human_play.paths import configure_runtime
configure_runtime()
from guarded_outcome_reward import validate,records_for_episode,advantages,update_dual,success_gate,VERSION
from quality_value import check_quality,QualityValueRuntime
from balanced_level_replay import select,initial,plan
from tests.test_outcome_cost_ppo import spec as old_spec,row,reading


def spec():return {**old_spec(),'version':VERSION,'start_failure':.18,'tower_damage_scale':.2}


class GuardedRewardTests(unittest.TestCase):
    def test_nonstart_cannot_beat_failed_started_play_even_at_max_cost(self):
        s=spec();validate(s)
        self.assertLess(-s['start_failure'],s['start_bonus']-.1-s['dual_max']*s['cost_cap'])
        with self.assertRaises(ValueError):validate({**s,'start_failure':.02})

    def test_shaped_baseline_is_synchronized_for_discounted_mc(self):
        samples=[SimpleNamespace(id=i,value_start={'point':i},old_values={'linear':.02,'mlp':v,'cost':0,'version':2}) for i,v in enumerate([.2,.3])]
        points=[{'elapsed_s':i*2,'reading':reading(v)} for i,v in enumerate([0,0,1])]
        cfg={'outcome_cost_reward':spec(),'gamma_per_second':.99,'potential_version':2,'cost_multipliers':{'g':.2}}
        rs,ledger=records_for_episode(samples,points,[row(0),row(1)],'g',{'reference':1,'direction':'maximize'},cfg,'ep')
        for r in advantages(rs,cfg):self.assertAlmostEqual(r['task_advantage'],r['mc_return']-.02)
        self.assertTrue(ledger['potential']['baseline_synchronized'])
        cfg['potential_version']=3
        with self.assertRaises(ValueError):records_for_episode(samples,points,[row(0),row(1)],'g',{'reference':1,'direction':'maximize'},cfg,'ep')

    def test_failure_penalty_is_not_legacy_value(self):
        samples=[SimpleNamespace(id=0,value_start={'point':0},old_values={'linear':0,'mlp':0,'cost':0})]
        points=[{'elapsed_s':i,'reading':reading(0,state='menu')} for i in range(2)]
        cfg={'outcome_cost_reward':spec(),'gamma_per_second':1.}
        rs,l=records_for_episode(samples,points,[row(0)],'g',{'reference':1,'direction':'maximize'},cfg,'ep')
        self.assertAlmostEqual(rs[0]['mc_return'],-.18);self.assertAlmostEqual(l['bounded_lifecycle']['reward'],-.18)

    def test_tower_waste_cannot_hide_behind_other_games(self):
        cfg={'outcome_cost_reward':spec(),'cost_multipliers':{'tower':.2,'other':.2}}
        rs=[{'game':g,'episode':g,'cost_return':v} for g,v in [('tower',.027),('other',0)]]
        report=update_dual(rs,cfg)
        self.assertGreater(report['next_by_game']['tower'],.2);self.assertLess(report['next_by_game']['other'],.2)

    def test_terminal_event_is_returned_to_last_executed_call(self):
        samples=[SimpleNamespace(id=i,value_start={'point':i},old_values={'linear':0,'mlp':0,'cost':0}) for i in range(2)]
        points=[{'elapsed_s':i,'reading':reading(v)} for i,v in enumerate([0,0,1])]
        rows=[row(0),row(1)];rows[1]['execution']={'ok':False,'error':'episode-ended-before-execution'}
        cfg={'outcome_cost_reward':spec(),'gamma_per_second':1.}
        rs,l=records_for_episode(samples,points,rows,'g',{'reference':1,'direction':'maximize'},cfg,'ep')
        self.assertEqual(rs[0]['task_immediate'],1.);self.assertEqual(rs[1]['task_immediate'],0.)
        self.assertEqual(l['terminal_credit_repairs'][0]['to'],0);self.assertFalse(rs[1]['eligible'])

    def test_success_gate_requires_distinct_seeds_not_duplicate_trials(self):
        cfg={'success_collection':{'minimum_per_round':{'g':2}}}
        metrics=[{'game':'g','seed':1,'training_progress':{'verified':True}}]*2
        self.assertFalse(success_gate(metrics,cfg)['passed'])
        self.assertTrue(success_gate(metrics+[{'game':'g','seed':2,'training_progress':{'verified':True}}],cfg)['passed'])

    def test_complete_all_game_buffer_updates_even_without_any_success(self):
        import tempfile
        from human_play.paths import ROOT
        from synchronous_ppo import SequentialLoop
        from tests.test_synchronous_ppo import config,records
        cfg=config();cfg.update(advantage_mode=VERSION,require_all_game_gradients=True,
            cost_multipliers={g:.2 for g in cfg['train_games']},
            success_collection={'minimum_per_round':{'tower':1,'target':1}})
        def collect(c,label):
            rs=records(c['game'],label,reward=-.1)
            for row in rs:row.update(shaped_return=-.1,task_value_old=0.,raw_task_value_old=0.,cost_return=0.,cost_value_old=0.)
            return rs,{**c,'status':'complete','training_progress':{'verified':False}}
        calls=[]
        with tempfile.TemporaryDirectory(dir=ROOT/'.tools') as tmp:
            loop=SequentialLoop(cfg,tmp,identity=lambda:{'policy':1},
                collect=collect,
                update=lambda rs:(calls.append(rs) or {'updated':True,'optimizer_steps':1}),evaluate=lambda c,l:{**c,'status':'complete'},
                checkpoint=lambda l,s:l,may_start=lambda seconds:True)
            state=loop.run()
            self.assertEqual(state['status'],'complete');self.assertTrue(calls)
            self.assertFalse(state['success_progress']['success_counts_block_updates'])
            self.assertFalse(state['success_progress']['games']['target']['successful_seeds'])


class QualityTests(unittest.TestCase):
    spec={'min_train_episodes':2,'min_validation_episodes':2,'min_validation_calls':2,'max_zero_mse_ratio':.9}
    def test_rejects_bad_critic_and_undersized_validation(self):
        self.assertFalse(check_quality([-.01]*4,[.03]*4,self.spec,train_episodes=2,validation_episodes=2)['allowed'])
        self.assertFalse(check_quality([.1]*4,[.1]*4,self.spec,train_episodes=2,validation_episodes=1)['allowed'])
        self.assertTrue(check_quality([.1]*4,[.1]*4,self.spec,train_episodes=2,validation_episodes=2)['allowed'])

    def test_mc_fallback_and_nonnegative_cost_are_applied_at_collection(self):
        from unittest.mock import patch
        v=QualityValueRuntime.__new__(QualityValueRuntime);v.version=3;v.collection_game='g';v.cfg={'outcome_cost_reward':spec()}
        v.quality={'g':{'linear':{'allowed':False},'mlp':{'allowed':True},'cost':{'allowed':True}}}
        with patch('call_value.ValueRuntime.predict',return_value={'linear':.4,'mlp':.2,'cost':-.01}):
            got=v.predict(None,None,None)
        self.assertEqual(got['linear'],0);self.assertEqual(got['cost'],0);self.assertEqual(got['mlp'],.2)
        self.assertEqual(got['version'],3);self.assertFalse(got['task_allowed'])

    def test_real_cpu_head_fit_uses_game_stratified_validation_and_raw_returns(self):
        import torch
        from call_value import make_head
        v=QualityValueRuntime.__new__(QualityValueRuntime);v.policy=SimpleNamespace(model=SimpleNamespace(device=torch.device('cpu')))
        v.cfg={'critic_quality':self.spec,'outcome_cost_reward':spec()};v.version=0;v.target_keys={'linear':'mc_return','mlp':'mc_return','cost':'cost_return'}
        v.heads={k:make_head(4,'linear' if k=='cost' else k) for k in ['linear','mlp','cost']}
        v.optimizers={k:torch.optim.AdamW(h.parameters(),lr=1e-4) for k,h in v.heads.items()};rs=[]
        for g,eps in [('a',20),('b',20),('small',2)]:
            for ep in range(eps):
                for i in range(2):rs.append({'game':g,'episode':f'{g}-{ep}-{i}','seed':ep,'mc_return':.02,'shaped_return':1000.,'cost_return':.001,
                    'sample':SimpleNamespace(value_feature=torch.ones(4),value_aux=[0.]*12,value_role=0)})
        report=v.fit(rs,epochs=1,seed=1)
        self.assertEqual(v.version,1);self.assertEqual(report['linear']['target'],'mc_return')
        self.assertFalse(v.quality['small']['linear']['allowed'])
        for g in ['a','b']:
            split=report['linear']['split_by_game'][g]
            self.assertGreaterEqual(len(split['validation']),2);self.assertFalse(set(split['train'])&set(split['validation']))
        self.assertLess(report['linear']['macro_mse_before'],.01)


class RankedReplayTests(unittest.TestCase):
    def test_large_unseen_pool_cannot_dilute_seen_or_success_quota(self):
        levels={str(i):{'priority':0.,'visits':0,'last_round':-1,'success':False} for i in range(1000)}
        levels['good']={'priority':.001,'visits':1,'last_round':0,'success':True}
        levels['bad']={'priority':.02,'visits':1,'last_round':0,'success':False}
        # Seed keys must be integers; use two keys outside the unseen range.
        levels['1001']=levels.pop('good');levels['1002']=levels.pop('bad')
        s={'mixture':{'success':.5,'seen':.3,'unseen':.2},'staleness_mix':.2}
        _,_,p=select(levels,s,random.Random(1),1)
        self.assertAlmostEqual(sum(p[str(i)] for i in range(1000)),.2)
        self.assertGreaterEqual(p['1001'],.5);self.assertAlmostEqual(p['1001']+p['1002'],.8)

    def test_first_pass_fresh_and_fixed_focus_trials_keep_all_cases(self):
        from tests.test_level_replay import config
        from synchronous_ppo import all_game_cases
        cfg=config();cfg['level_replay'].update(version='ranked-seen-success-replay-v2',mixture={'success':.5,'seen':.3,'unseen':.2},seed_evidence=[])
        cfg['success_collection']={'extra_episodes_per_game':{'0':3},'seed':10000,'sampling_seed':20000}
        cases=plan(all_game_cases(cfg,0),cfg,initial(cfg),0)
        self.assertEqual(len(cases),77);self.assertTrue(all(c['level_source']=='fresh' for c in cases[:37]))
        self.assertTrue(all(c['all_trials_retained'] for c in cases[-3:]))


if __name__=='__main__':unittest.main()
