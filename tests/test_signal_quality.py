import copy,unittest
from human_play.paths import configure_runtime
configure_runtime()
from signal_quality import DEFAULT,prepare,advance,fit_public_baseline,public_predictions


def rows(seeds=6,value=.2):
    return [{'game':'g','seed':seed,'episode':f'ep-{seed}','policy':1,'eligible':True,
        'public_aux':[.5,.5]+[0.]*10,'public_role':0,'mc_return':value,
        'shaped_return':value-.07,'potential':.7,'raw_task_value_old':0.,'task_value_old':-.07,
        'cost_return':0.,'cost_value_old':0.} for seed in range(seeds) for _ in range(12)]


def cfg():return {'signal_quality':dict(DEFAULT),'cost_multipliers':{'g':.2},'outcome_cost_reward':{'potential_alpha':.1}}


class SignalTests(unittest.TestCase):
    def test_public_history_accumulates_seed_evidence_without_actor_replay(self):
        first=rows(2)
        for i,r in enumerate(first):r['sample_id']=i
        c=cfg();actor,_=prepare(first,c);state=advance(actor,c)
        self.assertFalse(state['baseline']['quality']['g']['allowed'])
        second=copy.deepcopy(first)
        for i,r in enumerate(second):r.update(seed=r['seed']+2,episode='new-'+r['episode'],policy=2,sample_id=i)
        c['signal_quality_state']=state;current,_=prepare(second,c);new=advance(current,c)
        self.assertEqual(len(current),len(second));self.assertEqual(len(new['history']),48)
        self.assertTrue(new['baseline']['quality']['g']['allowed'])
        self.assertTrue(new['history_is_value_regression_only'])
    def test_low_cost_post_update_probe_measures_actual_movement(self):
        from tests.test_call_critic_ppo import OptimizerTests
        from clipped_call_ppo import update
        policy,rs,c=OptimizerTests().policy();rs[0].update(game='g')
        c.update(signal_quality=dict(DEFAULT),sequential_eval_games=['g'])
        result=update(policy,rs,c);movement=result['steps'][0]['update_movement']
        self.assertGreater(movement['relative_lora_l2_change'],0)
        self.assertEqual(len(movement['post_update_probes']),1)
        self.assertGreater(movement['post_update_probes'][0]['mean_abs_logp_change'],0)

    def test_frozen_scale_caps_amplification_and_does_not_center_failures(self):
        c=cfg();c['signal_quality_state']={'version':3,'scales':{'g':.001}}
        rs=rows(value=-.1);original=copy.deepcopy(rs);state=copy.deepcopy(c)
        actor,report=prepare(rs,c)
        self.assertTrue(all(abs(r['advantage']+.4)<1e-7 for r in actor))
        self.assertEqual(report['backbone_forwards_added'],0);self.assertEqual(rs,original);self.assertEqual(c,state)
        zero,_=prepare(rows(value=0.),c);self.assertTrue(all(abs(r['advantage'])<1e-7 for r in zero))

    def test_next_scale_is_separate_state_and_game_mass_is_equal(self):
        c=cfg();c['signal_quality_state']={'version':0,'scales':{'g':1.}}
        actor,_=prepare(rows(),c);new=advance(actor,c)
        self.assertEqual(c['signal_quality_state']['version'],0);self.assertEqual(new['version'],1)
        self.assertAlmostEqual(new['scales']['g'],.9);self.assertAlmostEqual(sum(r['weight'] for r in actor),1.)

    def test_baseline_validation_clusters_repeated_seed_and_accepts_predictable_data(self):
        model=fit_public_baseline(rows(),DEFAULT,policies=[1])
        self.assertTrue(model['quality']['g']['allowed'])
        repeated=rows(1)*20;bad=fit_public_baseline(repeated,DEFAULT,policies=[1])
        self.assertFalse(bad['quality']['g']['allowed']);self.assertEqual(bad['quality']['g']['validation_seeds'],1)

    def test_fitted_actor_episode_is_rejected_and_future_policy_is_allowed(self):
        rs=rows();model=fit_public_baseline(rs,DEFAULT,policies=[1]);state={'baseline':model}
        with self.assertRaisesRegex(ValueError,'fitted on this actor episode'):public_predictions(rs,state,DEFAULT)
        future=copy.deepcopy(rs)
        for r in future:r['policy']=2
        pred,source=public_predictions(future,state,DEFAULT)
        self.assertTrue(all(x>0 for x in pred));self.assertEqual(set(source),{'historical-public-ridge'})

    def test_features_ignore_future_outcomes_and_neural_baseline_has_precedence(self):
        from signal_quality import features
        rs=rows();changed=copy.deepcopy(rs)
        for r in changed:r.update(mc_return=999.,future_hits=999,chosen_action='unavailable')
        self.assertTrue((features(rs,['g'])==features(changed,['g'])).all())
        c=cfg()
        for r in rs:r.update(critic_task_allowed=True,raw_task_value_old=.15)
        actor,report=prepare(rs,c)
        self.assertTrue(all(abs(r['task_advantage']-.05)<1e-7 for r in actor))
        self.assertEqual(report['baseline_sources'],{'frozen-neural-value':len(rs)})


if __name__=='__main__':unittest.main()
