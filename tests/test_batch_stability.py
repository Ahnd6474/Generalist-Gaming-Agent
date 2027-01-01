import copy,unittest
import torch
from human_play.paths import configure_runtime
configure_runtime()
from batch_stability import GradientProbe,profile


class BatchTests(unittest.TestCase):
    def test_exact_full_gradient_statistics_and_no_gradient_modification(self):
        p=torch.nn.Parameter(torch.zeros(2));p.grad=torch.zeros(2)
        rows=[{'game':g,'seed':i,'episode':f'{g}-{i}','weight':.25,'advantage':1.}
              for g in ['a','b'] for i in [1,2]]
        probe=GradientProbe([p],rows,1)
        for row,gradient in zip(rows,[[1.,0.],[3.,0.],[0.,2.],[0.,4.]]):
            probe.begin(row);p.grad.add_(torch.tensor(gradient)*row['weight'])
        before=p.grad.clone();report=probe.finish()
        self.assertTrue(torch.equal(before,p.grad))
        self.assertAlmostEqual(report['macro_gradient_squared_norm'],3.25)
        self.assertAlmostEqual(report['estimated_macro_gradient_variance'],.5)
        self.assertAlmostEqual(report['noise_corrected_signal_squared'],2.75)
        self.assertGreater(report['disjoint_seed_half_gradient_cosine'],.7)
        self.assertFalse(report['stable_batch_size_established'])

    def test_repeated_seed_and_long_calls_do_not_create_independent_samples(self):
        p=torch.nn.Parameter(torch.zeros(2));p.grad=torch.zeros(2)
        rows=[{'game':'a','seed':1,'episode':f'ep{i//10}','weight':.05,'advantage':-1.} for i in range(20)]
        probe=GradientProbe([p],rows)
        for row in rows:probe.begin(row);p.grad.add_(.05)
        report=probe.finish();self.assertEqual(report['missing_independent_seed_replicates'],['a'])
        self.assertIsNone(report['gradient_snr']);self.assertFalse(report['candidate_sizes'])
        stats=profile(rows)['by_game']['a']
        self.assertAlmostEqual(stats['weighted_call_ess'],20)
        self.assertAlmostEqual(stats['weighted_episode_ess'],2)
        self.assertAlmostEqual(stats['weighted_seed_ess'],1)

    def test_probe_preserves_real_ppo_update_and_does_not_add_forwards(self):
        from tests.test_call_critic_ppo import OptimizerTests
        from clipped_call_ppo import update
        def run(enabled):
            torch.manual_seed(123);policy,source,cfg=OptimizerTests().policy();rows=[];calls=[]
            for i in range(4):
                r=copy.deepcopy(source[0]);r.update(game='a' if i<2 else 'b',seed=i%2,episode=str(i),weight=.25)
                r['sample'].id=i;rows.append(r)
            old=policy.log_distribution
            def forward(*args,**kwargs):calls.append(1);return old(*args,**kwargs)
            policy.log_distribution=forward
            cfg.update(execution_mode='all_game_rounds',train_games=['a','b'],require_all_game_gradients=True,
                effective_batches_per_epoch=1,batch_diagnostics=enabled)
            result=update(policy,rows,cfg)
            return policy.model.weight.detach().clone(),len(calls),result
        original,n,report=run(False);probed,m,new=run(True)
        self.assertTrue(torch.allclose(original,probed,atol=1e-7));self.assertEqual(n,m)
        self.assertEqual(new['optimizer_steps'],1)
        self.assertEqual(new['steps'][0]['batch_diagnostic']['profile']['games'],2)


if __name__=='__main__':unittest.main()
