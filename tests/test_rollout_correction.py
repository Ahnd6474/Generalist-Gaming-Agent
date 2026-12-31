import unittest
import torch

from human_play.paths import configure_runtime
configure_runtime()
from clipped_call_ppo import corrected_surrogate, prepare_rollout_correction, update
from pipeline_policy import surrogate
from tests import test_call_critic_ppo as fixtures


class RolloutCorrectionTests(unittest.TestCase):
    def test_equal_behavior_and_proximal_reduce_exactly_to_existing_ppo(self):
        old=torch.tensor([-.4,-1.2]);current=old+torch.tensor([.2,-.2])
        for advantage in [-1.,1.]:
            actual=corrected_surrogate(current,old,advantage,.3,.1,torch.ones(2))
            self.assertTrue(torch.equal(actual,surrogate(current,old,advantage,.3,.1)))

    def test_unclipped_product_is_current_over_actual_behavior(self):
        behavior=torch.tensor([-.9,-1.1]);proximal=behavior+torch.tensor([-.5,.2])
        current=proximal+.01
        correction=(proximal-behavior).exp()
        actual=corrected_surrogate(current,proximal,1.,.25,.1,correction)
        expected=(-.25*(current-behavior).exp()).sum()
        self.assertTrue(torch.allclose(actual,expected))

    def test_correction_is_bounded_and_does_not_overwrite_recorded_probabilities(self):
        p,rows,cfg=fixtures.OptimizerTests().policy();sample=rows[0]['sample']
        sample.old_logps-=5.;original=sample.old_logps.clone()
        cfg['rollout_correction_max_weight']=2.
        prepared,report=prepare_rollout_correction(p,rows,cfg)
        proximal,weight=prepared[id(sample)]
        self.assertTrue(torch.equal(sample.old_logps,original))
        self.assertTrue(torch.equal(weight,torch.tensor([2.])))
        self.assertEqual(report['importance_weight_clip_fraction'],1.)
        self.assertTrue(torch.equal(proximal,p.anchor.distribution(sample)[0,:1]))

    def test_real_gradient_with_backend_gap_preserves_sampler_data_and_uses_proximal_clip(self):
        p,rows,cfg=fixtures.OptimizerTests().policy();sample=rows[0]['sample'];sample.old_logps-=.503
        original=sample.old_logps.clone();before=p.model.weight.detach().clone()
        cfg.update(rollout_correction='decoupled_token_is',rollout_correction_max_weight=2.)
        result=update(p,rows,cfg,max_steps=1)
        self.assertEqual(result['optimizer_steps'],1)
        self.assertFalse(torch.equal(p.model.weight,before))
        self.assertTrue(torch.equal(sample.old_logps,original))
        self.assertEqual(result['steps'][0]['clip_fraction'],0.)
        self.assertEqual(result['rollout_correction'],'decoupled_token_is')

    def test_zero_advantage_does_not_trigger_an_extra_old_forward(self):
        p,rows,cfg=fixtures.OptimizerTests().policy();rows[0]['advantage']=0.
        p.anchor.distribution=lambda *args,**kwargs: self.fail('zero signal should not require old scoring')
        prepared,report=prepare_rollout_correction(p,rows,cfg)
        self.assertFalse(prepared);self.assertEqual(report['scored_calls'],0)

    def test_nonfinite_behavior_probabilities_are_still_rejected(self):
        p,rows,cfg=fixtures.OptimizerTests().policy();rows[0]['sample'].old_logps.fill_(float('nan'))
        with self.assertRaises(FloatingPointError):prepare_rollout_correction(p,rows,cfg)


if __name__=='__main__':unittest.main()
