import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from human_play.paths import ROOT,configure_runtime
configure_runtime()
from novel_long_cycle import restore_training_state,verify_reuse
from novel_skill_data import sha


class LongContinuationTests(unittest.TestCase):
    def test_optimizer_moments_and_rng_resume_match_uninterrupted_updates(self):
        import torch
        torch.manual_seed(710)
        original=torch.nn.Linear(3,2);optimizer=torch.optim.AdamW(original.parameters(),lr=1e-3)
        def step(model,opt):
            x=torch.rand(5,3);y=torch.rand(5,2);opt.zero_grad();loss=(model(x)-y).square().mean();loss.backward();opt.step()
        for _ in range(3):step(original,optimizer)
        weights=copy.deepcopy(original.state_dict())
        saved={'version':55,'optimizer':copy.deepcopy(optimizer.state_dict()),'baselines':{'a':2},
            'rng':torch.get_rng_state(),'cuda_rng':[]}
        for _ in range(4):step(original,optimizer)
        expected=copy.deepcopy(original.state_dict())
        resumed=torch.nn.Linear(3,2);resumed.load_state_dict(weights)
        policy=SimpleNamespace(version=55,optimizer=torch.optim.AdamW(resumed.parameters(),lr=.01),baselines={})
        with tempfile.TemporaryDirectory(dir=ROOT/'.tools') as folder:
            torch.save(saved,Path(folder)/'learner.pt')
            audit=restore_training_state(policy,folder)
        self.assertEqual(audit['optimizer_steps'],[3]);self.assertEqual(policy.baselines,{'a':2})
        for _ in range(4):step(resumed,policy.optimizer)
        for name,value in resumed.state_dict().items():self.assertTrue(torch.equal(value,expected[name]))

    def test_reuse_rejects_changed_harness_and_evaluation_conditions(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'.tools') as folder:
            root=Path(folder);controller=root/'controller';controller.mkdir();(controller/'actor.py').write_text('frozen')
            cfg={'initial_policy':200300,'initial_trainable_sha256':'digest','baseline_reuse':str(root),
                'sequential_eval_games':['g'],'repair_eval_seeds':[9]}
            rows=[{'game':'g','seed':9,'policy_version':200300,'status':'complete','action_ownership':{'automatic_game_actions':0}}]
            for n,v in {'config.json':cfg,'games.json':rows,'validation.json':{'rows':[{'id':'v'}]},
                        'status.json':{'status':'complete','policy':200300}}.items():(root/n).write_text(json.dumps(v))
            spec={'policy':200300,'policy_sha256':'digest','harness_sha256':{'actor.py':sha(controller/'actor.py')},
                'files_sha256':{n:sha(root/n) for n in ['config.json','games.json','validation.json','status.json']}}
            (root/'reuse.json').write_text(json.dumps(spec))
            verify_reuse(cfg,[{'id':'v'}],controller)
            with self.assertRaisesRegex(ValueError,'conditions changed'):verify_reuse({**cfg,'max_pixels':99},[{'id':'v'}],controller)
            with self.assertRaisesRegex(ValueError,'validation rows changed'):verify_reuse(cfg,[{'id':'other'}],controller)
            (controller/'actor.py').write_text('changed')
            with self.assertRaisesRegex(ValueError,'harness changed'):verify_reuse(cfg,[{'id':'v'}],controller)


if __name__=='__main__':unittest.main()
