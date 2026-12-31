import copy
from pathlib import Path
import tempfile
import unittest
from human_play.paths import configure_runtime,RUNTIME,ROOT
configure_runtime()
import sys
sys.path.insert(0,str(RUNTIME))
from realtime_resume import restore_rng,training_schedule


class ResumeTests(unittest.TestCase):
    def test_restored_optimizer_and_rng_match_uninterrupted_sft(self):
        import torch
        from tests.test_game_pipeline import PipelineTest
        from pipeline_policy import stream_update
        torch.set_num_threads(2)
        def setup():
            p,ctx,rows,cfg=PipelineTest().toy();p.version=1110
            for r in rows:r['sample'].old_logps=None
            return p,ctx,rows,cfg
        def step(p,ctx,rows,cfg):
            batch=copy.deepcopy(rows[:2])
            for r in batch:
                r['sample'].version=p.version
                r['sample'].inputs['x']+=torch.randn_like(r['sample'].inputs['x'])*.01
            stream_update(p,ctx,batch,cfg,supervised=True)
        full,ctx,rows,cfg=setup()
        for _ in range(84):step(full,ctx,rows,cfg)
        expected=copy.deepcopy(full.model.state_dict())
        partial,ctx,rows,cfg=setup()
        for _ in range(75):step(partial,ctx,rows,cfg)
        self.assertEqual(partial.version,1185)
        with tempfile.TemporaryDirectory(dir=ROOT/'.tools') as tmp:
            state={'optimizer':partial.optimizer.state_dict(),'version':partial.version,'baselines':{},
                'rng':torch.get_rng_state(),'cuda_rng':[]}
            torch.save(state,Path(tmp)/'learner.pt')
            resumed,ctx,rows,cfg=setup();resumed.model.load_state_dict(partial.model.state_dict())
            resumed.optimizer.load_state_dict(state['optimizer']);resumed.version=state['version']
            restore_rng(resumed,{'initial_checkpoint':tmp})
            for _ in range(9):step(resumed,ctx,rows,cfg)
            self.assertEqual(resumed.version,1194)
            for name,value in resumed.model.state_dict().items():self.assertTrue(torch.equal(value,expected[name]),name)

    def test_schedule_keeps_last_nine_batches_and_detects_weight_changes(self):
        records=[({'id':str(i)},Path('.'),'demo',1.) for i in range(671)]
        cfg={'human_sft_epochs':1,'sampling_seed':3429000,'minibatch_calls_per_rank':8}
        schedule,digest=training_schedule(records,cfg)
        self.assertEqual(len(schedule),84);self.assertEqual(len(schedule[75:]),9)
        self.assertEqual(len(set(i for _,ids in schedule for i in ids)),671)
        changed=list(records);r,root,o,w=changed[0];changed[0]=(r,root,o,.25)
        self.assertNotEqual(training_schedule(changed,cfg)[1],digest)


if __name__=='__main__':unittest.main()
