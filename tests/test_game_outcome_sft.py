import copy
import json
from pathlib import Path
import tempfile
import unittest

from human_play.paths import ROOT,configure_runtime
configure_runtime()
from game_outcome_cycle import effective_weight,run,summarize_loss,compare_losses,verify_input
from human_sft_data import sha


class GameOutcomeSFTTests(unittest.TestCase):
    def test_ppo_cannot_start_even_for_startup_check(self):
        with self.assertRaisesRegex(ValueError,'PPO held'):run({'ppo_enabled':True,'training_stage':'sft_eval'},Path('.'))

    def test_production_update_honors_source_weights_without_long_answer_bias(self):
        from pipeline_policy import stream_update
        from tests.test_game_pipeline import PipelineTest
        p,ctx,original,cfg=PipelineTest().toy();records=copy.deepcopy(original[:2]);source_weights=[1.,.25]
        records[1]['sample'].inputs['x']=records[1]['sample'].inputs['x'].repeat(9,1)
        records[1]['sample'].tokens=records[1]['sample'].tokens.repeat(9)
        expected=0.
        for record,weight in zip(records,source_weights):
            sample=record['sample'];sample.old_logps=None
            record['weight']=effective_weight(weight,sample.tokens.numel())
            expected+=weight*(-p.log_distribution(sample).gather(-1,sample.tokens[:,None]).mean().item())
        cfg['minibatch_calls_per_rank']=2
        report=stream_update(p,ctx,records,cfg,supervised=True)
        self.assertAlmostEqual(report['minibatches'][0]['loss'],expected/sum(source_weights),places=12)
        self.assertFalse(report['kl_controls_applied'])

    def test_fixed_loss_keeps_train_probes_separate_from_holdouts(self):
        rows=[{'id':'a','game':'g','origin':'human','panel':'holdout','ce':2.,'fields':{}},
              {'id':'b','game':'g','origin':'training-probe','panel':'train-diagnostic-not-validation','ce':.1,'fields':{}}]
        before=summarize_loss(rows);after=summarize_loss([{**r,'ce':r['ce']/2} for r in rows])
        self.assertEqual(len(before['panels']),2)
        with tempfile.TemporaryDirectory(dir=ROOT/'.tools') as name:
            report=compare_losses(before,after,Path(name))
            self.assertFalse(report['training_probes_are_heldout'])
            self.assertEqual(len(report['panels']),2)
            after['rows'].reverse()
            with self.assertRaisesRegex(ValueError,'fixed validation'):compare_losses(before,after,Path(name))

    def test_flat_or_expanded_input_verification_never_skips_changed_files(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'.tools') as name:
            root=Path(name);(root/'rows').write_text('original')
            marker=root/'outcome-input-manifest.json'
            marker.write_text(json.dumps({'schema':'gga-outcome-sft-input-v1','ppo_enabled':False,'files_sha256':{'rows':sha(root/'rows')}}))
            verify_input(root,sha(marker));(root/'rows').write_text('changed')
            with self.assertRaisesRegex(ValueError,'Input file changed'):verify_input(root,sha(marker))

    def test_monitor_distinguishes_input_gpu_and_actual_validation(self):
        from scripts.run_game_outcome_sft import parse_log
        with tempfile.TemporaryDirectory(dir=ROOT/'.tools') as name:
            path=Path(name)/'log'
            path.write_text(json.dumps([{'time':1,'data':'ALLOCATED_GPU RTX PRO 6000\nOUTCOME_INPUT_VERIFIED 99\n'}]))
            result=parse_log(path)
            self.assertTrue(result['input_verified'])
            self.assertFalse(result.get('model_loaded',False))
            path.write_text(json.dumps([{'time':2,'data':'OUTCOME_VALIDATION_PROGRESS '+json.dumps({'label':'before-sft','completed':10,'total':300})+'\n'}]))
            result=parse_log(path)
            self.assertTrue(result['model_loaded'])
            self.assertEqual(result['loss_validation']['before-sft']['completed'],10)


if __name__=='__main__':unittest.main()
