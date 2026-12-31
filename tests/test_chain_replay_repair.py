import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from human_play.paths import configure_runtime
configure_runtime()
from chain_repair_collection import paired_confirmation,quality,load_reuse
from branch_rollout import factual_replay_config
from model_candidates import repair_proposal_error


def outcomes(values):
    return [{'valid':True,'replay_verified':True,'task_return':v} for v in values]


class ReplayRepairTests(unittest.TestCase):
    def test_four_new_paired_checks_allow_ties_but_reject_regression(self):
        self.assertTrue(paired_confirmation(outcomes([0,0,1,0]),outcomes([1,0,1,2])))
        self.assertFalse(paired_confirmation(outcomes([0,0,1,0]),outcomes([1,0,0,2])))
        self.assertFalse(paired_confirmation(outcomes([0,0,0,0]),outcomes([1,0,0,0])))
        self.assertFalse(paired_confirmation(outcomes([0,0]),outcomes([1,1])))
        candidate=outcomes([1,1,1,1]);candidate[2]['replay_verified']=False
        self.assertFalse(paired_confirmation(outcomes([0,0,0,0]),candidate))

    def test_progress_gate_never_claims_comparative_improvement(self):
        rows=[{'id':str(i),'game':str(i%3),'native_verified':True,'ppo_eligible':False,
            'role':'main','supervision_kind':'local-progress-main-chain',
            'evidence':{'prefix_verified':True,'continuation_source':'policy',
                'native_before':0,'native_after':1,'individual_call_causality_claimed':False}} for i in range(36)]
        result=quality(rows)
        self.assertTrue(result['passed']);self.assertEqual(result['roots'],0)
        self.assertFalse(result['comparative_improvement_established'])
        for r in rows:r['evidence']['native_after']=0
        self.assertFalse(quality(rows)['passed'])

    def test_root_requires_all_four_outcomes_in_evidence(self):
        row={'role':'main','game':'x','native_verified':True,'ppo_eligible':False,'supervision_kind':'root-correction',
            'evidence':{'prefix_verified':True,'continuation_source':'policy','comparison_rule':'four-paired-nonregression-two-gains',
                'baseline_returns':[0,0],'winning_returns':[1,1]}}
        self.assertEqual(quality([row])['roots'],0)
        row['evidence'].update(baseline_returns=[0,0,0,0],winning_returns=[1,0,1,0])
        self.assertEqual(quality([row])['roots'],1)

    def test_render_upgrade_cannot_reinterpret_old_prefix(self):
        cfg={'branch':{'step_frames':4,'train_seconds':10,'boot_frames':12,'lossless_capture':True,'deterministic_raster':True}}
        factual={'initial':{'frame':4,'info':{'remaining_s':9.8,'fps':20,'grid_frames':4}},'timing':{}}
        old=factual_replay_config(cfg,factual)
        self.assertNotIn('lossless_capture',old['branch']);self.assertNotIn('boot_frames',old['branch'])
        factual['timing']['render_profile']={'boot_frames':12,'lossless_capture':True,'deterministic_raster':True}
        self.assertTrue(factual_replay_config(cfg,factual)['branch']['lossless_capture'])

    def test_reuse_rejects_changed_weights_or_file(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/'rows.json').write_text('[]')
            m={'policy_version':1,'weights_sha256':'abc','files_sha256':{'rows.json':hashlib.sha256(b'[]').hexdigest()}}
            (root/'reuse-manifest.json').write_text(json.dumps(m))
            cfg={'initial_policy':1,'initial_trainable_sha256':'abc','reuse_collection':d}
            load_reuse(cfg)
            with self.assertRaises(ValueError):load_reuse({**cfg,'initial_trainable_sha256':'def'})
            (root/'rows.json').write_text('[1]')
            with self.assertRaises(ValueError):load_reuse(cfg)

    def test_empty_tools_and_corrupt_delegations_are_rejected_not_rewritten(self):
        self.assertIsNotNone(repair_proposal_error({'name':'predict_point','args':{'box':[10,10,10,12]}}))
        self.assertIsNotNone(repair_proposal_error({'op':'call','task':'Do this. {'}))
        self.assertIsNotNone(repair_proposal_error({'name':'scene_snapshot'}))
        self.assertIsNone(repair_proposal_error({'op':'tool','name':'click','args':{'x':10,'y':20}}))


if __name__=='__main__':unittest.main()
