import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'kaggle'),str(ROOT)]
from grounded_budget import choose_checkpoint,verify_checkpoint,ppo_ready
from scripts.stop_grounded_after_sft import stop_reason


class BudgetTests(unittest.TestCase):
    def fixture(self,folder,name,version):
        p=folder/'checkpoints'/name;p.mkdir(parents=True)
        data=json.dumps({'policy_version':version,'trainable_sha256':'weights'}).encode()
        (p/'policy.json').write_bytes(data)
        (p/'checkpoint.json').write_text(json.dumps({'schema':'gga-branch-pilot-checkpoint-v1',
            'files_sha256':{'policy.json':hashlib.sha256(data).hexdigest()}}))
        return p

    def test_partial_or_corrupt_new_write_does_not_replace_verified_checkpoint(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'.tools') as tmp:
            root=Path(tmp);old=self.fixture(root,'sft-0008',952)
            newer=self.fixture(root,'sft-0016',960);(newer/'policy.json').write_text('corrupt')
            (root/'checkpoints/sft-final').mkdir()
            chosen,done,completed,info=choose_checkpoint(root)
            self.assertEqual(chosen,old);self.assertFalse(done);self.assertEqual(completed,8)
            with self.assertRaises(ValueError):verify_checkpoint(newer)

    def test_complete_sft_is_reused_without_repeating_updates(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'.tools') as tmp:
            root=Path(tmp);final=self.fixture(root,'sft-final',1110)
            self.assertEqual(choose_checkpoint(root)[:3],(final,True,None))

    def test_only_actual_native_records_and_multiple_games_can_pass_budget_gate(self):
        self.assertFalse(ppo_ready([{'game':'a'}]*16,8,2))
        self.assertFalse(ppo_ready([{'game':'a'},{'game':'b'}],8,2))
        self.assertTrue(ppo_ready([{'game':'a'},{'game':'b'}]*4,8,2))

    def test_cancel_waits_for_complete_sft_evaluation_or_quota_cutoff(self):
        self.assertIsNone(stop_reason({'evaluations':[{'arm':'sft'}]*7},10,100))
        self.assertIn('checkpoint',stop_reason({'evaluations':[{'arm':'sft'}]*8},10,100))
        self.assertIn('quota cutoff',stop_reason({'evaluations':[]},100,100))


if __name__=='__main__':unittest.main()
