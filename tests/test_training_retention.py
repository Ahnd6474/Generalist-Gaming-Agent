import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'kaggle'))
from training_retention import prune_checkpoints,prune_consumed_tensors,record_evaluation


class TrainingRetentionTest(unittest.TestCase):
    def test_latest_best_and_initial_survive_and_foreign_checkpoint_is_refused(self):
        import os
        with tempfile.TemporaryDirectory(dir=ROOT/'.tools') as temp:
            out=Path(temp);root=out/'checkpoints';root.mkdir()
            for i,name in enumerate(['initial','sft-step-1','best-measured','sft-step-2','sft-step-3']):
                p=root/name;p.mkdir();(p/'checkpoint.json').write_text('{}')
                os.utime(p,ns=((i+1)*1_000_000_000,(i+1)*1_000_000_000))
            (out/'latest.json').write_text(json.dumps({'checkpoint':'checkpoints/sft-step-3'}))
            (out/'best-evaluation.json').write_text(json.dumps({'checkpoint':'checkpoints/best-measured'}))
            removed=prune_checkpoints(out,2,{'run':1},lambda p:{'identity':{'run':1}})
            self.assertEqual(removed,['sft-step-1'])
            self.assertTrue(all((root/n).exists() for n in ['initial','best-measured','sft-step-2','sft-step-3']))
            old=root/'foreign';old.mkdir();(old/'checkpoint.json').write_text('{}');os.utime(old,ns=(0,0))
            with self.assertRaisesRegex(ValueError,'foreign'):
                prune_checkpoints(out,2,{'run':1},lambda p:{'identity':{'run':2}})
            self.assertTrue(old.exists())

    def test_only_consumed_cycle_tensor_cache_is_removed(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'.tools') as temp:
            out=Path(temp)
            for cycle in [0,1]:
                p=out/'rank-0'/f'cycle-{cycle}-pong-candidate-0';p.mkdir(parents=True)
                (p/'episode.json').write_text(json.dumps({'status':'complete'}))
                (p/'rollout.pt').write_bytes(b'private temporary tensor cache')
                (p/'transitions.jsonl').write_text('{}\n')
            self.assertEqual(len(prune_consumed_tensors(out,0)),1)
            self.assertTrue((out/'rank-0/cycle-0-pong-candidate-0/transitions.jsonl').exists())
            self.assertTrue((out/'rank-0/cycle-1-pong-candidate-0/rollout.pt').exists())

    def test_best_selection_excludes_heldout_and_capped_replay_visits_every_row(self):
        from train_multigame import curriculum_batches
        with tempfile.TemporaryDirectory(dir=ROOT/'.tools') as temp:
            out=Path(temp);checkpoint=out/'checkpoints/cycle-0';checkpoint.mkdir(parents=True)
            episodes=[{'game':'pong','policy_version':259,'status':'complete','normalized_score':.2},
                      {'game':'cavebots','policy_version':259,'status':'complete','normalized_score':1.}]
            score=record_evaluation(out,episodes,checkpoint,['pong'])
            self.assertEqual(score['score'],.2)
            self.assertEqual(score['episodes'],1)
        rows=[{'game':'large'} for _ in range(10)]+[{'game':'small'}]
        batches=curriculum_batches(rows,{'sampling':'game_balanced','seed':4,'global_batch_size':3,
            'balance_target':3,'balance_targets':{'small':2}},0)
        ids=[i for batch in batches for i in batch]
        self.assertEqual(set(ids),set(range(11)))
        self.assertEqual(len(ids),12)


if __name__=='__main__':unittest.main()
