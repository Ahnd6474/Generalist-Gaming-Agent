import ast
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'kaggle'),str(ROOT)]
from paired_evaluation import paired,write


def episode(game,seed,score,started=True):
    return {'game':game,'seed':seed,'raw_score':score,'normalized_score':None if score is None else score/100,
            'status':'complete','started':started,'repeated_steps':0,'latency_mean_s':1.0,'folder':'unused'}


class PairedSFTTests(unittest.TestCase):
    def test_missing_native_score_is_not_a_zero_or_an_improvement(self):
        before=[episode('one',1,None,False),episode('one',2,20)]
        after=[episode('one',1,40),episode('one',2,40)]
        result=paired(before,after,['one'],[1,2])[0]
        self.assertEqual(result['valid_pairs'],1)
        self.assertAlmostEqual(result['normalized_delta'],.2)
        self.assertFalse(result['paired_seeds'][0]['valid_score_pair'])
        self.assertEqual(result['before']['started'],1)
        self.assertEqual(result['after']['started'],2)

    def test_every_game_and_seed_must_match_before_reporting(self):
        rows=[episode('one',1,10),episode('one',2,20)]
        with self.assertRaises(ValueError):paired(rows,rows[:1],['one'],[1,2])
        with self.assertRaises(ValueError):paired(rows,rows+[rows[0]],['one'],[1,2])
        with self.assertRaises(ValueError):paired(rows,rows,['one','two'],[1,2])

    def test_nan_and_failed_reward_pairs_do_not_count_as_valid(self):
        before=[episode('one',1,10),episode('one',2,20)]
        after=[episode('one',1,float('nan')),episode('one',2,40)]
        after[1]['reward_valid']=False
        result=paired(before,after,['one'],[1,2])[0]
        self.assertEqual(result['valid_pairs'],0)
        self.assertIsNone(result['normalized_delta'])

    def test_written_comparison_is_paired_and_keeps_policy_digests(self):
        cfg={'eval_games':['one'],'eval_seeds':[1,2],'eval_sampling_seed':40,
             'eval_seconds':60,'eval_seconds_by_game':{},'agent_harness':'tool_contract_v4'}
        before=[episode('one',1,10),episode('one',2,20)]
        after=[episode('one',1,20),episode('one',2,30)]
        with tempfile.TemporaryDirectory(dir=ROOT/'.tools') as temp:
            result=write(temp,before,after,cfg,before_weights='input1110',after_weights='sft')
            doc=json.loads((Path(temp)/'comparison.json').read_text())
            self.assertEqual(result['improved_games'],1)
            self.assertEqual(doc['before_weights_sha256'],'input1110')
            self.assertEqual(doc['after_weights_sha256'],'sft')
            self.assertFalse(doc['official_kaggle_score'])
            self.assertFalse(doc['missing_scores_are_zero'])
            self.assertTrue(json.loads((Path(temp)/'evaluation.json').read_text())['comparison_available'])

    def test_deployed_notebook_embeds_paired_controller_and_requires_1110(self):
        nb=json.loads((ROOT/'kaggle/ui_expansion_learning.ipynb').read_text(encoding='utf-8'))
        sources=None;texts=[]
        for cell in nb['cells']:
            text=''.join(cell['source']);texts.append(text)
            if cell['cell_type']=='code':compile(text,'notebook','exec')
            if text.startswith('SOURCES = '):sources=ast.literal_eval(ast.parse(text).body[0].value)
        self.assertIn('paired_evaluation.py',sources)
        self.assertIn('write_paired_sft',sources['game_pipeline.py'])
        setup=next(t for t in texts if 'CHECKPOINT_PIN =' in t)
        self.assertIn("['policy_version']==1110",setup)
        self.assertIn('evaluate_before_sft=True',setup)
        self.assertIn('eval_seeds=[2675001,2675002]',setup)
        self.assertIn("len(CFG['eval_games'])==38",setup)


if __name__=='__main__':unittest.main()
