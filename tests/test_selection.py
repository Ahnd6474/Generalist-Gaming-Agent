import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location('collect', Path(__file__).resolve().parents[1] / 'scripts/collect.py')
collect = importlib.util.module_from_spec(spec)
spec.loader.exec_module(collect)


class SelectionTests(unittest.TestCase):
    def test_license_list_does_not_accept_ambiguous_terms(self):
        self.assertTrue(collect.license_matches(['cc-by-4.0'], 'cc-by-4.0'))
        self.assertTrue(collect.license_matches('mit', 'mit'))
        self.assertFalse(collect.license_matches(['mit', 'other'], 'mit'))

    def test_source_splits_preserved(self):
        self.assertEqual(collect.infer_split('data/validation-00000.parquet'), 'validation')
        self.assertEqual(collect.infer_split('data/train-00000.parquet'), 'train')
        self.assertEqual(collect.infer_split('data/train.jsonl'), 'train')
        self.assertEqual(collect.infer_split('data/test.jsonl'), 'test')
        self.assertEqual(collect.infer_split('atari-pong/train-00000.parquet'), 'train')
        self.assertEqual(collect.infer_split('test/shard_0000.npz'), 'test')
        self.assertEqual(collect.infer_split('chess/data-00000.arrow'), 'source_defined')

    def test_round_robin_covers_games_before_second_shards(self):
        files = [{'path': game + '/' + name, 'size': 100} for game in ['b', 'a']
                 for name in ['train-00000-of-00002.parquet', 'train-00001-of-00002.parquet', 'test-00000.parquet']]
        selected = collect.select_files(files, {'selection': 'train_round_robin', 'max_gb': 200 / 1e9})
        self.assertEqual([x['path'].split('/')[0] for x in selected], ['a', 'b'])
        self.assertTrue(all('train-00000' in x['path'] for x in selected))

    def test_increased_budget_is_additive(self):
        files = [{'path': 'atari-' + game + '/train-%05d-of-00002.parquet' % i, 'size': 100}
                 for game in ['a', 'b'] for i in range(2)]
        old = collect.select_files(files, {'selection': 'atari_round_robin', 'max_gb': 200 / 1e9})
        new = collect.select_files(files, {'selection': 'atari_round_robin', 'max_gb': 400 / 1e9})
        self.assertEqual(old, new[:2])
        self.assertEqual(len(new), 4)

    def test_patterns_preserve_train_only_and_whole_files(self):
        files = [{'path': x, 'size': 100} for x in ['metadata.json', 'train/a.array_record', 'train/b.array_record', 'test/a.array_record']]
        selected = collect.select_files(files, {'selection': 'patterns', 'max_gb': 250 / 1e9,
                                               'include': ['metadata.json', 'train/*.array_record']})
        self.assertEqual([x['path'] for x in selected], ['metadata.json', 'train/a.array_record'])
        self.assertLessEqual(sum(x['size'] for x in selected), 250)


if __name__ == '__main__':
    unittest.main()
