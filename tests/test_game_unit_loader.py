import json
from pathlib import Path
import tempfile
import unittest

from human_play.paths import ROOT,configure_runtime
configure_runtime()
from human_sft_data import sha
from game_unit_data import load_game_units


class GameUnitLoaderTests(unittest.TestCase):
    def bundle(self,root,*,future_card=False,persists=True,shared=False):
        for split in ['train','validation']:
            state={'elapsed_s':1.,'frame':10,'memory':{'cards':{'0':{'last_seen_s':2. if future_card else .5,'last_seen_frame':5}}}}
            row={'id':split,'game':'g','split':split,'split_group':'same' if shared else split,
                'human_observed_input':True,'native_event_verified':False,'ppo_eligible':False,
                'kind':'outcome_supported_observed_held_prefix','sft_weight':.5,
                'messages':[{'role':'user','content':[{'type':'text','text':json.dumps(state)}]}],
                'target':{'op':'tool','name':'sequence','args':{'steps':[{'keys':['ArrowRight'],'buttons':[],'duration_ms':500}]}},
                'supervision':{'future_results_in_prompt':False,'terminal_state_persists':persists,
                    'observed_start_s':1.1,'prompt_capture_completed_s':1.}}
            (root/(split+'.jsonl')).write_text(json.dumps(row)+'\n',encoding='utf-8')
        (root/'manifest.json').write_text(json.dumps({'schema':'gga-human-observed-sft-v1','rows':1,'validation_rows':1,
            'files_sha256':{s+'.jsonl':sha(root/(s+'.jsonl')) for s in ['train','validation']}}),encoding='utf-8')

    def test_weight_and_observed_held_endpoint_survive_loading(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'.tools') as name:
            root=Path(name);self.bundle(root);records,_=load_game_units(root,allow_human_observed_inputs=True,require_games={'g'})
            self.assertEqual(records['train'][0]['source_weight'],.5)
            self.assertEqual(records['train'][0]['target']['args']['steps'][-1]['keys'],['ArrowRight'])

    def test_future_card_identity_is_rejected(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'.tools') as name:
            root=Path(name);self.bundle(root,future_card=True)
            with self.assertRaisesRegex(ValueError,'future Memory'):load_game_units(root,allow_human_observed_inputs=True)

    def test_false_release_provenance_is_rejected(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'.tools') as name:
            root=Path(name);self.bundle(root,persists=False)
            with self.assertRaisesRegex(ValueError,'held endpoint'):load_game_units(root,allow_human_observed_inputs=True)

    def test_same_outcome_group_cannot_cross_splits(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'.tools') as name:
            root=Path(name);self.bundle(root,shared=True)
            with self.assertRaisesRegex(ValueError,'split leakage'):load_game_units(root,allow_human_observed_inputs=True)


if __name__=='__main__':unittest.main()
