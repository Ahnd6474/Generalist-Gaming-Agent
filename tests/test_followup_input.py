import json
from pathlib import Path
import tempfile
import unittest
import zipfile
from unittest.mock import patch

from human_play.paths import ROOT,configure_runtime
configure_runtime()
from followup_input import prepare_input,sha


class FollowupInputTests(unittest.TestCase):
    def test_final_preflight_keeps_requested_root_when_rows_use_another_directory(self):
        import scripts.preflight_curated_followup as preflight
        with tempfile.TemporaryDirectory(dir=ROOT/'.tools') as tmp:
            workspace=Path(tmp);run=workspace/'retry';data=workspace/'data';curated=workspace/'curated'
            (run/'deploy').mkdir(parents=True);data.mkdir();(curated/'actor').mkdir(parents=True)
            (curated/'actor/manifest.json').write_text('{}')
            initial=workspace/'.tools/grounded-resume-source-v1/source/checkpoints/sft-final'
            initial.mkdir(parents=True);(initial/'policy.json').write_text('{"policy_version":1110,"trainable_sha256":"weights"}')
            (run/'selection.json').write_text('{"policy_version":1110,"trainable_sha256":"weights"}')
            notebook=run/'deploy/test.ipynb'
            notebook.write_text(json.dumps({'cells':[{'cell_type':'code','source':['SOURCES = {}\n']}]}))
            (data/'followup-input-manifest.json').write_text('{"files_sha256":{}}')
            (run/'deployment.json').write_text(json.dumps({'notebook_name':'test.ipynb','notebook_sha256':sha(notebook),
                'source_files_sha256':{},'input_directory':str(data)}))
            r={'id':'one','messages':[],'role':'main','target':{}}
            with patch.object(preflight,'ROOT',workspace),patch.object(preflight,'CURATED',curated),\
                 patch.object(preflight,'config',return_value={'minibatch_calls_per_rank':8}),\
                 patch.object(preflight,'load_records',return_value=([(r,data,'teacher',1.)],[],{})),\
                 patch.object(preflight,'format_request',return_value={'response_schema':{}}):
                preflight.check(final=True,root=run)
            self.assertTrue((run/'preflight.json').is_file());self.assertFalse((data/'preflight.json').exists())

    def fixture(self,root,expanded=True):
        folder=root/'curated-learning-v3';manifests={}
        for name in ['actor','auxiliary']:
            d=folder/name;d.mkdir(parents=True);(d/'train.jsonl').write_text('[]\n')
            (d/'manifest.json').write_text(json.dumps({'files_sha256':{'train.jsonl':sha(d/'train.jsonl')}}))
            manifests[name]=sha(d/'manifest.json')
        archive=root/'curated-learning-v3.zip'
        with zipfile.ZipFile(archive,'w') as z:
            for p in folder.rglob('*'):
                if p.is_file():z.write(p,p.relative_to(folder).as_posix())
        (root/'selection.json').write_text('{}')
        proof={'schema':'gga-curated-followup-input-v1','files_sha256':{
            archive.name:sha(archive),'selection.json':sha(root/'selection.json')}}
        (root/'followup-input-manifest.json').write_text(json.dumps(proof))
        if expanded:archive.unlink()
        return manifests

    def test_kaggle_expanded_nested_zip_is_fully_verified(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'.tools') as tmp:
            root=Path(tmp);m=self.fixture(root);curated,proof=prepare_input(root,root/'work',m)
            self.assertEqual(curated,root/'curated-learning-v3')
            self.assertEqual(proof['representation'],'kaggle-expanded-folder')
            self.assertEqual(proof['curated_files_verified'],2);self.assertFalse(proof['verification_bypassed'])

    def test_intact_zip_still_supported(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'.tools') as tmp:
            root=Path(tmp);m=self.fixture(root,False);curated,proof=prepare_input(root,root/'work',m)
            self.assertTrue((curated/'actor/train.jsonl').is_file());self.assertEqual(proof['representation'],'intact-zip')

    def test_expanded_data_corruption_is_not_ignored(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'.tools') as tmp:
            root=Path(tmp);m=self.fixture(root);(root/'curated-learning-v3/actor/train.jsonl').write_text('changed')
            with self.assertRaisesRegex(ValueError,'corrupt'):prepare_input(root,root/'work',m)

    def test_existing_corrupt_zip_never_falls_back_to_expanded_data(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'.tools') as tmp:
            root=Path(tmp);m=self.fixture(root,False);(root/'curated-learning-v3.zip').write_bytes(b'bad')
            with self.assertRaisesRegex(ValueError,'corrupt'):prepare_input(root,root/'work',m)

    def test_manifest_identity_is_required(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'.tools') as tmp:
            root=Path(tmp);m=self.fixture(root);m['actor']='wrong'
            with self.assertRaisesRegex(ValueError,'pinned expanded'):prepare_input(root,root/'work',m)

    def test_other_checkpoint_files_are_still_verified(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'.tools') as tmp:
            root=Path(tmp);m=self.fixture(root);(root/'selection.json').write_text('changed')
            with self.assertRaisesRegex(ValueError,'selection.json'):prepare_input(root,root/'work',m)


if __name__=='__main__':unittest.main()
