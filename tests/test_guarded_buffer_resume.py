import copy,json,os,tempfile,unittest,zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from human_play.paths import ROOT,configure_runtime
configure_runtime()
from guarded_buffer_resume import verify,migrate
from synchronous_ppo import RoundBuffer,all_game_cases,file_sha,write_json
from sequential_ppo_cycle import collection_contract
from level_replay import initial,plan
from tests.test_synchronous_ppo import records


class ContinuationTests(unittest.TestCase):
    def fixture(self,root):
        games=['general_target_v1','general_tower_v2','other']
        cfg={'train_games':games,'train_seed':1000,'sampling_seed':2000,'train_seconds':60,'episodes_per_game':2,
            'eval_seeds':[9000],'sequential_eval_seed':9000,'selected_policy':200420,'initial_trainable_sha256':'fixed',
            'critic_input':str(root/'input'),'critic_input_sha256':'old','success_collection':{'extra_episodes_per_game':{'general_tower_v2':1,'general_target_v1':1},'seed':10000,'sampling_seed':20000},
            'level_replay':{'version':'ranked-seen-success-replay-v2','mixture':{'success':.5,'seen':.3,'unseen':.2},'staleness_mix':.2,'initial_levels':{g:[20,21] for g in games}}}
        bank=initial(cfg);cases=plan(all_game_cases(cfg,0),cfg,bank,0);ident={'policy':200420,'weights_sha256':'fixed'}
        contract=collection_contract(cfg);source=root/'source';cache=RoundBuffer(source/'round-buffers/round-0000',ident,contract,cases)
        for i,c in enumerate(cases):cache.commit(i,records(c['game'],str(i),version=200420,count=1),{**c,'status':'complete','label':str(i)})
        state={'round':0,'optimizer_steps':0,'stage':'update','status':'paused','identity':ident,'contract':contract,
            'baseline':[{}]*12,'level_replay_state':bank,'planned_cases':cases,'planned_round':0,'checkpoint':'old'}
        write_json(source/'sequential-state.json',state)
        with zipfile.ZipFile(source/'training-audit.zip','w') as z:z.writestr('round-0-0-other-1/episode.json','{}')
        stage=root/'input';stage.mkdir()
        cfg=copy.deepcopy(cfg);cfg['success_collection']['extra_episodes_per_game']['general_target_v1']=3
        cfg.update(restore_initial_critic=True,resume_optimizer=True,critic_input_sha256='new')
        spec={'sequence_sha256':file_sha(source/'sequential-state.json'),'buffer_manifest_sha256':file_sha(cache.path),
            'audit_zip_sha256':file_sha(source/'training-audit.zip'),'identity':ident,'inherited_cases':len(cases),'additional_target_cases':2,
            'maximum_sample_id':8,'unchanged_sources_sha256':{},'prior_kernel':'fixture'}
        write_json(stage/'continuation-manifest.json',spec);cfg['continuation_manifest_sha256']=file_sha(stage/'continuation-manifest.json')
        return cfg,source,cache

    def test_append_only_reuse_retains_tensor_bytes_and_opens_only_new_cases(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'.tools') as t:
            root=Path(t);cfg,source,original=self.fixture(root);before={v['file']:v['sha256'] for v in original.entries.values()}
            original_manifest_sha=file_sha(original.path)
            out=root/'out';out.mkdir();actor=SimpleNamespace(version=200420,next_id=0)
            with patch.dict(os.environ,{'GGA_PRIOR_OUTPUT_ROOT':str(source)}):migrate(cfg,out,actor)
            state=json.loads((out/'sequential-state.json').read_text());cases=state['planned_cases']
            cache=RoundBuffer(out/'round-buffers/round-0000',state['identity'],collection_contract(cfg),cases)
            self.assertEqual(len(cache.entries),8);self.assertEqual(len(cases),10);self.assertFalse(cache.contains(8));self.assertEqual(actor.next_id,9)
            self.assertTrue(all(c['game']=='general_target_v1' for c in cases[8:]));self.assertEqual(len(cache.load()[0]),8)
            for name,digest in before.items():self.assertEqual(file_sha(cache.root/name),digest)
            self.assertEqual(file_sha(original.path),original_manifest_sha)
            self.assertTrue((out/'round-0-0-other-1/episode.json').is_file())

    def test_behavior_change_and_corrupt_payload_are_rejected(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'.tools') as t:
            cfg,source,cache=self.fixture(Path(t));bad={**cfg,'sampling_seed':2001}
            with self.assertRaisesRegex(ValueError,'behavior/reward'):verify(bad,source)
            member=cache.root/next(iter(cache.entries.values()))['file'];member.write_bytes(member.read_bytes()+b'changed')
            with self.assertRaisesRegex(ValueError,'hash differs'):verify(cfg,source)

    def test_training_only_revision_reuses_all_cases_and_enters_update_directly(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'.tools') as t:
            cfg,source,cache=self.fixture(Path(t))
            cfg['success_collection']['extra_episodes_per_game']['general_target_v1']=1
            cfg.update(effective_batches_per_epoch=1,batch_diagnostics=True)
            path=Path(cfg['critic_input'])/'continuation-manifest.json';spec=json.loads(path.read_text())
            spec.update(additional_target_cases=0,training_revision={'success_counts_block_updates':False,
                'effective_batches_per_epoch':1,'batch_diagnostics':True},training_sources_sha256={})
            write_json(path,spec);cfg['continuation_manifest_sha256']=file_sha(path)
            verify(cfg,source)
            out=Path(t)/'new';out.mkdir()
            with patch.dict(os.environ,{'GGA_PRIOR_OUTPUT_ROOT':str(source)}):migrate(cfg,out,SimpleNamespace(version=200420))
            state=json.loads((out/'sequential-state.json').read_text())
            self.assertEqual(state['stage'],'update');self.assertEqual(len(state['planned_cases']),8)
            cfg['batch_diagnostics']=False
            with self.assertRaisesRegex(ValueError,'training revision'):verify(cfg,source)


if __name__=='__main__':unittest.main()
