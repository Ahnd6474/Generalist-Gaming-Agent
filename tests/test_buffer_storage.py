from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch
import torch
from human_play.paths import ROOT, configure_runtime
configure_runtime()
from synchronous_ppo import RoundBuffer, SequentialLoop, BufferStorageError, all_game_cases
from tests import test_synchronous_ppo as fixtures


class BufferStorageTests(unittest.TestCase):
    def buffer(self,root,*,reserve=0):
        cfg=fixtures.config();cases=all_game_cases(cfg,0)
        return RoundBuffer(root,{'policy':1},cfg['sequential_contract'],cases,min_free_bytes=reserve),cases

    def test_lossless_compaction_roundtrip_and_corrupt_archive_rejection(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'.tools') as tmp:
            buf,cases=self.buffer(tmp);rows=fixtures.records(cases[0]['game'],'e')
            buf.commit(0,rows,{**cases[0],'status':'complete'})
            original=buf.entries['0']['sha256'];report=buf.compact()
            self.assertEqual(report['compressed_files'],1)
            self.assertFalse((Path(tmp)/'episode-0000.pt').exists())
            self.assertEqual(buf.entries['0']['payload_sha256'],original)
            restored,metrics=buf.load()
            self.assertTrue(torch.equal(restored[0]['sample'].old_logps,rows[0]['sample'].old_logps))
            self.assertTrue(torch.equal(restored[0]['sample'].inputs['input_ids'],rows[0]['sample'].inputs['input_ids']))
            buf.entries['0']['payload_sha256']='f'*64
            with self.assertRaisesRegex(ValueError,'payload hash'):buf.load()
            buf.entries['0']['payload_sha256']=original
            archive=Path(tmp)/buf.entries['0']['file'];archive.write_bytes(archive.read_bytes()+b'bad')
            with self.assertRaisesRegex(ValueError,'hash differs'):buf.load()

    def test_archive_failure_keeps_original_and_manifest_valid(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'.tools') as tmp:
            buf,cases=self.buffer(tmp);buf.commit(0,fixtures.records(cases[0]['game'],'e'),{**cases[0],'status':'complete'})
            with patch('synchronous_ppo.shutil.copyfileobj',side_effect=OSError('disk full')):
                with self.assertRaises(OSError):buf.compact()
            self.assertEqual(buf.entries['0']['file'],'episode-0000.pt')
            self.assertEqual(len(buf.load()[0]),20)
            self.assertTrue((Path(tmp)/'episode-0000.pt').is_file())

    def test_space_guard_refuses_write_before_any_tensor_file(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'.tools') as tmp:
            buf,cases=self.buffer(tmp,reserve=1024)
            with patch('synchronous_ppo.shutil.disk_usage',return_value=SimpleNamespace(free=0)):
                with self.assertRaises(BufferStorageError):
                    buf.commit(0,fixtures.records(cases[0]['game'],'e'),{**cases[0],'status':'complete'})
            self.assertFalse(buf.entries);self.assertFalse(list(Path(tmp).glob('*.pt*')))

    def test_space_guard_safely_pauses_without_false_collection_completion(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'.tools') as tmp:
            cfg=fixtures.config();cfg['buffer_min_free_bytes']=1024
            loop=SequentialLoop(cfg,tmp,identity=lambda:{'policy':1},
                collect=lambda case,label:(fixtures.records(case['game'],label),{**case,'status':'complete'}),
                update=lambda rows:self.fail('partial collection must not update'),
                evaluate=lambda case,label:{**case,'status':'complete'},
                checkpoint=lambda label,state:'checkpoints/'+label,may_start=lambda seconds:True)
            with patch('synchronous_ppo.shutil.disk_usage',return_value=SimpleNamespace(free=0)):
                state=loop.run()
            self.assertEqual(state['status'],'paused');self.assertEqual(state['round'],0)
            self.assertEqual(state['optimizer_steps'],0);self.assertIn('storage_error',state)

    def test_completed_buffer_is_compressed_only_after_checkpoint(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'.tools') as tmp:
            cfg=fixtures.config();cfg['compress_completed_buffers']=True;events=[]
            original=RoundBuffer.compact
            def compact(buf):events.append('compact');return original(buf)
            def checkpoint(label,state):events.append(label);return 'checkpoints/'+label
            loop=SequentialLoop(cfg,tmp,identity=lambda:{'policy':1},
                collect=lambda case,label:(fixtures.records(case['game'],label),{**case,'status':'complete'}),
                update=lambda rows:{'optimizer_steps':1},evaluate=lambda case,label:{**case,'status':'complete'},
                checkpoint=checkpoint,may_start=lambda seconds:True)
            with patch.object(RoundBuffer,'compact',autospec=True,side_effect=compact):state=loop.run()
            self.assertEqual(state['status'],'complete')
            self.assertLess(events.index('round-1'),events.index('compact'))
            self.assertEqual(len(list((Path(tmp)/'round-buffers/round-0000').glob('*.pt.gz'))),3)


if __name__=='__main__':unittest.main()
