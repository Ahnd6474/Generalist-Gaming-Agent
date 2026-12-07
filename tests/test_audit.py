import io
import json
from pathlib import Path
import sys
import unittest
import tempfile
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from audit_all import repair_json_text,safe_member,Scan,audit_npz,audit_parquet,current_result,VERSION
from curated_data import apply_policy,iter_records
from collect import atomic_json

class AuditTests(unittest.TestCase):
    def test_training_loader_rejects_modified_source(self):
        with tempfile.TemporaryDirectory() as folder,patch('audit_all.DATA',Path(folder)),patch('curated_data.DATA',Path(folder)),patch('audit_all.AUDIT',Path(folder)/'audit'):
            raw=Path(folder)/'source.jsonl';raw.write_text('{"action":"left"}\n')
            st=raw.stat();entry={'id':'fixture','path':'source.jsonl','status':'pass','split':'train'}
            atomic_json(Path(folder)/'audit/results/fixture.json',{'version':VERSION,'size':st.st_size,'mtime_ns':st.st_mtime_ns,'status':'pass'})
            self.assertEqual(list(iter_records(entry)),[(0,{'action':'left'})])
            raw.write_text('{"action":"changed"}\n')
            with self.assertRaisesRegex(ValueError,'Source changed'):list(iter_records(entry))
    def test_changed_file_cannot_reuse_published_checkpoint(self):
        with tempfile.TemporaryDirectory() as folder,patch('audit_all.DATA',Path(folder)),patch('audit_all.AUDIT',Path(folder)/'audit'):
            raw=Path(folder)/'source.bin';raw.write_bytes(b'original')
            st=raw.stat();row={'id':'fixture','path':'source.bin'}
            result={'version':VERSION,'size':st.st_size,'mtime_ns':st.st_mtime_ns,'status':'pass'}
            atomic_json(Path(folder)/'audit/results/fixture.json',result)
            self.assertEqual(current_result(row),result)
            raw.write_bytes(b'changed size')
            self.assertIsNone(current_result(row))
            raw.unlink();self.assertIsNone(current_result(row))
    def test_checkpoint_writers_use_independent_atomic_temps(self):
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder)/'state.json'
            def write(i):atomic_json(p,{'id':i,'payload':'x'*1000})
            with ThreadPoolExecutor(max_workers=4) as pool:list(pool.map(write,range(32)))
            result=json.loads(p.read_text())
            self.assertIn(result['id'],range(32));self.assertEqual(result['payload'],'x'*1000)
            self.assertEqual(list(Path(folder).glob('*.tmp')),[])
    def test_wrapper_repair_keeps_content(self):
        obj,fixed=repair_json_text('```json\n{"a": [1, "x"]}\n```')
        self.assertEqual(obj,{'a':[1,'x']});self.assertEqual(json.loads(fixed),obj)
    def test_valid_json_is_not_rewritten(self):
        self.assertEqual(repair_json_text('{"a":1}'),({'a':1},None))
    def test_truncated_json_and_nonfinite_not_guessed(self):
        for text in ['{"a":','{"a": NaN}',None]:
            with self.assertRaises(ValueError):repair_json_text(text)
    def test_archive_paths_do_not_escape(self):
        for value in ['../x','/root/x','C:/x','x/../../a','x\\..\\a','x/12:13.zip']:
            self.assertFalse(safe_member(value))
        self.assertTrue(safe_member('repo/assets/a.png'))
    def test_overlay_preserves_original_row_indexes(self):
        policy=({1},[(4,6)],{2:{'json_content_str':'{"a":1}'}})
        self.assertIsNone(apply_policy({'v':1},1,policy))
        self.assertIsNone(apply_policy({'v':1},5,policy))
        self.assertEqual(apply_policy({'v':1},2,policy),{'v':1,'json_content_str':'{"a":1}'})
        self.assertEqual(apply_policy({'v':1},6,policy),{'v':1})
    def test_png_header_alone_is_not_accepted(self):
        valid=io.BytesIO();Image.new('RGB',(4,4)).save(valid,format='PNG')
        with tempfile.TemporaryDirectory() as folder,patch('audit_all.AUDIT',Path(folder)):
            scan=Scan({'id':'fixture','path':'fixture'})
            self.assertTrue(scan.image(valid.getvalue(),0,'image'))
            self.assertFalse(scan.image(valid.getvalue()[:24],1,'image'))
            self.assertEqual(scan.codes['image_decode_failed'],1);scan.finish()
    def test_terminal_sentinel_is_context_and_bad_action_excluded(self):
        with tempfile.TemporaryDirectory() as folder,patch('audit_all.AUDIT',Path(folder)):
            p=Path(folder)/'test.npz'
            np.savez(p,frames=np.zeros((4,128,128,3),dtype=np.uint8),actions=np.array([1,255,99,255],dtype=np.uint8),
                terminal=np.array([False,True,False,True]),rewards=np.zeros(4),ep_id=np.array([0,0,1,1]),goal=np.zeros(4),action_vecs=np.zeros((4,16)))
            original=p.read_bytes();scan=Scan({'id':'fixture','path':'fixture'})
            audit_npz(p,scan);scan.finish()
            with np.load(Path(folder)/'masks/fixture.npz') as mask:self.assertEqual(mask['valid_transition'].tolist(),[True,False,False,False])
            self.assertEqual(scan.codes['invalid_native_transition'],1)
            self.assertEqual(p.read_bytes(),original)
    def test_atari_stream_checks_each_episode_image_and_alignment(self):
        encoded=io.BytesIO();Image.new('RGB',(4,4)).save(encoded,format='PNG');im={'bytes':encoded.getvalue(),'path':None}
        with tempfile.TemporaryDirectory() as folder,patch('audit_all.AUDIT',Path(folder)):
            p=Path(folder)/'test.parquet'
            pq.write_table(pa.Table.from_pylist([
                {'image_observations':[im,im],'discrete_actions':[0,1],'rewards':[0.0,1.0]},
                {'image_observations':[im],'discrete_actions':[2,3],'rewards':[0.0,0.0]}]),p)
            scan=Scan({'id':'fixture','path':'atari-fixture','source':'jat-project/jat-dataset'})
            audit_parquet(p,scan);scan.finish()
            self.assertEqual(scan.stats['records'],2);self.assertEqual(scan.stats['images_checked'],3)
            self.assertEqual(scan.codes['trajectory_length_mismatch'],1)

if __name__=='__main__':unittest.main()
