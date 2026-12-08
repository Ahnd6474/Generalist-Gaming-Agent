import functools
import gzip
import hashlib
import http.server
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import threading
import unittest
import zipfile
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
(ROOT/'.tools').mkdir(exist_ok=True)
sys.path.insert(0,str(ROOT/'scripts'))


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self,*args):pass


def fixture(folder,base):
    folder.mkdir(parents=True)
    png=io.BytesIO();Image.new('RGB',(32,32),'red').save(png,format='PNG')
    with tarfile.open(folder/'mini.tar','w') as tar:
        for name in ('one','duplicate'):
            ep=dict(task='click',goal='red',trusted=1,terminated=True,
                    steps=[dict(action=dict(action='left_click',coordinate=[500,500]))],screenshots=['before.png','after.png'])
            for member,data in [('episode.json',json.dumps(ep).encode()),('before.png',png.getvalue()),('after.png',png.getvalue())]:
                item=tarfile.TarInfo(name+'/'+member);item.size=len(data);tar.addfile(item,io.BytesIO(data))
    pq.write_table(pa.Table.from_pylist([{'json_content_str':'```json\n{"value":1}\n```'},{'json_content_str':'{"broken":'}]),folder/'qa.parquet')
    with zipfile.ZipFile(folder/'game.zip','w') as z:z.writestr('game/README.md','fixture')
    np.savez(folder/'shard.npz',frames=np.zeros((4,128,128,3),dtype=np.uint8),actions=np.array([1,255,99,255],dtype=np.uint8),
             terminal=np.array([False,True,False,True]),rewards=np.zeros(4),ep_id=np.array([0,0,1,1]),goal=np.zeros(4),action_vecs=np.zeros((4,16)))
    (folder/'shard.json').write_text('{}')
    rows=[]
    sources={'mini.tar':'gavinlaw/miniwob-qwen3vl4b-rollouts','qa.parquet':'taesiri/Gameplay-Walkthrough-QA','game.zip':'fixture/game','shard.npz':'fixture/smallworld','shard.json':'fixture/smallworld'}
    for name,source in sources.items():
        data=(folder/name).read_bytes();url=base+'/'+name
        rows.append(dict(id=hashlib.sha256(url.encode()).hexdigest(),url=url,path='raw/fixture/'+name,source=source,
                         revision='0'*40,expected_size=len(data),expected_sha256=hashlib.sha256(data).hexdigest(),
                         license='fixture',purpose='test',split='source_defined' if name=='mini.tar' else 'train',priority=1))
    return dict(version=1,files=rows)


class ToolkitTests(unittest.TestCase):
    def test_collect_repair_curate_verify_and_resume(self):
        with tempfile.TemporaryDirectory(prefix='toolkit 한글 ',dir=ROOT/'.tools') as td:
            base=Path(td);served=base/'served'
            server=http.server.ThreadingHTTPServer(('127.0.0.1',0),functools.partial(QuietHandler,directory=str(served)))
            manifest=fixture(served,f'http://127.0.0.1:{server.server_port}')
            lock=base/'lock.json';lock.write_text(json.dumps(manifest))
            threading.Thread(target=server.serve_forever,daemon=True).start()
            env=dict(os.environ)
            exe=env.get('GGA_TOOLKIT_EXE')
            entry=[exe] if exe else [sys.executable,str(ROOT/'scripts/data_toolkit.py')]
            if exe:env['PATH']=str(Path(os.environ['SystemRoot'])/'System32')
            output=base/'output';data=output/'data'
            options=['--root',str(output),'--manifest',str(lock),'--allow-localhost','--reserve-gb','0','--workers','2']
            def call(command,*extra):
                return subprocess.run([*entry,command,*options,*extra],env=env,capture_output=True,text=True,timeout=240)
            def evidence(result):
                return result.stdout+result.stderr+'\n'+ '\n'.join(p.name+'\n'+p.read_text(encoding='utf-8',errors='replace')[-3000:] for p in (data/'state/logs').glob('*.log'))
            try:
                result=call('run');self.assertEqual(result.returncode,0,evidence(result))
                self.assertTrue((data/'READY.json').exists())
                validation=json.loads((data/'curated/miniwob/validation.json').read_text(encoding='utf-8'))
                self.assertEqual(validation['accepted_records'],1)
                self.assertEqual(validation['exact_duplicates'],1)
                with gzip.open(data/'curated/miniwob/records.jsonl.gz','rt') as f:record=json.loads(next(f))
                self.assertEqual(record['action']['params'],{'x':16,'y':16})
                self.assertTrue((data/record['image']['path']).exists())
                catalog=[json.loads(line) for line in (data/'curated/catalog.jsonl').read_text(encoding='utf-8').splitlines()]
                qa=next(r for r in catalog if r['path'].endswith('qa.parquet'))
                self.assertEqual(qa['usable_native_rows'],1)
                self.assertEqual(qa['excluded_original_rows'],1)
                self.assertEqual(call('stop').returncode,0)
                self.assertEqual(call('run','--automatic').returncode,2)
                result=call('process');self.assertEqual(result.returncode,0,evidence(result))
                # An altered raw file must invalidate readiness, never silently pass.
                (data/'raw/fixture/qa.parquet').write_bytes(b'corrupt')
                result=call('verify');self.assertNotEqual(result.returncode,0,evidence(result))
                self.assertFalse((data/'READY.json').exists())
                result=call('run');self.assertEqual(result.returncode,0,evidence(result))
                self.assertTrue((data/'READY.json').exists())
            finally:
                server.shutdown();server.server_close()

    def test_schema_pin_and_malformed_arrayrecord_rejected(self):
        from validate_official_actions import load_protocol
        from arrayrecord_portable import records,varint
        self.assertTrue(load_protocol(ROOT/'config/reviewed_protocol',static=True).API_VERSION)
        with self.assertRaises(ValueError):varint(io.BytesIO(b'\x80'*11))
        with tempfile.TemporaryDirectory(dir=ROOT/'.tools') as td:
            p=Path(td)/'broken.array_record';p.write_bytes(b'not a record')
            with self.assertRaises(ValueError):list(records(p))


if __name__=='__main__':unittest.main()
