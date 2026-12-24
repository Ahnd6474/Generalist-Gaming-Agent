"""Explicit local RapidOCR models, CPU provider and no implicit downloads."""
from __future__ import annotations
import argparse,base64,hashlib,json,os,queue,subprocess,sys,threading
from pathlib import Path
from unittest.mock import patch


class OfflineOCR:
    def __init__(self,bundle):
        from rapidocr import RapidOCR
        self.bundle=Path(bundle).resolve()
        spec=json.loads((self.bundle/'ocr-bundle.json').read_text())
        for name,expected in spec['files_sha256'].items():
            path=(self.bundle/name).resolve()
            if not path.is_relative_to(self.bundle) or hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
                raise ValueError('OCR bundle missing/corrupt: '+name)
        from importlib.metadata import version
        for name,expected in spec['runtime_versions'].items():
            if version(name)!=expected:raise ValueError('OCR package version mismatch: '+name)
        models={k:str(self.bundle/v) for k,v in spec['models'].items()}
        from rapidocr.utils.download_file import DownloadFile
        with patch.object(DownloadFile,'run',side_effect=RuntimeError('implicit OCR download prohibited')):
            self.engine=RapidOCR(params={'Global.use_cls':False,'Global.log_level':'warning',
                'Det.model_path':models['det'],'Rec.model_path':models['rec'],'Cls.model_path':models['cls'],
                'Rec.rec_keys_path':models['dict'],'EngineConfig.onnxruntime.use_cuda':False,
                'EngineConfig.onnxruntime.intra_op_num_threads':1,'EngineConfig.onnxruntime.inter_op_num_threads':1})
    def __call__(self,image):
        from rapidocr.utils.download_file import DownloadFile
        # Every model/dictionary is local. A missing optional resource is an
        # explicit error instead of an attempt to access the network.
        with patch.object(DownloadFile,'run',side_effect=RuntimeError('implicit OCR download prohibited')):
            result=self.engine(image)
        if result.boxes is None:return []
        return [{'text':str(text),'score':float(score),
            'box':[float(box[:,0].min()),float(box[:,1].min()),float(box[:,0].max()),float(box[:,1].max())]}
            for box,text,score in zip(result.boxes,result.txts,result.scores)]


class OCRProcess:
    """Optional local isolation so OCR does not replace the learner's packages."""
    def __init__(self,python,bundle,timeout_s=15,site_dir=None):
        self.timeout=timeout_s;self.messages=queue.Queue();self.logs=[];self.lock=threading.Lock()
        flags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0
        command=[str(python),'-X','utf8','-u',str(Path(__file__).resolve()),'--serve','--bundle',str(bundle)]
        if site_dir is not None:command+=['--site-dir',str(site_dir)]
        self.process=subprocess.Popen(command,
            stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',bufsize=1,creationflags=flags)
        def read():
            for line in self.process.stdout:
                if line.startswith('OCR_RESULT '):self.messages.put(json.loads(line[11:]))
                else:self.logs=(self.logs+[line.rstrip()[-300:]])[-5:]
            self.messages.put({'error':'OCR worker exited: '+'; '.join(self.logs)})
        threading.Thread(target=read,daemon=True).start()
        try:ready=self.messages.get(timeout=45)
        except queue.Empty:self.close();raise TimeoutError('OCR worker initialization deadline exceeded')
        if ready.get('error'):self.close();raise RuntimeError(ready['error'])
    def __call__(self,image):
        with self.lock:
            self.process.stdin.write(json.dumps({'image':base64.b64encode(image).decode()})+'\n');self.process.stdin.flush()
            try:result=self.messages.get(timeout=self.timeout)
            except queue.Empty:self.close();raise TimeoutError('OCR request deadline exceeded')
            if result.get('error'):raise RuntimeError(result['error'])
            return result['texts']
    def close(self):
        if self.process.poll() is None:
            self.process.terminate()
            try:self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:self.process.kill();self.process.wait()
    def __enter__(self):return self
    def __exit__(self,*args):self.close()


def prepare_input(input_root,work,*,manifest_sha256):
    """Install pinned CPU wheels into a worker-only target, never host site-packages."""
    import platform
    if sys.version_info[:2]!=(3,13) or sys.platform!='linux' or platform.machine() not in {'x86_64','AMD64'}:
        raise RuntimeError('perception input requires Linux x86-64 CPython3.13')
    input_root=Path(input_root);work=Path(work);work.mkdir(parents=True,exist_ok=True)
    matches=[p for p in input_root.rglob('perception-input.json')
        if hashlib.sha256(p.read_bytes()).hexdigest()==manifest_sha256]
    if len(matches)!=1:raise ValueError('connect exactly one verified unfolded perception input')
    manifest=matches[0];root=manifest.parent.resolve();spec=json.loads(manifest.read_text())
    for name,expected in spec['files_sha256'].items():
        path=(root/name).resolve()
        if not path.is_relative_to(root) or hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
            raise ValueError('perception input missing/corrupt: '+name)
    site=work/'ocr-site';stamp=site/'gga-perception-installed.json'
    if not stamp.is_file() or stamp.read_text()!=manifest_sha256:
        if site.exists():raise ValueError('OCR target exists without matching install stamp; choose a fresh work directory')
        wheels=sorted((root/'wheels').glob('*.whl'))
        if len(wheels)!=len(spec['packages']):raise ValueError('perception wheel coverage differs')
        subprocess.check_call([sys.executable,'-m','pip','install','--no-index','--no-deps','--target',str(site),*[str(p) for p in wheels]])
        stamp.write_text(manifest_sha256)
    return root/spec['ocr_bundle'],site


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--serve',action='store_true');p.add_argument('--bundle',type=Path,required=True)
    p.add_argument('--site-dir',type=Path)
    args=p.parse_args()
    if args.site_dir is not None:sys.path.insert(0,str(args.site_dir.resolve()))
    try:
        engine=OfflineOCR(args.bundle);print('OCR_RESULT '+json.dumps({'ready':True}),flush=True)
        for line in sys.stdin:
            try:result={'texts':engine(base64.b64decode(json.loads(line)['image'],validate=True))}
            except Exception as error:result={'error':repr(error)}
            print('OCR_RESULT '+json.dumps(result,ensure_ascii=False),flush=True)
    except BaseException as error:print('OCR_RESULT '+json.dumps({'error':repr(error)}),flush=True);raise
