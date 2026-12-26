"""Retrieve owned, finished training logs only; never start a GPU job."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
SOURCES=[('source','dannyahn/gga-grounded-correction-sft-ppo','gga-grounded-results'),
         ('budget','dannyahn/gga-grounded-budget-continuation','gga-grounded-budget-results')]


def fetch(out):
    from kaggle.api.kaggle_api_extended import KaggleApi
    from kagglesdk.kernels.types.kernels_api_service import ApiListKernelSessionOutputRequest
    import requests
    from concurrent.futures import ThreadPoolExecutor
    out=out.resolve()
    if not out.is_relative_to(ROOT):raise ValueError('project output required')
    api=KaggleApi();api.authenticate();manifest=[]
    for label,kernel,prefix in SOURCES:
        status=str(api.kernels_status(kernel+'/1').status)
        if not status.endswith(('.COMPLETE','.CANCEL_ACKNOWLEDGED')):raise ValueError('immutable outputs required')
        files=[];token=None
        with api.build_kaggle_client() as client:
            for _ in range(1000):
                req=ApiListKernelSessionOutputRequest();req.user_name='dannyahn';req.kernel_slug=kernel.split('/')[1]
                req.version_label=api._kernel_version_label('1');req.page_size=200
                if token:req.page_token=token
                result=client.kernels.kernels_api_client.list_kernel_session_output(req)
                for item in result.files or []:
                    name=item.file_name
                    if not name.startswith(prefix+'/'):continue
                    relative=name[len(prefix)+1:]
                    if relative=='correction-collection.json' or (relative.endswith('/factual.json') and
                        relative.startswith(('public-demonstrations/','correction-data/','ppo-data/'))):
                        files.append((relative,item.url))
                token=result.next_page_token
                if not token:break
        def download(item):
            relative,url=item;path=(out/label/relative).resolve()
            if not path.is_relative_to(out/label):raise ValueError('unsafe output path')
            if not path.is_file():
                path.parent.mkdir(parents=True,exist_ok=True);temporary=path.with_suffix('.partial')
                size=0
                with requests.get(url,timeout=180,stream=True) as response:
                    response.raise_for_status()
                    with temporary.open('wb') as stream:
                        for block in response.iter_content(1024*1024):
                            size+=len(block)
                            if size>128*1024**2:raise ValueError('single log exceeds128MiB bound')
                            stream.write(block)
                json.loads(temporary.read_text(encoding='utf-8'))
                temporary.replace(path)
            return {'file':path.relative_to(out).as_posix(),'bytes':path.stat().st_size,
                'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'kernel':kernel,'version':1,'status':status}
        with ThreadPoolExecutor(max_workers=3) as pool:
            for record in pool.map(download,files):
                manifest.append(record);print('RECORD_FETCHED',record['file'],record['bytes'],flush=True)
    out.mkdir(parents=True,exist_ok=True)
    (out/'retrieval.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    print('RECORDS_READY',len(manifest),'bytes',sum(r['bytes'] for r in manifest),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,default=ROOT/'.tools/record-reuse-v1')
    fetch(parser.parse_args().out)
