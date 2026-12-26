"""Stop the exact defective collector and preserve all factual/label JSONs.

No source/checkpoint deletion. Remaining output files stay on Kaggle. A new GPU
run must wait for the verified backup certificate, not only a cancel response.
"""
from concurrent.futures import ThreadPoolExecutor,as_completed
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import time
import zipfile

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'.tools/model-tool-branch-v1/replay-repair'
PREFIX='gga-model-tool-results/'


def dump(p,v):
    p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')


def main():
    from scripts.kaggle_identity import api_for
    from scripts.kaggle_run_identity import resolve
    from scripts.fetch_ui_training_result import fetch
    from kagglesdk.kernels.types.kernels_api_service import ApiCancelKernelSessionRequest,ApiListKernelSessionOutputRequest
    OUT.mkdir(parents=True,exist_ok=True);api=api_for('flowkite')
    proof=resolve(api,'flowkite','gga-model-tool-branch-sft',2)
    if proof['session_id']!=388217720:raise ValueError('unexpected collector session')
    root=OUT.parent;state=json.loads((root/'round-state.json').read_text(encoding='utf-8'))
    if state['version']!=2 or state.get('sft_progress'):raise ValueError('collector no longer pre-SFT')
    dump(OUT/'last-observed-progress.json',state)
    status=json.loads(str(api.kernels_status(proof['kernel']+'/2')))
    if status['status']=='RUNNING':
        req=ApiCancelKernelSessionRequest();req.kernel_session_id=proof['session_id']
        with api.build_kaggle_client() as client:r=client.kernels.kernels_api_client.cancel_kernel_session(req)
        if r.error_message:raise RuntimeError(r.error_message)
        dump(OUT/'cancel-receipt.json',{**proof,'requested_at':datetime.now(timezone.utc).isoformat(),
            'reason':'Recorded85s prefixes cannot replay in105s environment; preserve data and repair exact episode budget',
            'sft_steps_observed':0,'delete_kernel_called':False})
    elif status['status'] not in {'CANCEL_ACKNOWLEDGED','CANCEL_REQUESTED','COMPLETE'}:raise ValueError(status)
    required=[PREFIX+n for n in ['before.json','correction-train.json','correction-validation.json',
        'collection-summary.json','status.json','environment.json','data-quality.json']]
    names=[];index_path=OUT/'remote-output-index.json'
    if index_path.is_file():
        saved=json.loads(index_path.read_text())
        if saved['session_id']==388217720 and saved['status']['status'] in {'CANCEL_ACKNOWLEDGED','COMPLETE'}:
            names=saved['files']
    for retry in range(60):
        if set(required)<=set(names):break
        status=json.loads(str(api.kernels_status(proof['kernel']+'/2')))
        if status['status'] not in {'CANCEL_ACKNOWLEDGED','COMPLETE'}:time.sleep(5);continue
        names=[];token=None
        with api.build_kaggle_client() as client:
            for page in range(200):
                req=ApiListKernelSessionOutputRequest();req.user_name='flowkite';req.kernel_slug='gga-model-tool-branch-sft'
                req.version_label='v2';req.page_size=100
                if token:req.page_token=token
                r=client.kernels.kernels_api_client.list_kernel_session_output(req)
                names.extend(f.file_name for f in r.files or []);token=r.next_page_token
                if not token:break
        if set(required)<=set(names):break
        print('WAITING_FOR_PRESERVED_OUTPUT',retry+1,'files',len(names),'status',status['status'],flush=True);time.sleep(10)
    else:raise RuntimeError('Written outputs not yet published; do not start replacement GPU')
    dump(OUT/'remote-output-index.json',{'session_id':388217720,'status':status,'files':names})
    selected=[n for n in names if n.startswith(PREFIX) and n.endswith('.json') and (
        '/' not in n[len(PREFIX):] or n.endswith(('/factual.json','/nodes-partial.json','/rows-live.json','/nodes-live.json','/nodes.json','/rows.json')))]
    hashes={}
    def get(name):
        relative=name[len(PREFIX):];target=(OUT/'source-v2'/relative).resolve()
        if not target.is_relative_to((OUT/'source-v2').resolve()):raise ValueError('unsafe output path')
        if target.is_file():
            json.loads(target.read_text(encoding='utf-8'))
            return name,hashlib.sha256(target.read_bytes()).hexdigest()
        for attempt in range(8):
            try:
                fetch(api,'flowkite',2,relative,target,slug='gga-model-tool-branch-sft',prefix=PREFIX)
                json.loads(target.read_text(encoding='utf-8'))
                return name,hashlib.sha256(target.read_bytes()).hexdigest()
            except Exception as error:
                if attempt==7:raise
                response=getattr(error,'response',None)
                delay=15*(attempt+1)
                if response is not None and response.status_code==429:
                    try:delay=max(delay,float(response.headers.get('Retry-After',30)))
                    except ValueError:delay=max(delay,30)
                print('READ_RETRY_WAIT',relative,'seconds',delay,flush=True)
                while delay>0:
                    time.sleep(min(delay,30));delay-=min(delay,30)
    with ThreadPoolExecutor(max_workers=1) as pool:
        futures=[pool.submit(get,n) for n in selected]
        for f in as_completed(futures):
            name,digest=f.result();hashes[name]=digest
            print('MODEL_RECORD_SAVED',len(hashes),'/',len(selected),name,flush=True)
    archive=OUT/'source-records-session388217720.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for name in selected:z.write(OUT/'source-v2'/name[len(PREFIX):],name)
    with zipfile.ZipFile(archive) as z:
        if z.testzip():raise ValueError('backup CRC failed')
    train=json.loads((OUT/'source-v2/correction-train.json').read_text())
    val=json.loads((OUT/'source-v2/correction-validation.json').read_text())
    record={'session_id':388217720,'archive':str(archive),'bytes':archive.stat().st_size,
        'sha256':hashlib.sha256(archive.read_bytes()).hexdigest(),'zip_crc_verified':True,
        'files_sha256':hashes,'factual_records':sum(n.endswith('/factual.json') for n in selected),
        'train_rows_preserved':len(train),'validation_rows_preserved':len(val),
        'scope':'all published factual prefixes, top-level reports and node/label JSONs; other outputs remain on Kaggle'}
    dump(OUT/'backup.json',record)
    print('MODEL_TOOL_BACKUP_VERIFIED',json.dumps({k:v for k,v in record.items() if k!='files_sha256'}),flush=True)


if __name__=='__main__':main()
