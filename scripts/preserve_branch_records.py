"""Preserve every published factual prefix and required report by named API reads."""
from concurrent.futures import ThreadPoolExecutor,as_completed
import hashlib
import json
from pathlib import Path
import sys
import zipfile

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))


def main():
    from scripts.kaggle_identity import api_for
    from scripts.fetch_ui_training_result import fetch
    from kagglesdk.kernels.types.kernels_api_service import ApiListKernelSessionOutputRequest
    root=ROOT/'.tools/branch-sft-recovery-v1';api=api_for('flowkite');out=root/'source';out.mkdir(exist_ok=True)
    proof=json.loads((root/'source-cancel-receipt.json').read_text())
    if proof['session_id']!=388064506 or not proof['log_identity_verified']:raise ValueError('wrong source session')
    prefix='gga-branch-sft-results/';names=[];token=None
    with api.build_kaggle_client() as client:
        for page in range(200):
            req=ApiListKernelSessionOutputRequest();req.user_name='flowkite';req.kernel_slug='gga-failure-branch-sft'
            req.version_label=api._kernel_version_label('2');req.page_size=100
            if token:req.page_token=token
            response=client.kernels.kernels_api_client.list_kernel_session_output(req)
            names.extend(f.file_name for f in response.files or []);token=response.next_page_token
            print('SOURCE_INDEX_PAGE',page+1,'files',len(names),flush=True)
            if not token:break
        else:raise ValueError('source index unexpectedly large')
    (root/'preserved-remote-output-index.json').write_text(json.dumps({'session_id':388064506,'files':names},indent=2)+'\n')
    facts=[n for n in names if n.startswith(prefix+'collection/') and n.endswith('/factual.json')]
    required=[prefix+name for name in ['before.json','correction-train.json','correction-validation.json','collection-summary.json','status.json','environment.json']]
    if not facts or not set(required)<=set(names):raise ValueError('published source lacks required play records/reports')
    selected=sorted(set(required+facts));digests={}
    def download(name):
        relative=name[len(prefix):];target=(out/relative).resolve()
        if not target.is_relative_to(out.resolve()):raise ValueError('unsafe output path')
        for attempt in range(3):
            try:
                fetch(api,'flowkite',2,relative,target,slug='gga-failure-branch-sft',prefix=prefix)
                data=target.read_bytes();json.loads(data)
                return name,hashlib.sha256(data).hexdigest()
            except Exception:
                if attempt==2:raise
    with ThreadPoolExecutor(max_workers=4) as executor:
        futures=[executor.submit(download,name) for name in selected]
        for future in as_completed(futures):
            name,digest=future.result();digests[name]=digest
            print('SOURCE_RECORD_SAVED',len(digests),'/',len(selected),name,flush=True)
    archive=root/'source-records-session388064506.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for name in selected:z.write(out/name[len(prefix):],name)
    with zipfile.ZipFile(archive) as z:
        if z.testzip():raise ValueError('preserved record archive CRC failed')
    record={'session_id':388064506,'archive':str(archive),'sha256':hashlib.sha256(archive.read_bytes()).hexdigest(),
        'bytes':archive.stat().st_size,'file_count':len(selected),'factual_records':len(facts),'zip_crc_verified':True,
        'scope':'all published factual prefixes and required reports; all other outputs remain on Kaggle',
        'remote_output_files':len(names),'files_sha256':digests}
    (root/'source-backup.json').write_text(json.dumps(record,indent=2)+'\n')
    print('SOURCE_RECORD_BACKUP_VERIFIED',json.dumps({k:v for k,v in record.items() if k!='files_sha256'}),flush=True)


if __name__=='__main__':main()
