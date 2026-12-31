"""Bounded named-file recovery; never restart a failed multi-GB ZIP stream."""
from concurrent.futures import ThreadPoolExecutor,as_completed
from datetime import datetime,timezone
import json
import time
import zipfile

from scripts.prepare_novel_long import OUT
from scripts.prepare_critic_ppo import dump,sha
from scripts.kaggle_identity import api_for
from scripts.fetch_ui_training_result import fetch


def main():
    from kagglesdk.kernels.types.kernels_api_service import ApiListKernelSessionOutputRequest
    proof=json.loads((OUT/'user-stop-receipt.json').read_text());api=api_for('dannyahn');root=OUT/'preserved';root.mkdir(exist_ok=True)
    state=json.loads(str(api.kernels_status(proof['kernel']+'/1')))
    if state['status'] not in ['CANCEL_ACKNOWLEDGED','COMPLETE']:raise ValueError('source not stopped')
    prefix='gga-novel-long-results/';names=[];token=None
    with api.build_kaggle_client() as client:
        while True:
            req=ApiListKernelSessionOutputRequest();req.user_name='dannyahn';req.kernel_slug='gga-novel-region-skill-long-sft';req.version_label='v1';req.page_size=100
            if token:req.page_token=token
            r=client.kernels.kernels_api_client.list_kernel_session_output(req);names.extend(f.file_name for f in r.files or []);token=r.next_page_token
            if not token:break
    dump(root/'remote-index.json',{'session_id':proof['session_id'],'status':state,'files':names})
    def get(name,digest=None):
        path=(root/'output'/name).resolve()
        if not path.is_relative_to((root/'output').resolve()):raise ValueError('unsafe output member')
        if path.exists() and digest is None:return path
        for retry in range(4):
            try:
                fetch(api,'dannyahn',1,name,path,digest,slug='gga-novel-region-skill-long-sft',prefix=prefix);return path
            except Exception:
                if retry==3:raise
                time.sleep(5*(retry+1))
    latest=json.loads(get('latest.json').read_text());folders=[latest['checkpoint']]
    if prefix+'checkpoints/long-0600/checkpoint.json' in names:folders.append('checkpoints/long-0600')
    files=[n[len(prefix):] for n in names if n.startswith(prefix) and not '/checkpoints/' in n and n.endswith(('.json','.jsonl','.zip'))]
    certificates={}
    for folder in dict.fromkeys(folders):
        cert=json.loads(get(folder+'/checkpoint.json').read_text());certificates[folder]=cert
        for name,digest in cert['files_sha256'].items():
            get(folder+'/'+name,digest)
        print('CHECKPOINT_RECOVERED',folder,len(cert['files_sha256']),flush=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs={pool.submit(get,n):n for n in files}
        for i,f in enumerate(as_completed(jobs),1):
            f.result()
            if i%20==0:print('DATA_RECOVERED',i,'/',len(files),flush=True)
    checks={folder:{name:sha(root/'output'/folder/name)==digest for name,digest in c['files_sha256'].items()} for folder,c in certificates.items()}
    if not all(all(v.values()) for v in checks.values()):raise ValueError('checkpoint checksum mismatch')
    p=root/'output/training-audit.zip'
    if p.exists():
        with zipfile.ZipFile(p) as z:
            if z.testzip():raise ValueError('audit ZIP CRC failed')
    report={'kernel':proof['kernel'],'session_id':proof['session_id'],'status':state,'latest':latest,
        'checkpoint_file_checks':checks,'data_files_recovered':len(files),'remote_files_indexed':len(names),
        'all_remote_outputs_retained':True,'scope':'latest and600 checkpoints plus all JSON/JSONL/audit archives; image files remain in indexed Kaggle outputs',
        'saved_at':datetime.now(timezone.utc).isoformat()}
    dump(root/'backup.json',report);print('RECOVERY_VERIFIED',json.dumps(report),flush=True)


if __name__=='__main__':main()
