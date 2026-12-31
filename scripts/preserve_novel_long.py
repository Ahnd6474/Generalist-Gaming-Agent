"""Recover the user-stopped exact session and verify its last saved checkpoint."""
from datetime import datetime,timezone
import hashlib
import json
from pathlib import PurePosixPath
import shutil
import time
import zipfile

from scripts.prepare_novel_long import OUT
from scripts.kaggle_identity import api_for
from scripts.prepare_critic_ppo import dump


def main():
    from kagglesdk.kernels.types.kernels_api_service import ApiDownloadKernelOutputZipRequest
    proof=json.loads((OUT/'user-stop-receipt.json').read_text());api=api_for('dannyahn');out=OUT/'preserved';out.mkdir(exist_ok=True)
    if (out/'backup.json').exists():print('ALREADY_PRESERVED');return
    for attempt in range(30):
        state=json.loads(str(api.kernels_status(proof['kernel']+'/1')))
        if state['status'] in ['CANCEL_ACKNOWLEDGED','COMPLETE','CANCELLED','CANCELED']:break
        print('WAITING_FOR_STOP',state['status'],flush=True);time.sleep(20)
    else:raise RuntimeError('cancellation not yet acknowledged')
    req=ApiDownloadKernelOutputZipRequest();req.kernel_session_id=proof['session_id']
    target=out/'source-session.zip';temp=out/'source-session.zip.partial';digest=hashlib.sha256();size=0
    with api.build_kaggle_client() as client:
        response=client.kernels.kernels_api_client.download_kernel_output_zip(req);response.raise_for_status()
        try:
            with temp.open('wb') as f:
                for part in response.iter_content(1024**2):
                    size+=len(part)
                    if size>16*1024**3:raise ValueError('unexpected archive size')
                    digest.update(part);f.write(part)
                    if size%(100*1024**2)<1024**2:print('PRESERVED_BYTES',size,flush=True)
        finally:response.close()
    with zipfile.ZipFile(temp) as z:
        bad=z.testzip()
        if bad:raise ValueError('bad archive member '+bad)
        names=z.namelist();prefix='gga-novel-long-results/'
        if prefix+'latest.json' not in names:raise ValueError('saved checkpoint not yet published')
        for name in names:
            if not name.startswith(prefix) or name.endswith('/') or not name.endswith(('.json','.jsonl','.zip','.pt','.safetensors')):continue
            relative=PurePosixPath(name[len(prefix):]);p=(out/'output').joinpath(*relative.parts).resolve()
            if relative.is_absolute() or '..' in relative.parts or not p.is_relative_to((out/'output').resolve()):raise ValueError('unsafe output path')
            p.parent.mkdir(parents=True,exist_ok=True)
            with z.open(name) as src,p.open('wb') as dst:shutil.copyfileobj(src,dst)
    latest=json.loads((out/'output/latest.json').read_text());folder=out/'output'/latest['checkpoint'];cert=json.loads((folder/'checkpoint.json').read_text())
    checks={n:hashlib.sha256((folder/n).read_bytes()).hexdigest()==h for n,h in cert['files_sha256'].items()}
    if not all(checks.values()):raise ValueError('checkpoint checksum mismatch')
    temp.replace(target)
    report={'kernel':proof['kernel'],'session_id':proof['session_id'],'status':state,'archive_bytes':size,
        'archive_sha256':digest.hexdigest(),'zip_crc_verified':True,'files':len(names),'latest':latest,
        'checkpoint_file_checks':checks,'saved_at':datetime.now(timezone.utc).isoformat()}
    dump(out/'backup.json',report);print('PRESERVED_OK',json.dumps(report),flush=True)


if __name__=='__main__':main()
