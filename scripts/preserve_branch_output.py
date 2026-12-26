"""Back up the exact authorized source session ZIP through the public API."""
import hashlib
import json
from pathlib import Path
import sys
import zipfile

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))


def main():
    from scripts.kaggle_identity import api_for
    from kagglesdk.kernels.types.kernels_api_service import ApiDownloadKernelOutputZipRequest
    out=ROOT/'.tools/branch-sft-recovery-v1'
    proof=json.loads((out/'source-cancel-receipt.json').read_text())
    if (proof['kernel'],proof['version'],proof['session_id'])!=('flowkite/gga-failure-branch-sft',2,388064506) or not proof['log_identity_verified']:
        raise ValueError('exact stopped source identity required')
    api=api_for('flowkite');req=ApiDownloadKernelOutputZipRequest();req.kernel_session_id=proof['session_id']
    target=out/'source-session388064506.zip';partial=target.with_suffix('.zip.partial')
    digest=hashlib.sha256();size=0;next_report=50*1024**2
    with api.build_kaggle_client() as client:
        response=client.kernels.kernels_api_client.download_kernel_output_zip(req)
        response.raise_for_status()
        try:
            with partial.open('wb') as stream:
                for block in response.iter_content(1024**2):
                    size+=len(block)
                    if size>32*1024**3:raise ValueError('unexpected output archive size; partial retained')
                    stream.write(block);digest.update(block)
                    if size>=next_report:
                        print('SOURCE_BACKUP_BYTES',size,flush=True);next_report+=50*1024**2
        finally:response.close()
    with zipfile.ZipFile(partial) as archive:
        names=archive.namelist()
        required=['gga-branch-sft-results/'+name for name in ['before.json','correction-train.json','correction-validation.json','collection-summary.json']]
        if not all(name in names for name in required):raise ValueError('source backup lacks required collection files')
        bad=archive.testzip()
        if bad:raise ValueError('corrupt archived member: '+bad)
        facts=[n for n in names if n.startswith('gga-branch-sft-results/collection/') and n.endswith('/factual.json')]
        if not facts:raise ValueError('source backup lacks factual play records')
    partial.replace(target)
    record={'session_id':proof['session_id'],'archive':str(target),'sha256':digest.hexdigest(),
            'bytes':size,'file_count':len(names),'factual_records':len(facts),'zip_crc_verified':True}
    (out/'source-backup.json').write_text(json.dumps(record,indent=2)+'\n')
    print('SOURCE_BACKUP_VERIFIED',json.dumps(record),flush=True)


if __name__=='__main__':main()
