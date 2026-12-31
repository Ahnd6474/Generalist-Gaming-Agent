"""API-only dannyahn readiness run followed by one guarded official submission."""
from datetime import datetime,timezone
import hashlib
import json
import time

from scripts.prepare_policy1247_official import ROOT,OUT,KERNEL,DATASET


def dump(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def run():
    from scripts.kaggle_identity import api_for
    api=api_for()
    if api.config_values.get('username')!='dannyahn':raise RuntimeError('dannyahn required; no account fallback')
    deploy=json.loads((OUT/'deployment.json').read_text())
    if deploy['kernel']!=KERNEL or deploy['dataset']!=DATASET or deploy['policy']!=1247:raise ValueError('wrong deployment')
    nb=OUT/'deploy'/deploy['notebook_name']
    if sha(nb)!=deploy['notebook_sha256'] or sha(OUT/'upload/policy1247-submission.zip')!=deploy['zip_sha256']:
        raise ValueError('prepared artifacts changed')
    evidence=json.loads((ROOT/'.tools/official-relay-check/result-official-policy1247-dannyahn-v1.json').read_text())
    if evidence['manifest_sha256']!=deploy['package_manifest_sha256'] or len(evidence['actions'])!=20 or not evidence['ping_after_error']:
        raise ValueError('exact-package CPU relay check required')
    dump(OUT/'cpu-preflight.json',evidence)
    receipt=OUT/'run-upload.json'
    if not receipt.exists():
        limits=api.competition_get_submission_limits('generalist-gaming-agent')
        if limits.num_allowed_now<1:raise RuntimeError('no official submission allowance; stop before GPU launch')
        quota=json.loads(str(api.quota_view()));dump(OUT/'quota-at-launch.json',quota)
        q=quota['gpuQuota'];seconds=lambda x:float(x.rstrip('s'))
        if seconds(q['totalTimeAllowed'])-seconds(q['timeUsed'])-seconds(q.get('timeReserved','0s'))<1800:
            raise RuntimeError('insufficient unreserved quota for readiness run')
        if not (OUT/'dataset-upload.json').exists():
            if (OUT/'dataset-upload-intent.json').exists():raise RuntimeError('ambiguous dataset upload; inspect, never repeat blindly')
            dump(OUT/'dataset-upload-intent.json',{'dataset':DATASET,'zip_sha256':deploy['zip_sha256']})
            response=api.dataset_create_new(str(OUT/'upload'),public=False,quiet=True,convert_to_csv=False)
            if getattr(response,'error',None):raise RuntimeError(response.error)
            dump(OUT/'dataset-upload.json',{'dataset':DATASET,'url':response.url,'private':True})
            print('POLICY1247_DATASET_UPLOADED',response.url,flush=True)
        deadline=time.monotonic()+1800
        while True:
            try:
                if str(api.dataset_status(DATASET))=='ready':break
            except Exception as error:
                if getattr(getattr(error,'response',None),'status_code',None) not in {403,429}:raise
            if time.monotonic()>deadline:raise TimeoutError('dataset processing pending; no notebook launch')
            time.sleep(15)
        if (OUT/'launch-intent.json').exists():raise RuntimeError('ambiguous notebook launch; inspect, never repeat blindly')
        try:exists=api.kernels_status(KERNEL)
        except ValueError:exists=None
        if exists is not None:raise RuntimeError('new kernel already exists; inspect before launching')
        dump(OUT/'launch-intent.json',{'kernel':KERNEL,'budget_seconds':1800,'requested_at':datetime.now(timezone.utc).isoformat()})
        response=api.kernels_push(str(OUT/'deploy'),timeout='1800',acc='NvidiaRtxPro6000')
        if response.error:raise RuntimeError(response.error)
        dump(receipt,{'kernel':KERNEL,'url':response.url,'version':response.version_number,'policy':1247,
            'gpu':'NvidiaRtxPro6000','internet':False,'account':'dannyahn','purpose':'readiness before separate official submission'})
        print('POLICY1247_READINESS_LAUNCHED',json.dumps(json.loads(receipt.read_text())),flush=True)
    saved=json.loads(receipt.read_text());version=saved['version']
    published=OUT/'published';published.mkdir(exist_ok=True)
    if not list(published.glob('*.ipynb')):
        api.kernels_pull(KERNEL+'/'+str(version),str(published),metadata=True,quiet=True)
    # This gate uses the exact published version, main+skill GPU readiness and
    # an idempotent submission intent/receipt. It never submits a placeholder as a score.
    import scripts.submit_and_watch_official as watch
    watch.KERNEL=KERNEL;watch.VERSION=version
    return watch.run(OUT,12)


if __name__=='__main__':
    try:raise SystemExit(run())
    except Exception as error:
        dump(OUT/'automation-error.json',{'type':type(error).__name__,'reason':str(error).split('https://')[0][:500],
            'automatic_mutation_retry':False});raise
