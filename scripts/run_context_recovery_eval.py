"""One private, API-only policy1194 evaluation; no optimizer or PPO."""
from datetime import datetime,timezone
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.prepare_context_recovery_eval import OUT,KERNEL,dump


def submit():
    from scripts.kaggle_identity import api_for
    import scripts.run_human_mixed_sft as runner
    runner.OUT=OUT;d=runner.validate();api=api_for('flowkite')
    if (OUT/'run-upload.json').exists():print('EXISTING_SUBMISSION',json.loads((OUT/'run-upload.json').read_text()));return
    try:state=json.loads(str(api.kernels_status(KERNEL)))
    except ValueError:state=None
    if d.get('expected_prior_version'):
        state=json.loads(str(api.kernels_status(KERNEL+'/'+str(d['expected_prior_version']))))
        if state.get('status') not in {'ERROR','CANCELLED','COMPLETE'}:raise RuntimeError('prior revision still active')
    elif state is not None:raise RuntimeError('target slug already exists; no duplicate execution')
    proof=json.loads((OUT/'preflight.json').read_text())
    if not proof['isolated_worker_startup_passed']:raise ValueError('isolated worker required')
    budget=d['config']['max_seconds'];quota=json.loads(str(api.quota_view()));dump(OUT/'quota-at-launch.json',quota)
    q=quota['gpuQuota'];seconds=lambda x:float(x.rstrip('s'))
    if seconds(q['totalTimeAllowed'])-seconds(q['timeUsed'])-seconds(q.get('timeReserved','0s'))<budget:raise RuntimeError('insufficient GPU quota')
    if not (OUT/'dataset-upload.json').exists():
        if (OUT/'dataset-upload-intent.json').exists():raise RuntimeError('ambiguous Dataset upload; inspect before retry')
        dump(OUT/'dataset-upload-intent.json',{'dataset':d['dataset'],'archive_sha256':d['human_archive_sha256']})
        result=api.dataset_create_new(d['upload_directory'],public=False,quiet=True,convert_to_csv=False)
        if getattr(result,'error',None):raise RuntimeError(result.error)
        dump(OUT/'dataset-upload.json',{'dataset':d['dataset'],'url':result.url,'private':True});print('RECOVERY_DATASET_UPLOADED',result.url,flush=True)
    start=time.monotonic()
    while True:
        try:
            if str(api.dataset_status(d['dataset']))=='ready':break
        except Exception as error:
            if getattr(getattr(error,'response',None),'status_code',None) not in {403,429}:raise
        if time.monotonic()-start>1800:raise TimeoutError('Dataset still processing; notebook not submitted')
        print('RECOVERY_INPUT_PROCESSING',flush=True);time.sleep(15)
    if (OUT/'launch-intent.json').exists():raise RuntimeError('ambiguous notebook launch; inspect before retry')
    dump(OUT/'launch-intent.json',{'kernel':KERNEL,'at':datetime.now(timezone.utc).isoformat(),'budget_seconds':budget})
    result=api.kernels_push(str(OUT/'deploy'),timeout=str(budget),acc='NvidiaRtxPro6000')
    if result.error:raise RuntimeError(result.error)
    receipt={'kernel':KERNEL,'url':result.url,'version':result.version_number,'submitted_at':datetime.now(timezone.utc).isoformat(),
        'max_seconds':budget,'gpu':'NvidiaRtxPro6000','internet':False,'training':False,'ppo_enabled':False,'policy':1194}
    dump(OUT/'run-upload.json',receipt);print('CONTEXT_RECOVERY_SUBMITTED',json.dumps(receipt),flush=True)


if __name__=='__main__':
    if '--revision3' in sys.argv:OUT=ROOT/'.tools/context-recovery-v3'
    if '--revision2' in sys.argv:OUT=ROOT/'.tools/context-recovery-v2'
    submit()
