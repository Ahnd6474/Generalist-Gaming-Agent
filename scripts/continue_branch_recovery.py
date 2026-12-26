"""Wait for preserved v2 outputs, launch one verified recovery, retain SFT results."""
from datetime import datetime,timezone
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.prepare_branch_recovery import OUT,SOURCE_KERNEL,KERNEL,build,retrieve_certificate,snapshot_from_backup,sha
from scripts.kaggle_identity import api_for
from scripts.watch_branch_sft_round import monitor,dump


def state(phase,**values):
    value={'phase':phase,'checked_at':datetime.now(timezone.utc).isoformat(),'ppo_enabled':False,'continuation_mode':'policy',**values}
    dump(OUT/'continuation-state.json',value);print('BRANCH_RECOVERY_STATE',json.dumps(value),flush=True)


def validate_local():
    tests=json.loads((OUT/'validation.json').read_text())
    if not tests.get('passed'):raise ValueError('recovery regression checks not passed')
    for name,expected in tests['code_sha256'].items():
        if sha(ROOT/'kaggle'/name)!=expected:raise ValueError('regression checks stale: '+name)
    proof=json.loads((OUT/'policy-browser-smoke/result.json').read_text())
    if proof['root_corrections']<1 or proof.get('training_clock_rate')!=3:
        raise ValueError('accelerated actual-browser root-label smoke required')
    if proof.get('factual_training_clock_rate')!=1:
        raise ValueError('reuse of original-clock factual into accelerated forks must pass')
    if proof.get('continuation_source')!='policy':
        raise ValueError('current-policy continuation browser path must pass')
    for name,expected in proof['code_sha256'].items():
        if sha(ROOT/'kaggle'/name)!=expected:raise ValueError('browser smoke stale: '+name)
    candidates=json.loads((OUT/'candidate-probe.json').read_text())['probes']
    if any(r['distinct_proposals']<4 for r in candidates):raise ValueError('initial candidate coverage still insufficient')
    clock=json.loads((OUT/'clock-parity.json').read_text())
    if len(clock['verified_games'])<1:raise ValueError('no accelerated game passed exact parity')


def main():
    OUT.mkdir(parents=True,exist_ok=True);api=api_for('flowkite')
    receipt=OUT/'run-upload.json'
    if receipt.exists():
        saved=json.loads(receipt.read_text())
        monitor(api,OUT,saved['version'],slug='gga-branch-recovery-sft',prefix='gga-branch-recovery-results/')
        return
    validate_local();until=time.monotonic()+6*3600
    while True:
        status=json.loads(str(api.kernels_status(SOURCE_KERNEL)))
        state('waiting-for-source-output',source=SOURCE_KERNEL,kernel_status=status,
              reason='retain current collection before attaching immutable output to the recovery')
        if status.get('status')=='COMPLETE':break
        if status.get('status') in {'CANCEL_ACKNOWLEDGED','CANCELLED','CANCELED'} and (OUT/'source-cancel-receipt.json').is_file():break
        if status.get('status')=='CANCEL_REQUESTED':
            time.sleep(10);continue
        if status.get('status') not in {'RUNNING','QUEUED'}:raise RuntimeError('source did not publish complete output')
        if time.monotonic()>until:raise TimeoutError('source still running; no duplicate GPU launched')
        time.sleep(60)
    if (OUT/'source-cancel-receipt.json').is_file():
        backup_deadline=time.monotonic()+3600
        while not (OUT/'source-backup.json').is_file():
            state('waiting-for-preserved-backup',source=SOURCE_KERNEL,kernel_status=status)
            if time.monotonic()>backup_deadline:raise TimeoutError('verified source backup not ready; GPU not launched')
            time.sleep(10)
        certificate=snapshot_from_backup()
        dataset_receipt=OUT/'snapshot-dataset-upload.json'
        if not dataset_receipt.exists():
            result=api.dataset_create_new(str(OUT/'reuse-upload'),public=False,quiet=True,convert_to_csv=False)
            if getattr(result,'error',None):raise RuntimeError(str(result.error))
            dump(dataset_receipt,{'url':result.url,'dataset':certificate['snapshot_dataset'],
                                  'source_archive_sha256':certificate['reuse_archive_sha256']})
        ready_deadline=time.monotonic()+1800
        while True:
            try:
                if str(api.dataset_status(certificate['snapshot_dataset']))=='ready':break
            except Exception as error:
                if getattr(getattr(error,'response',None),'status_code',None)!=403:raise
            if time.monotonic()>ready_deadline:raise TimeoutError('source record snapshot still processing')
            state('waiting-for-record-snapshot',dataset=certificate['snapshot_dataset'])
            time.sleep(10)
    else:certificate=retrieve_certificate(api)
    validate_local();prepared=build(certificate)
    state('prepared-from-published-source',source=SOURCE_KERNEL,source_files=certificate['files_sha256'])
    intent=OUT/'launch-intent.json'
    if intent.exists():raise RuntimeError('ambiguous launch exists; inspect before retrying')
    dump(intent,{'kernel':KERNEL,'source':SOURCE_KERNEL,'requested_at':datetime.now(timezone.utc).isoformat(),
                 'notebook_sha256':prepared['notebook_sha256'],'automatic_duplicate_retry':False})
    result=api.kernels_push(str(OUT/'deploy'),timeout='39600',acc='NvidiaRtxPro6000')
    if result.error:raise RuntimeError(result.error)
    dump(receipt,{'url':result.url,'version':result.version_number,'source':SOURCE_KERNEL,
                  'ppo_enabled':False,'sft_optimizer_observed':False})
    state('launched',url=result.url,version=result.version_number,source=SOURCE_KERNEL)
    monitor(api,OUT,result.version_number,slug='gga-branch-recovery-sft',prefix='gga-branch-recovery-results/')


if __name__=='__main__':
    try:main()
    except Exception as error:
        state('blocked',error_type=type(error).__name__,reason=str(error).split('https://')[0][:500])
        raise SystemExit(1)
