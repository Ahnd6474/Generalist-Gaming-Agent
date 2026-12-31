"""Exactly-once private SFT experiment deployment via the existing API profile."""
from datetime import datetime,timezone
import json
import time

from scripts.kaggle_identity import api_for
from scripts.prepare_human_repair import OUT
from scripts.prepare_critic_ppo import dump,sha
from scripts.notebook_source_archive import embedded_sources


def submit(out=None):
    if out is None:out=OUT
    # Allow the independently frozen new-skill experiment to use this exact-once
    # transport; never mutate or reinterpret a previous experiment's receipt.
    experiment_out=out
    return _submit(experiment_out)


def _submit(OUT):
    d=json.loads((OUT/'deployment.json').read_text());proof=json.loads((OUT/'preflight.json').read_text())
    nb=OUT/'deploy'/d['notebook_name'];metadata=json.loads((OUT/'deploy/kernel-metadata.json').read_text())
    if not proof['passed'] or not proof['isolated_worker_startup_passed'] or not proof['cpu_image_grid_token_check'] or not proof['gpu_processor_check_before_updates'] or d['ppo_enabled'] is not False:raise ValueError('verified SFT-only preflight required')
    if sha(nb)!=d['notebook_sha256'] or proof['notebook_sha256']!=d['notebook_sha256']:raise ValueError('notebook changed after preflight')
    import hashlib
    sources=embedded_sources(json.loads(nb.read_text()))
    if any(hashlib.sha256(sources[n].encode()).hexdigest()!=h for n,h in d['source_files_sha256'].items()):raise ValueError('embedded source changed')
    if sha(d['human_archive_path'])!=d['human_archive_sha256']:raise ValueError('Input archive changed')
    if metadata.get('enable_internet') is not False or metadata.get('machine_shape')!='NvidiaRtxPro6000' or 'generalist-gaming-agent' not in metadata.get('competition_sources',[]):raise ValueError('preserve offline competition-linked approved GPU')
    if (OUT/'run-upload.json').exists():print('EXISTING_SUBMISSION',json.loads((OUT/'run-upload.json').read_text()));return
    api=api_for('dannyahn');q=json.loads(str(api.quota_view()));dump(OUT/'quota-at-launch.json',q)
    gpu=q['gpuQuota'];seconds=lambda s:float(s.rstrip('s'))
    if seconds(gpu['totalTimeAllowed'])-seconds(gpu['timeUsed'])-seconds(gpu.get('timeReserved','0s'))<d['config']['max_seconds']:raise RuntimeError('insufficient GPU quota; no launch')
    if not (OUT/'dataset-upload.json').exists():
        if (OUT/'dataset-upload-intent.json').exists():raise RuntimeError('ambiguous previous dataset upload; inspect before retry')
        dump(OUT/'dataset-upload-intent.json',{'dataset':d['dataset'],'archive_sha256':d['human_archive_sha256']})
        result=api.dataset_create_new(d['upload_directory'],public=False,quiet=True,convert_to_csv=False)
        if getattr(result,'error',None):raise RuntimeError(result.error)
        dump(OUT/'dataset-upload.json',{'dataset':d['dataset'],'url':result.url,'private':True})
        print('HUMAN_REPAIR_INPUT_UPLOADED',result.url,flush=True)
    started=time.monotonic()
    while True:
        pending=[]
        for name in d['required_datasets']:
            try:ready=str(api.dataset_status(name))=='ready'
            except Exception as error:
                if getattr(getattr(error,'response',None),'status_code',None) not in {403,429,503}:raise
                ready=False
            if not ready:pending.append(name)
        if not pending:break
        if time.monotonic()-started>1800:raise TimeoutError('Input processing; notebook not submitted')
        print('HUMAN_REPAIR_INPUT_PROCESSING',pending,flush=True);time.sleep(15)
    if (OUT/'launch-intent.json').exists():raise RuntimeError('ambiguous previous notebook launch; inspect exact API version')
    dump(OUT/'launch-intent.json',{'kernel':d['kernel'],'at':datetime.now(timezone.utc).isoformat(),'ppo_enabled':False})
    result=api.kernels_push(str(OUT/'deploy'),timeout=str(d['config']['max_seconds']),acc='NvidiaRtxPro6000')
    if result.error:raise RuntimeError(result.error)
    receipt={'kernel':d['kernel'],'profile':'dannyahn','url':result.url,'version':result.version_number,
        'submitted_at':datetime.now(timezone.utc).isoformat(),'max_seconds':d['config']['max_seconds'],
        'gpu':'NvidiaRtxPro6000','internet':False,'ppo_enabled':False,'initial_policy':d['initial_policy'],
        'sft_config':{k:d['config'][k] for k in ['human_repair_steps','novel_sft_steps','chain_sft_steps'] if k in d['config']},'training_observed':False}
    dump(OUT/'run-upload.json',receipt);print('HUMAN_REPAIR_SUBMITTED',json.dumps(receipt),flush=True)


if __name__=='__main__':submit()
