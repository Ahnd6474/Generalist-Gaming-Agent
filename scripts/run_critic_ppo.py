"""Exactly-once API deployment; no browser or duplicate GPU execution."""
from datetime import datetime,timezone
import hashlib
import json
import sys
import time
from scripts.prepare_critic_ppo import ROOT,OUT,sha,dump


def submit():
    from scripts.kaggle_identity import api_for
    d=json.loads((OUT/'deployment.json').read_text());proof=json.loads((OUT/'preflight.json').read_text())
    if d.get('control_evaluation_pending'):raise ValueError('pending-control draft may not launch; rebuild after paired evaluation')
    nb=OUT/'deploy'/d['notebook_name']
    metadata=json.loads((OUT/'deploy/kernel-metadata.json').read_text())
    if 'generalist-gaming-agent' not in metadata.get('competition_sources',[]) or metadata.get('enable_internet') is not False:
        raise ValueError('competition-linked Internet-OFF notebook required for approved competition GPU')
    if metadata.get('machine_shape')!='NvidiaRtxPro6000':raise ValueError('preserve approved RTX Pro6000 request')
    if not proof['passed'] or not proof['isolated_worker_startup_passed'] or not d['ppo_enabled']:raise ValueError('PPO preflight required')
    if sha(nb)!=d['notebook_sha256'] or proof['notebook_sha256']!=d['notebook_sha256']:raise ValueError('notebook changed')
    if sha(d['human_archive_path'])!=d['human_archive_sha256']:raise ValueError('Input changed')
    from scripts.notebook_source_archive import embedded_sources
    sources=embedded_sources(json.loads(nb.read_text()))
    if any(hashlib.sha256(sources[n].encode()).hexdigest()!=digest for n,digest in d['source_files_sha256'].items()):raise ValueError('embedded source changed')
    if (OUT/'run-upload.json').exists():print('EXISTING_PPO_SUBMISSION',json.loads((OUT/'run-upload.json').read_text()));return
    profile=d.get('profile','flowkite');kernel=d['kernel'];api=api_for(profile)
    try:state=json.loads(str(api.kernels_status(kernel)))
    except ValueError:state=None
    if d.get('expected_prior_version'):
        previous=json.loads(str(api.kernels_status(kernel+'/'+str(d['expected_prior_version']))))
        if previous.get('status') not in {'ERROR','CANCELLED','CANCELED','CANCEL_ACKNOWLEDGED','COMPLETE'}:raise ValueError('prior version still active: '+str(previous))
    elif state is not None:raise ValueError('target slug already exists; inspect before duplicate launch')
    budget=d['config']['max_seconds'];quota=json.loads(str(api.quota_view()));dump(OUT/'quota-at-launch.json',quota)
    q=quota['gpuQuota'];seconds=lambda v:float(v.rstrip('s'))
    if seconds(q['totalTimeAllowed'])-seconds(q['timeUsed'])-seconds(q.get('timeReserved','0s'))<budget:raise RuntimeError('insufficient remaining GPU quota')
    if not (OUT/'dataset-upload.json').exists():
        if (OUT/'dataset-upload-intent.json').exists():raise RuntimeError('ambiguous prior Input upload; inspect before retry')
        dump(OUT/'dataset-upload-intent.json',{'dataset':d['dataset'],'archive_sha256':d['human_archive_sha256']})
        result=api.dataset_create_new(d['upload_directory'],public=False,quiet=True,convert_to_csv=False)
        if getattr(result,'error',None):raise RuntimeError(result.error)
        dump(OUT/'dataset-upload.json',{'dataset':d['dataset'],'url':result.url,'private':True})
        print('CRITIC_PPO_INPUT_UPLOADED',result.url,flush=True)
    start=time.monotonic()
    while True:
        try:
            if str(api.dataset_status(d['dataset']))=='ready':break
        except Exception as error:
            if getattr(getattr(error,'response',None),'status_code',None) not in {403,429}:raise
        if time.monotonic()-start>1800:raise TimeoutError('Input processing; no GPU execution submitted')
        print('PPO_INPUT_PROCESSING',flush=True);time.sleep(15)
    if (OUT/'launch-intent.json').exists():
        rejected=OUT/'launch-rejection.json'
        if '--retry-rejected' not in sys.argv or not rejected.is_file():raise RuntimeError('ambiguous prior launch; inspect exact API version before retry')
        error=json.loads(rejected.read_text())
        detail=json.loads(error.get('response','{}')).get('error',{})
        if detail.get('code')!=400 or 'source must be less than' not in detail.get('message',''):
            raise RuntimeError('retry only the identified source-size rejection')
        try:api.kernels_status(kernel+'/'+str(d['expected_version']))
        except Exception as exc:
            response=getattr(exc,'response',None)
            if response is None or response.status_code!=404:raise
        else:raise RuntimeError('target version exists; no duplicate retry')
        dump(OUT/'verified-retry.json',{'previous_intent':json.loads((OUT/'launch-intent.json').read_text()),
            'rejection':detail,'target_version_absent':d['expected_version'],
            'notebook_sha256':d['notebook_sha256'],'source_size_fixed_without_changing_embedded_modules':True})
    start=time.monotonic()
    while True:
        pending=[dataset for dataset in d.get('required_datasets',[]) if str(api.dataset_status(dataset))!='ready']
        if not pending:break
        if time.monotonic()-start>1800:raise TimeoutError('offline assets still processing; no GPU launch: '+str(pending))
        print('PPO_OFFLINE_INPUT_PROCESSING',pending,flush=True);time.sleep(15)
    dump(OUT/'launch-intent.json',{'kernel':kernel,'at':datetime.now(timezone.utc).isoformat(),'budget_seconds':budget})
    result=api.kernels_push(str(OUT/'deploy'),timeout=str(budget),acc='NvidiaRtxPro6000')
    if result.error:raise RuntimeError(result.error)
    receipt={'kernel':kernel,'profile':profile,'url':result.url,'version':result.version_number,'submitted_at':datetime.now(timezone.utc).isoformat(),
        'max_seconds':budget,'gpu':'NvidiaRtxPro6000','internet':False,'training':True,'ppo_enabled':True,
        'initial_policy':d.get('resume_policy',d.get('initial_policy',1194)),'resumed':bool(d.get('resume_policy')),
        'clip_ratio':.1,'KL_penalty':0,'target_KL_stop':False,'optimizer_step_observed':False}
    dump(OUT/'run-upload.json',receipt);print('CRITIC_PPO_SUBMITTED',json.dumps(receipt),flush=True)


if __name__=='__main__':
    if '--revision2' in sys.argv:OUT=ROOT/'.tools/critic-ppo-v2'
    if '--root' in sys.argv:
        from pathlib import Path
        OUT=Path(sys.argv[sys.argv.index('--root')+1]).resolve()
        if not OUT.is_relative_to(ROOT/'.tools'):raise ValueError('project .tools root required')
    submit()
