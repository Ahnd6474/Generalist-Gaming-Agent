"""One authorized code submission, gated on completed GPU readiness evidence.

Re-running reads the receipt; an ambiguous request is never blindly repeated.
No training, alternate hardware, or additional submissions are started.
"""
import argparse
import datetime as dt
import json
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
KERNEL='dannyahn/gga-policy1110-official'
COMPETITION='generalist-gaming-agent'
VERSION=2


def scoring_outcome(state):
    """COMPLETE alone is not a successful score: Kaggle also uses it for errors."""
    if str(state.get('error_description') or '').strip():return 'scoring_error'
    status=str(state.get('status','')).upper().split('.')[-1]
    if status=='COMPLETE':
        score=state.get('public_score')
        return 'scored' if score is not None and str(score).strip() else 'completed_without_score'
    if status in {'ERROR','FAILED','CANCELLED','CANCELED'}:return 'scoring_error'
    return 'pending'


def dump(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')


def retrieve_gate(api,out):
    import requests
    from kagglesdk.kernels.types.kernels_api_service import ApiListKernelSessionOutputRequest
    found={};token=None
    with api.build_kaggle_client() as client:
        for _ in range(1000):
            request=ApiListKernelSessionOutputRequest();request.user_name=KERNEL.split('/')[0];request.kernel_slug=KERNEL.split('/')[1]
            request.version_label=api._kernel_version_label(str(VERSION));request.page_size=100
            if token:request.page_token=token
            response=client.kernels.kernels_api_client.list_kernel_session_output(request)
            for item in response.files or []:
                if item.file_name in {'readiness.json','submission.parquet'}:found[item.file_name]=item.url
            token=response.next_page_token
            if not token or len(found)==2:break
    if len(found)!=2:return None
    for name,url in found.items():
        response=requests.get(url,timeout=90);response.raise_for_status()
        if len(response.content)>1024*1024:raise ValueError('unexpected readiness output size')
        path=out/'output'/name;path.parent.mkdir(exist_ok=True,parents=True);path.write_bytes(response.content)
    evidence=json.loads((out/'output/readiness.json').read_text())
    deployment=json.loads((out/'deployment.json').read_text())
    if evidence['policy']!=deployment['policy'] or evidence['official_protocol']!='1.3':raise ValueError('wrong ready policy/API')
    if evidence['package_manifest_sha256']!=deployment['package_manifest_sha256']:raise ValueError('wrong inference package')
    if not 0<evidence['startup_seconds']<850:raise ValueError('startup budget failed')
    if {r['role'] for r in evidence['probe_responses']}!={'main','skill'}:raise ValueError('role readiness missing')
    parquet=(out/'output/submission.parquet').read_bytes()
    if not (parquet[:4]==b'PAR1' and parquet[-4:]==b'PAR1'):raise ValueError('invalid placeholder parquet')
    prepared=json.loads((out/'deploy'/deployment.get('notebook_name','official-policy1110.ipynb')).read_text())
    published_files=list((out/'published').glob('*.ipynb'))
    if len(published_files)!=1:raise ValueError('expected one pinned published notebook')
    published=json.loads(published_files[0].read_text(encoding='utf-8'))
    if [''.join(c['source']) for c in prepared['cells']]!=[''.join(c['source']) for c in published['cells']]:
        raise ValueError('published code differs')
    meta=json.loads((out/'published/kernel-metadata.json').read_text())
    if not meta['is_private'] or meta['enable_internet'] or not meta['enable_gpu']:raise ValueError('wrong privacy/offline/GPU')
    return evidence


def run(out,max_hours,profile=None):
    from scripts.kaggle_identity import api_for
    api=api_for(profile);out=out.resolve()
    if not out.is_relative_to(ROOT):raise ValueError('project output required')
    deployment=json.loads((out/'deployment.json').read_text())
    policy=deployment['policy']
    marker=f'policy{policy}-'+deployment['package_manifest_sha256'][:16]
    intent=out/'submission-intent.json';receipt=out/'submission-receipt.json'
    deadline=time.monotonic()+max_hours*3600
    while time.monotonic()<deadline:
        checked=dt.datetime.now(dt.timezone.utc).isoformat()
        submissions=api.competition_submissions(COMPETITION) or []
        saved=json.loads(receipt.read_text()) if receipt.exists() else None
        match=next((row for row in submissions if row.ref==saved['ref']),None) if saved else next(
            (row for row in submissions if marker in (row.description or '')),None)
        if match:
            state={k:getattr(match,k) for k in ['ref','description','public_score','private_score','error_description','url']}
            state.update(status=str(match.status),checked_at=checked,policy=policy,kernel=KERNEL,version=VERSION)
            dump(out/'score-state.json',state)
            if not receipt.exists():dump(receipt,{'ref':match.ref,'recovered_from_submission_list':True,'marker':marker})
            print('OFFICIAL_SUBMISSION_STATUS',json.dumps(state,ensure_ascii=False),flush=True)
            outcome=scoring_outcome(state)
            if outcome=='scored':
                print('OFFICIAL_SCORE_READY',state['public_score'],flush=True);return 0
            if outcome=='scoring_error':
                print('OFFICIAL_SCORING_ERROR',state['error_description'],flush=True);return 2
            if outcome=='completed_without_score':
                print('OFFICIAL_COMPLETE_WITHOUT_SCORE',flush=True);return 3
            time.sleep(60);continue
        if receipt.exists():
            print('WAITING_FOR_SUBMISSION_LIST',flush=True);time.sleep(60);continue
        if intent.exists():raise RuntimeError('ambiguous previous submit; inspect intent and submission list, never retry blindly')
        status=api.kernels_status(KERNEL+'/'+str(VERSION))
        dump(out/'watch-state.json',{'checked_at':checked,'kernel':KERNEL,'version':VERSION,
            'status':str(status.status),'phase':'normal notebook GPU preflight','message':status.failure_message or ''})
        if str(status.status).endswith(('.RUNNING','.QUEUED')):time.sleep(60);continue
        if not str(status.status).endswith('.COMPLETE'):raise RuntimeError('preflight notebook failed: '+str(status.status))
        evidence=retrieve_gate(api,out)
        if evidence is None:time.sleep(60);continue
        limits=api.competition_get_submission_limits(COMPETITION)
        if limits.num_allowed_now<1:raise RuntimeError('daily submission allowance unavailable')
        dump(out/'submission-gate.json',{'readiness':evidence,'limits':limits.to_dict(),'published_source_verified':True})
        dump(intent,{'requested_at':checked,'kernel':KERNEL,'version':VERSION,'filename':'submission.parquet','marker':marker,
            'user_authorized':True,'retry_automatically':False})
        response=api.competition_submit_code('submission.parquet',marker+' frozen SFT, shared main/skill, NF4',
            competition=COMPETITION,kernel=KERNEL,kernel_version=VERSION)
        dump(receipt,{**response.to_dict(),'marker':marker,'kernel':KERNEL,'version':VERSION,'submitted_at':checked})
        print('OFFICIAL_SUBMISSION_CREATED',json.dumps(response.to_dict()),flush=True)
        time.sleep(30)
    print('READ_ONLY_WATCH_TIMEOUT; existing submission remains untouched',flush=True)
    return 4


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,default=ROOT/'.tools/official-submission-v3')
    parser.add_argument('--max-hours',type=float,default=12)
    parser.add_argument('--version',type=int,default=2)
    parser.add_argument('--kernel',default=KERNEL);parser.add_argument('--profile')
    args=parser.parse_args();VERSION=args.version;KERNEL=args.kernel
    raise SystemExit(run(args.out,args.max_hours,args.profile))
