"""Read-only checks, original artifacts and conditional score estimation."""
import argparse,datetime as dt,hashlib,json,sys,time
from pathlib import Path
import requests

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'kaggle'))
from score_estimation import estimate_public_score
from scripts.check_grounded_experiment import refresh_logs

def dump(path,value):
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');tmp.replace(path)

def retrieve(api,kernel,version,folder):
    from kagglesdk.kernels.types.kernels_api_service import ApiListKernelSessionOutputRequest
    wanted={'calibration/comparison.json','calibration/environment.json','readiness.json','browser-install.log',
        'calibration/reader-proof.json','calibration/reader-health.json','calibration/trace-manifest.json',
        'calibration/trace.zip','calibration/harness-patch.json'}
    found={};token=None
    with api.build_kaggle_client() as client:
        for _ in range(1000):
            request=ApiListKernelSessionOutputRequest();request.user_name=kernel.split('/')[0]
            request.kernel_slug=kernel.split('/')[1];request.version_label='v'+str(version);request.page_size=500
            if token:request.page_token=token
            response=client.kernels.kernels_api_client.list_kernel_session_output(request)
            for item in response.files or []:
                if item.file_name in wanted:found[item.file_name]=item.url
            token=response.next_page_token
            if not token:break
    for name,url in found.items():
        path=folder/'output'/name
        if path.exists():continue
        response=requests.get(url,timeout=30);response.raise_for_status()
        limit=200*1024**2 if name.endswith('trace.zip') else 2*1024**2
        if len(response.content)>limit:raise ValueError('unexpected comparison output size')
        path.parent.mkdir(exist_ok=True,parents=True);path.write_bytes(response.content)
    if {'calibration/comparison.json','calibration/environment.json'}<=set(found):
        dump(folder/'retrieved.json',{name:hashlib.sha256((folder/'output'/name).read_bytes()).hexdigest() for name in found})

def check(api,root,version,refresh=False):
    state={};reports={};envs={}
    for name in ['gemma4','policy1110']:
        kernel='dannyahn/gga-score-calibration-'+name;folder=root/name;folder.mkdir(exist_ok=True)
        status=api.kernels_status(kernel+'/'+str(version))
        row={'kernel':kernel,'version':version,'status':str(status.status),'failure_message':status.failure_message or '',
            'checked_at':dt.datetime.now(dt.timezone.utc).isoformat()}
        logs=list(folder.glob(f'v{version}-snapshot-*.log'))
        stale=not logs or time.time()-max(p.stat().st_mtime for p in logs)>180
        terminal=str(status.status).upper().endswith(('.COMPLETE','.ERROR','.FAILED','.CANCELLED','.CANCEL_ACKNOWLEDGED'))
        if refresh or stale or (terminal and not (folder/f'v{version}-terminal-log.json').exists()):
            path=refresh_logs(folder,kernel,version)
            target=folder/f'v{version}-snapshot-{dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")}.log'
            path.rename(target);logs.append(target)
            if terminal:dump(folder/f'v{version}-terminal-log.json',{'log':target.name})
        log=max(logs,key=lambda p:p.stat().st_mtime) if logs else None
        lines=log.read_text(encoding='utf-8-sig',errors='replace').splitlines() if log else []
        results=[];active=None
        for line in lines:
            if 'PUBLIC_SCORE_GAME ' in line:
                try:results.append(json.loads(line.split('PUBLIC_SCORE_GAME ',1)[1]))
                except ValueError:pass
            if '[GGA] Game ' in line:active=line.strip()
        row.update(completed_cases=len(results),case_scores=[{'game':r['game_id'],
            'score':r['normalized_score'] if r.get('score') is not None else None,
            'score_available':r.get('score') is not None,'status':r['status']} for r in results],latest_game=active,
            phase='playing public games' if active else 'model/browser startup',log=log.name if log else None)
        if terminal and not (folder/'retrieved.json').exists():retrieve(api,kernel,version,folder)
        path=folder/'output/calibration/comparison.json'
        if path.exists():
            reports[name]=json.loads(path.read_text(encoding='utf-8'))
            row['report_completed']=reports[name].get('completed',False)
        path=folder/'output/calibration/environment.json'
        if path.exists():envs[name]=json.loads(path.read_text(encoding='utf-8'))
        dump(folder/'state.json',row);state[name]=row
    if len(reports)==2 and all(r.get('completed') for r in reports.values()):
        if any(any(r.get('score') is None for r in report['results']) for report in reports.values()):
            state['estimate_blocked']='Missing native score: unscored does not mean zero.'
            dump(root/'state.json',state);return state
        if len(envs)!=2 or envs['gemma4']['gateway_sha256']!=envs['policy1110']['gateway_sha256']:
            raise ValueError('gateway versions differ or environment evidence missing')
        if not all('RTX PRO 6000' in e['device'].upper() for e in envs.values()):raise ValueError('wrong hardware')
        proofs={}
        for name in reports:
            proof=json.loads((root/name/'output/calibration/reader-proof.json').read_text())
            health=json.loads((root/name/'output/calibration/reader-health.json').read_text())
            if not health['completed'] or len(health['cases'])!=4:raise ValueError('native-reader health not established')
            proofs[name]=proof
        if proofs['gemma4']!=proofs['policy1110']:raise ValueError('evaluator reader definitions differ')
        ready=json.loads((root/'policy1110/output/readiness.json').read_text())
        if ready['package_manifest_sha256']!='760ece77fe9b57b1747785bacfcf3dbfe8afaee4b244dccbb53768bd7575d45f':
            raise ValueError('wrong policy inference package')
        for name,report in reports.items():
            if 'trace enabled' in report.get('condition',''):
                output=root/name/'output/calibration'
                manifest=json.loads((output/'trace-manifest.json').read_text())
                if hashlib.sha256((output/'trace.zip').read_bytes()).hexdigest()!=manifest['sha256']:
                    raise ValueError('trace archive SHA mismatch: '+name)
                if manifest['decisions']<1 or manifest['images']<1:raise ValueError('empty decision trace')
        if reports['gemma4']['minutes']!=reports['policy1110']['minutes']:raise ValueError('different game budgets')
        if reports['gemma4']['minutes']!=10:
            rows=[]
            for game in sorted(r['game_id'] for r in reports['gemma4']['results']):
                pair={name:next(r for r in reports[name]['results'] if r['game_id']==game) for name in reports}
                if pair['gemma4']['seed']!=pair['policy1110']['seed']:raise ValueError('unpaired short-run seeds')
                rows.append({'game':game,'seed':pair['gemma4']['seed'],**{name:r['normalized_score'] for name,r in pair.items()}})
            issues=[{'model':name,'game':r['game_id'],'render_stats':r.get('render_stats')}
                for name,report in reports.items() for r in report['results']
                if (r.get('render_stats') or {}).get('reader_lost')
                or (r.get('render_stats') or {}).get('observer_failures')
                or ((r.get('render_stats') or {}).get('state_s') or {}).get('unavailable',0)>0]
            dump(root/'paired-short-results.json',{'minutes':reports['gemma4']['minutes'],'official_score':False,
                'estimate_usable':False,'reason':'short diagnostic; cannot calibrate ten-minute official score',
                'reader_coverage_complete':not issues,'measurement_issues':issues,'rows':rows,'reports':reports})
            state['comparison_ready']=True
            dump(root/'state.json',state);return state
        estimate=estimate_public_score(reports['gemma4'],reports['policy1110'])
        estimate.update(source_reports_sha256={name:hashlib.sha256((root/name/'output/calibration/comparison.json').read_bytes()).hexdigest()
            for name in reports},environments=envs)
        dump(root/'estimate.json',estimate)
        if estimate.get('estimate_usable',True):state['estimate_ready']=True
        else:state['estimate_blocked']=estimate['calibration_failure']
    dump(root/'state.json',state)
    print('SCORE_COMPARISON_STATUS',json.dumps(state,ensure_ascii=False),flush=True)
    return state

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,default=ROOT/'.tools/score-calibration-v1')
    parser.add_argument('--version',type=int,default=2);parser.add_argument('--watch',action='store_true')
    parser.add_argument('--refresh',action='store_true');args=parser.parse_args()
    from kaggle.api.kaggle_api_extended import KaggleApi
    api=KaggleApi();api.authenticate();deadline=time.monotonic()+3*3600
    while True:
        try:
            state=check(api,args.root.resolve(),args.version,args.refresh)
            if state.get('estimate_ready') or state.get('estimate_blocked') or state.get('comparison_ready'):return
            finished=all(str(r['status']).upper().endswith(('.COMPLETE','.ERROR','.FAILED','.CANCELLED','.CANCEL_ACKNOWLEDGED')) for r in state.values())
            if finished and (any(str(r['status']).upper().endswith(('.ERROR','.FAILED','.CANCELLED','.CANCEL_ACKNOWLEDGED')) for r in state.values())
                or all('report_completed' in r for r in state.values())):return
        except requests.RequestException as error:
            print('READ_ONLY_NETWORK_RETRY',type(error).__name__,flush=True)
        if not args.watch or time.monotonic()>deadline:return
        time.sleep(60)

if __name__=='__main__':main()
