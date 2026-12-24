"""Read grounded experiment status/log evidence and retrieve finished artifacts."""
import argparse
import datetime as dt
import json
from pathlib import Path


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--kernel',default='dannyahn/gga-grounded-correction-sft-ppo')
    p.add_argument('--version',type=int,default=1)
    p.add_argument('--out',type=Path,default=Path('.tools/grounded-learning-v1'))
    p.add_argument('--retrieve',action='store_true')
    args=p.parse_args()
    from kaggle.api.kaggle_api_extended import KaggleApi
    api=KaggleApi();api.authenticate()
    status=api.kernels_status(args.kernel+'/'+str(args.version))
    log=args.out/'live-stream-utf8.log'
    lines=log.read_text(encoding='utf-8-sig',errors='replace').splitlines() if log.exists() else []
    events={name:[] for name in ['GROUNDED_REAL_GAME','GROUNDED_PUBLIC_DEMO','GROUNDED_CORRECTION',
        'GROUNDED_DATA_GATE','GROUNDED_PPO_NODE']}
    for line in lines:
        for name,rows in events.items():
            if name+' ' in line:
                try:
                    row=json.loads(line.split(name+' ',1)[1])
                    if row not in rows:rows.append(row)
                except ValueError:pass
    state={'checked_at':dt.datetime.now(dt.timezone.utc).isoformat(),'status':str(status.status),
        'kernel':args.kernel,'version':args.version,'message':status.failure_message or '',
        'evaluations':events['GROUNDED_REAL_GAME'],'completed_evaluations':len(events['GROUNDED_REAL_GAME']),
        'public_demonstrations':events['GROUNDED_PUBLIC_DEMO'],
        'correction_nodes':len(events['GROUNDED_CORRECTION']),
        'latest_gate':events['GROUNDED_DATA_GATE'][-1:] or None,
        'ppo_nodes':len(events['GROUNDED_PPO_NODE']),'last_log_lines':lines[-10:]}
    count=state['completed_evaluations']
    state['phase_from_log']=('model loading/probability preflight' if count==0 else
        'frozen real-game evaluation' if count<8 else
        'control group-PPO collection/update/evaluation' if count<16 else
        'correction collection/data gate' if not events['GROUNDED_DATA_GATE'] else
        'fresh PPO collection/update/evaluation' if count>=24 else
        'correction collection/SFT/evaluation')
    if args.retrieve and str(status.status).endswith(('.RUNNING','.QUEUED')):
        state['retrieval']='wait for immutable finished outputs'
    elif args.retrieve:
        import requests
        from kagglesdk.kernels.types.kernels_api_service import ApiListKernelSessionOutputRequest
        owner,slug=args.kernel.split('/')
        dest=(args.out/'output').resolve();token=None;files=[]
        with api.build_kaggle_client() as client:
            for _ in range(1000):
                req=ApiListKernelSessionOutputRequest()
                req.user_name,req.kernel_slug=owner,slug
                req.version_label=api._kernel_version_label(str(args.version));req.page_size=200
                if token:req.page_token=token
                response=client.kernels.kernels_api_client.list_kernel_session_output(req)
                for item in response.files or []:
                    name=item.file_name
                    if not name.startswith('gga-grounded-results/') or Path(name).suffix not in {'.json','.jsonl','.md','.pt','.safetensors'}:
                        continue
                    if Path(name).name in {'factual.json','behavior-samples.pt'}:continue
                    target=(dest/name).resolve()
                    if not target.is_relative_to(dest):raise ValueError('output traversal')
                    if not target.is_file():
                        r=requests.get(item.url,timeout=120);r.raise_for_status()
                        target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(r.content)
                    files.append(name)
                token=response.next_page_token
                if not token:break
        state['retrieved_files']=len(files)
    root=args.out/'output/gga-grounded-results'
    for name in ['status','data-quality','validation-before-sft','validation-after-sft','ppo-training','ppo-coverage']:
        path=root/(name+'.json')
        if path.is_file():state['result_status' if name=='status' else name]=json.loads(path.read_text(encoding='utf-8'))
    for arm in ['frozen','group-ppo','sft','sft-ppo']:
        path=root/(arm+'-evaluation.json')
        if path.is_file():
            for row in json.loads(path.read_text(encoding='utf-8')):
                state['evaluations']=[r for r in state['evaluations'] if (r['arm'],r['game'],r['seed'])!=(arm,row['game'],row['seed'])]
                state['evaluations'].append({k:row.get(k) for k in ['arm','game','seed','raw_score','started','fallback_steps','latency_mean_s']})
    state['completed_evaluations']=len(state['evaluations'])
    args.out.mkdir(parents=True,exist_ok=True)
    (args.out/'monitor-state.json').write_text(json.dumps(state,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(state,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
