"""Resume-safe read-only monitor: retrieve and audit an already submitted run."""
import argparse
import datetime as dt
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def audit(folder,result_dir='gga-grounded-results'):
    root=folder/'output'/result_dir
    checkpoints=[]
    for manifest in root.glob('checkpoints/*/checkpoint.json'):
        proof=json.loads(manifest.read_text(encoding='utf-8'))
        for name,expected in proof['files_sha256'].items():
            path=(manifest.parent/name).resolve()
            if not path.is_relative_to(manifest.parent.resolve()) or not path.is_file():
                raise ValueError('missing or unsafe checkpoint file: '+name)
            if hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
                raise ValueError('checkpoint hash mismatch: '+str(path))
        checkpoints.append(manifest.parent.name)
    result={'checked_at':dt.datetime.now(dt.timezone.utc).isoformat(),'verified_checkpoints':checkpoints}
    status=root/'status.json'
    if status.is_file():result['status']=json.loads(status.read_text(encoding='utf-8'))
    evaluations={}
    for arm in ['frozen','group-ppo','sft','sft-ppo']:
        path=root/(arm+'-evaluation.json')
        if path.is_file():
            rows=json.loads(path.read_text(encoding='utf-8'))
            evaluations[arm]=[{k:r.get(k) for k in ['game','seed','raw_score','started','fallback_steps','latency_mean_s']} for r in rows]
    result['evaluations']=evaluations
    for name in ['data-quality','validation-before-sft','validation-after-sft','ppo-coverage']:
        path=root/(name+'.json')
        if path.is_file():
            data=json.loads(path.read_text(encoding='utf-8'))
            if 'rows' in data:data={k:v for k,v in data.items() if k!='rows'}
            result[name]=data
    (folder/'audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    return result


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--kernel',default='dannyahn/gga-grounded-correction-sft-ppo')
    p.add_argument('--version',type=int,default=1)
    p.add_argument('--out',type=Path,default=ROOT/'.tools/grounded-learning-v1')
    p.add_argument('--result-dir',default='gga-grounded-results')
    args=p.parse_args()
    from kaggle.api.kaggle_api_extended import KaggleApi
    api=KaggleApi();api.authenticate()
    args.out=args.out.resolve()
    if not args.out.is_relative_to(ROOT):raise ValueError('monitor output must stay in project')
    deadline=time.monotonic()+13*3600
    while time.monotonic()<deadline:
        try:
            status=api.kernels_status(args.kernel+'/'+str(args.version))
            state={'checked_at':dt.datetime.now(dt.timezone.utc).isoformat(),'status':str(status.status),
                'message':status.failure_message or ''}
            (args.out/'watch-state.json').write_text(json.dumps(state,indent=2)+'\n',encoding='utf-8')
            if str(status.status).endswith(('.RUNNING','.QUEUED','.CANCEL_REQUESTED')):
                time.sleep(60);continue
            command=[sys.executable,'-X','utf8','-m','scripts.check_grounded_experiment',
                '--kernel',args.kernel,'--version',str(args.version),'--out',str(args.out),'--result-dir',args.result_dir,'--retrieve']
            subprocess.run(command,cwd=ROOT,check=True)
            if not (args.out/'output'/args.result_dir/'data-quality.json').is_file():
                raise RuntimeError('written outputs are not published yet')
            print('GROUNDED_RETRIEVED_AND_AUDITED',json.dumps(audit(args.out,args.result_dir),ensure_ascii=False),flush=True)
            return
        except Exception as error:
            print('MONITOR_RETRY',type(error).__name__,str(error),flush=True)
            time.sleep(60)
    raise TimeoutError('monitor time budget exhausted; submitted job was not stopped')


if __name__=='__main__':main()
