"""Save the GPU notebook or launch the model-free CPU preflight."""
import argparse
import json
from pathlib import Path
import re
from datetime import datetime,timezone

ROOT=Path(__file__).resolve().parents[1]


def main():
    from kaggle.api.kaggle_api_extended import KaggleApi
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['cpu','save','run','status'])
    a=p.parse_args();root=ROOT/'.tools/ui-expansion-kaggle-v1'
    api=KaggleApi();api.authenticate()
    q=json.loads(str(api.quota_view()))
    (root/'quota.json').write_text(json.dumps(q,indent=2)+'\n')
    if a.stage=='status':
        for slug in ['gga-ui-expansion-cpu-preflight','gga-ui-expansion-policy1110-sft']:
            try:print(slug,str(api.kernels_status('dannyahn/'+slug)))
            except Exception as error:print(slug,type(error).__name__)
        return
    if a.stage=='run':
        try:
            current=json.loads(str(api.kernels_status('dannyahn/gga-ui-expansion-policy1110-sft')))
        except Exception:
            current={}
        if current.get('status') in {'RUNNING','QUEUED'}:
            print(json.dumps({'status':'existing_execution_preserved','kernel_status':current['status'],
                              'url':'https://www.kaggle.com/code/dannyahn/gga-ui-expansion-policy1110-sft',
                              'new_execution_requested':False}),flush=True)
            return
        quota=q['gpuQuota'];seconds=lambda s:float(s.rstrip('s'))
        available=seconds(quota['totalTimeAllowed'])-seconds(quota['timeUsed'])-seconds(quota.get('timeReserved','0s'))
        record={'status':'requesting_gpu_execution','training_started':False,'available_seconds':available,
                'requested_seconds':39600,'quota_refresh_time':q['quotaRefreshTime'],
                'quota_below_requested_budget':available<39600,
                'checked_at':datetime.now(timezone.utc).isoformat()}
        (root/'gpu-launch.json').write_text(json.dumps(record,indent=2)+'\n')
        # Use the normal authenticated launch endpoint once. Admission and the
        # actual session budget are the server's decision; do not infer either
        # from a local quota estimate or alter account/accelerator to evade it.
    folder=root/('cpu-preflight' if a.stage=='cpu' else 'deploy')
    try:
        result=api.kernels_push(str(folder),timeout='3600' if a.stage=='cpu' else '39600',
                                acc=None if a.stage=='cpu' else 'NvidiaRtxPro6000',no_run=a.stage=='save')
        if result.error:raise RuntimeError(result.error)
        record={'stage':a.stage,'url':result.url,'version':result.version_number,
                'training_started':False,'execution_requested':a.stage!='save',
                'uploaded_at':datetime.now(timezone.utc).isoformat()}
    except Exception as error:
        response=getattr(error,'response',None)
        message=getattr(response,'text',None) or str(error)
        message=re.sub(r'KGAT_[A-Za-z0-9_-]+','[redacted]',message)
        record={'stage':a.stage,'status':'upload_or_launch_failed','error_type':type(error).__name__,
                'http_status':getattr(response,'status_code',None),'message':message[:3000],
                'training_started':False}
        (root/(a.stage+'-upload.json')).write_text(json.dumps(record,indent=2)+'\n')
        print(json.dumps(record),flush=True);raise SystemExit(1)
    (root/(a.stage+'-upload.json')).write_text(json.dumps(record,indent=2)+'\n')
    if a.stage=='run':
        (root/'gpu-launch.json').write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps(record),flush=True)


if __name__=='__main__':main()
