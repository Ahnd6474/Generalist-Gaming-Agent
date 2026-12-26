"""Submit only the isolated account's prepared training/preflight notebooks."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import re
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.kaggle_identity import api_for
OUT=ROOT/'.tools/ui-expansion-flowkite-v1'


def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['cpu','save','run','status']);a=p.parse_args()
    api=api_for('flowkite');q=json.loads(str(api.quota_view()))
    (OUT/'quota.json').write_text(json.dumps(q,indent=2)+'\n')
    if a.stage=='status':
        for slug in ['gga-ui-expansion-cpu-preflight','gga-ui-expansion-policy1110-sft']:
            try:print(slug,str(api.kernels_status('flowkite/'+slug)))
            except Exception as e:print(slug,type(e).__name__)
        return
    if a.stage=='run':
        try:s=json.loads(str(api.kernels_status('flowkite/gga-ui-expansion-policy1110-sft')))
        except Exception:s={}
        if s.get('status') in {'RUNNING','QUEUED'}:
            print(json.dumps({'existing_run_preserved':True,'status':s['status']}));return
    folder=OUT/('cpu-preflight' if a.stage=='cpu' else 'deploy')
    try:
        result=api.kernels_push(str(folder),timeout='3600' if a.stage=='cpu' else '39600',
                                acc=None if a.stage=='cpu' else 'NvidiaRtxPro6000',no_run=a.stage=='save')
        if result.error:raise RuntimeError(result.error)
        record={'stage':a.stage,'url':result.url,'version':result.version_number,'execution_requested':a.stage!='save',
                'optimizer_step_observed':False,'uploaded_at':datetime.now(timezone.utc).isoformat()}
    except Exception as e:
        response=getattr(e,'response',None);message=getattr(response,'text',None) or str(e)
        message=re.sub(r'KGAT_[A-Za-z0-9_-]+','[redacted]',message)
        import os
        key=os.environ.get('KAGGLE_KEY');message=message.replace(key,'[redacted]') if key else message
        record={'stage':a.stage,'error_type':type(e).__name__,'http_status':getattr(response,'status_code',None),'message':message[:2200]}
        (OUT/(a.stage+'-upload.json')).write_text(json.dumps(record,indent=2)+'\n')
        print(json.dumps(record));raise SystemExit(1)
    (OUT/(a.stage+'-upload.json')).write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps(record),flush=True)


if __name__=='__main__':main()
