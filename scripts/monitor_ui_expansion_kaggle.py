"""Watch one authorized Kaggle version, preserve progress, fetch final results.

Does not launch, cancel, switch hardware, change quota or restart any notebook.
"""
from __future__ import annotations
import argparse
import ast
from datetime import datetime,timezone
import json
from pathlib import Path
import subprocess
import sys
import time
import re

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
OUT=ROOT/'.tools/ui-expansion-kaggle-v1'


def write(path,data):
    tmp=path.with_suffix(path.suffix+'.partial')
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');tmp.replace(path)


def parse_snapshot(path):
    chunks=[];events=[];raw=path.read_text(encoding='utf-8')
    for line in raw.splitlines():
        if line.startswith('data: '):
            try:event=json.loads(line[6:])
            except ValueError:continue
            chunks.append(event.get('data',''));events.append(event)
    if not events:
        # Kaggle returns persisted JSON rather than SSE after termination.
        clean='\n'.join(line for line in raw.splitlines() if not line.startswith('SNAPSHOT_READ_ENDED '))
        try:stored=json.loads(clean)
        except ValueError:stored=[]
        if isinstance(stored,list):
            events=[e for e in stored if isinstance(e,dict)]
            chunks=[e.get('data','') for e in events]
    text=''.join(chunks);sft=[];before={};after={};trained=False;device=None;scope=None
    for line in text.splitlines():
        if line.startswith('GPU '):device=line[4:]
        if line.startswith('ALLOCATED_GPU '):device=line[len('ALLOCATED_GPU '):]
        if line.startswith('LANGUAGE_LORA_SCOPE_OK '):
            try:scope=json.loads(line[len('LANGUAGE_LORA_SCOPE_OK '):])
            except ValueError:pass
        if line.startswith('SFT_PROGRESS '):
            try:value=ast.literal_eval(line[len('SFT_PROGRESS '):])
            except (ValueError,SyntaxError):continue
            sft.append(value);trained=True
        if line.startswith('EVAL_RESULT '):
            try:value=ast.literal_eval(line[len('EVAL_RESULT '):])
            except (ValueError,SyntaxError):continue
            if value.get('game') is not None and value.get('seed') is not None:
                (after if trained else before)[(value['game'],value['seed'])]=value
    progress={'latest_log_seconds':max((e.get('time',0) for e in events),default=0),
              'gpu_device':device,'lora_scope':scope,'before_completed':len(before),'after_completed':len(after),
              'expected_per_phase':76,'sft_progress':sft[-1] if sft else None,
              'sft_optimizer_step_observed':bool(sft),'neural_model_loaded':scope is not None,
              'before_results':list(before.values()),'after_results':list(after.values()),
              'errors_in_log':[line[:1000] for line in text.splitlines() if line.startswith(('RuntimeError:','ValueError:','KeyError:','AssertionError:'))][-6:]}
    for key in ['rows','native_rows','public_tool_replay_rows']:
        match=re.search(r'^\s*"'+key+r'":\s*(\d+)',text,re.M)
        if match:progress['prepared_'+key]=int(match.group(1))
    if after:phase='post-sft-evaluation'
    elif sft:phase='sft'
    elif before or scope:phase='pre-sft-evaluation'
    elif device:phase='model-initialization-or-environment-check'
    else:phase='notebook-setup'
    progress['phase']=phase
    return progress


def main():
    from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelSessionStatusRequest
    from scripts.kaggle_identity import api_for
    p=argparse.ArgumentParser();p.add_argument('--version',default='3');p.add_argument('--poll-seconds',type=int,default=60)
    p.add_argument('--max-hours',type=float,default=12);p.add_argument('--once',action='store_true')
    p.add_argument('--owner',default='dannyahn');p.add_argument('--profile');p.add_argument('--root',type=Path,default=OUT)
    a=p.parse_args();api=api_for(a.profile);started=time.monotonic();out=a.root
    req=ApiGetKernelSessionStatusRequest();req.user_name=a.owner;req.kernel_slug='gga-ui-expansion-policy1110-sft'
    req.version_label=api._kernel_version_label(a.version)
    while time.monotonic()-started<a.max_hours*3600:
        try:
            with api.build_kaggle_client() as client:status=json.loads(str(client.kernels.kernels_api_client.get_kernel_session_status(req)))
            command=[sys.executable,'-X','utf8',str(ROOT/'scripts/fetch_ui_kaggle_logs.py'),'--gpu','--version',a.version,'--owner',a.owner,'--root',str(out)]
            if a.profile:command+=['--profile',a.profile]
            fetched=subprocess.run(command,
                                   capture_output=True,text=True,encoding='utf-8',timeout=35)
            snapshot=out/'gpu-live.log'
            progress=parse_snapshot(snapshot) if fetched.returncode==0 and snapshot.exists() else {'phase':'log-unavailable'}
            progress.update(kernel_status=status,version=int(a.version),checked_at=datetime.now(timezone.utc).isoformat())
            write(out/'monitor-progress.json',progress)
            print('KAGGLE_PROGRESS',json.dumps({k:v for k,v in progress.items() if k not in ['before_results','after_results','lora_scope']}),flush=True)
            if status.get('status') in {'COMPLETE','ERROR','CANCELLED','CANCELED','STOPPED'}:
                # The version-qualified ref prevents a later Quick Save or user
                # run from being mistaken for this experiment's outputs.
                ref=a.owner+'/gga-ui-expansion-policy1110-sft/'+a.version
                files,_=api.kernels_output(ref,str(out/('gpu-output-v'+a.version)),
                    file_pattern=r'^gga-ui-expansion-results/(status\.json|sft-progress\.json|comparison\.json|analysis\.(md|html)|pre-sft\.json|sft-eval\.json|evaluation\.json|environment-smoke\.json|latest\.json|checkpoints/sft-final/.*)$',
                    force=True,quiet=True,page_size=100)
                report={'kernel_status':status,'version':int(a.version),'downloaded_files':files,
                        'completed_at':datetime.now(timezone.utc).isoformat(),'comparison_available':False}
                comparisons=list((out/('gpu-output-v'+a.version)).rglob('comparison.json'))
                if len(comparisons)==1:
                    measured=json.loads(comparisons[0].read_text(encoding='utf-8'))
                    report.update(comparison_available=True,comparison_summary=measured['summary'])
                write(out/'run-result.json',report);print('KAGGLE_RESULT',json.dumps(report),flush=True)
                return
        except Exception as error:
            message=str(error);import os
            key=os.environ.get('KAGGLE_KEY');message=message.replace(key,'[redacted]') if key else message
            write(out/'monitor-error.json',{'error_type':type(error).__name__,'message':message[:1000],
                                          'checked_at':datetime.now(timezone.utc).isoformat()})
            print('MONITOR_RETRY',type(error).__name__,flush=True)
        if a.once:return
        time.sleep(max(10,a.poll_seconds))
    write(out/'monitor-expired.json',{'status':'local_monitor_deadline','gpu_job_cancelled':False})


if __name__=='__main__':main()
