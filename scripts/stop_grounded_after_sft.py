"""Stop only the verified source run after SFT evaluation or a quota cutoff.

Uses Kaggle's supported cancellation RPC, never delete-kernel. Written outputs
must subsequently be retrieved and verified before a follow-up GPU is started.
"""
import argparse
import datetime as dt
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def stop_reason(state,now,cutoff):
    if len([r for r in state.get('evaluations',[]) if r.get('arm')=='sft'])>=8:
        return 'SFT checkpoint and all8 SFT evaluation cases written; switch to bounded fresh PPO'
    if now>=cutoff:return 'quota cutoff; preserve written data/checkpoints for bounded continuation'
    return None


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=ROOT/'.tools/grounded-learning-v1')
    p.add_argument('--cutoff-utc',required=True);args=p.parse_args()
    args.out=args.out.resolve()
    if not args.out.is_relative_to(ROOT):raise ValueError('project output required')
    proof=json.loads((args.out/'session-identity.json').read_text())
    if proof!={'session_id':387257053,'kernel':'dannyahn/gga-grounded-correction-sft-ppo','version':1,'log_identity_verified':True}:
        raise ValueError('exact authorized session identity required')
    cutoff=dt.datetime.fromisoformat(args.cutoff_utc)
    if cutoff.tzinfo is None:raise ValueError('timezone required')
    from kaggle.api.kaggle_api_extended import KaggleApi
    from kagglesdk.kernels.types.kernels_api_service import ApiCancelKernelSessionRequest
    api=KaggleApi();api.authenticate()
    while True:
        status=api.kernels_status(proof['kernel']+'/1')
        if not str(status.status).endswith(('.RUNNING','.QUEUED')):
            print('SOURCE_ALREADY_STOPPED',str(status.status),flush=True);return
        # Bounded snapshots also recover a silently stalled SSE connection.
        subprocess.run([sys.executable,'-X','utf8','-m','scripts.check_grounded_experiment',
            '--out',str(args.out),'--compact','--refresh-log'],cwd=ROOT,check=True,stdout=subprocess.DEVNULL)
        state=json.loads((args.out/'monitor-state.json').read_text(encoding='utf-8'))
        reason=stop_reason(state,time.time(),cutoff.timestamp())
        if reason:
            request=ApiCancelKernelSessionRequest();request.kernel_session_id=proof['session_id']
            with api.build_kaggle_client() as client:
                response=client.kernels.kernels_api_client.cancel_kernel_session(request)
            if response.error_message:raise RuntimeError(response.error_message)
            record={**proof,'requested_at':dt.datetime.now(dt.timezone.utc).isoformat(),'reason':reason,
                'sft_evaluations':sum(r.get('arm')=='sft' for r in state['evaluations']),
                'data_not_deleted':True,'retrieve_and_verify_before_followup':True}
            (args.out/'quota-cancel-request.json').write_text(json.dumps(record,indent=2)+'\n',encoding='utf-8')
            print('SOURCE_CANCEL_REQUESTED',json.dumps(record),flush=True);return
        time.sleep(60)


if __name__=='__main__':main()
