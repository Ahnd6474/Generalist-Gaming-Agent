"""Submit once after validation, then monitor/download the authorized SFT run."""
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.prepare_model_tool_sft import OUT,CHANGED
from scripts.kaggle_identity import api_for
from scripts.watch_branch_sft_round import dump,monitor,checked


def validate(root=OUT):
    root=Path(root)
    deployment=json.loads((root/'deployment.json').read_text(encoding='utf-8'))
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    if sha(root/'deploy/model-tool-sft.ipynb')!=deployment['notebook_sha256']:raise ValueError('notebook changed')
    if any(sha(ROOT/'kaggle'/n)!=deployment['source_files_sha256'][n] for n in CHANGED):raise ValueError('deployment source changed')
    tests=json.loads((root/'validation.json').read_text(encoding='utf-8'))
    if tests['returncode']!=0 or tests['tests_passed']<50:raise ValueError('related validation did not pass')
    if tests['source_files_sha256']!=deployment['source_files_sha256']:raise ValueError('tests are older than source')
    smoke=json.loads((root/'local-game-smoke/result.json').read_text(encoding='utf-8'))
    if not smoke['replay_verified'] or not smoke['chains']:raise ValueError('actual tool-chain plumbing failed')
    for name in ['tool_curriculum.py','policy_continuation.py','branch_rollout.py','model_candidates.py']:
        if smoke['code_sha256'][name]!=sha(ROOT/'kaggle'/name):raise ValueError('actual game smoke is older than source: '+name)
    if deployment['config'].get('validation_collection')=='model-demonstrations':
        demonstrations=smoke.get('validation_demonstrations',[])
        if len(demonstrations)<2 or not all(d['accepted'] and d['tool_chains'] for d in demonstrations):
            raise ValueError('native model demonstration plumbing not verified')
        if not any('skill' in d['roles'] for d in demonstrations):raise ValueError('sub-agent demonstration not verified')
        if smoke['code_sha256'].get('model_demonstrations.py')!=sha(ROOT/'kaggle/model_demonstrations.py'):
            raise ValueError('model demonstration smoke is stale')
    if deployment['config']['ppo_enabled'] is not False:raise ValueError('PPO must remain off')
    return deployment


def main(root=OUT):
    root=Path(root).resolve()
    if not root.is_relative_to(ROOT/'.tools'):raise ValueError('project .tools required')
    deployment=json.loads((root/'deployment.json').read_text(encoding='utf-8'))
    kernel=deployment['kernel'];slug=kernel.split('/')[1]
    api=api_for('flowkite');receipt=root/'run-upload.json'
    if receipt.is_file():
        monitor(api,root,json.loads(receipt.read_text())['version'],slug=slug,prefix='gga-model-tool-results/');return
    deployment=validate(root)
    previous=json.loads(str(api.kernels_status('flowkite/gga-branch-recovery-sft/1')))
    if previous.get('status') not in {'CANCEL_ACKNOWLEDGED','CANCELED','CANCELLED','COMPLETE'}:
        raise RuntimeError('previous run has not stopped; do not launch duplicate GPU')
    intent=root/'launch-intent.json'
    if intent.is_file():raise RuntimeError('ambiguous launch intent exists; inspect API before retrying')
    dump(intent,{'kernel':kernel,'requested_at':datetime.now(timezone.utc).isoformat(),
        'notebook_sha256':deployment['notebook_sha256'],'automatic_duplicate_retry':False})
    result=api.kernels_push(str(root/'deploy'),timeout='39600',acc='NvidiaRtxPro6000')
    if result.error:raise RuntimeError(result.error)
    saved={'url':result.url,'version':result.version_number,'ppo_enabled':False,
        'requested_gpu':'NvidiaRtxPro6000','internet':False,'sft_optimizer_observed':False,
        'submitted_at':datetime.now(timezone.utc).isoformat(),'max_seconds':39600}
    dump(receipt,saved);checked(root,'submitted',**saved)
    from scripts.kaggle_run_identity import resolve
    try:dump(root/'session-identity.json',resolve(api,'flowkite',slug,result.version_number))
    except Exception as error:dump(root/'session-identity-pending.json',{'type':type(error).__name__,'retry_is_read_only':True})
    monitor(api,root,result.version_number,slug=slug,prefix='gga-model-tool-results/')


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,default=OUT);args=parser.parse_args()
    try:main(args.root)
    except Exception as error:
        checked(args.root,'blocked',error_type=type(error).__name__,reason=str(error).split('https://')[0][:500])
        raise SystemExit(1)
