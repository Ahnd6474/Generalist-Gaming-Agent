"""Read-only exact-version monitoring and verified final model retrieval."""
import argparse
from contextlib import contextmanager
from datetime import datetime,timezone
import json
from pathlib import Path
import subprocess
import sys
import time
from email.utils import parsedate_to_datetime
from scripts.prepare_critic_ppo import ROOT,OUT,dump


def buffer_members(cache):
    """Also recover failed/pending retry payloads, not only accepted cases."""
    members = {}
    items = list(cache['entries'].values())
    items.extend(item for attempts in cache.get('attempts', {}).values() for item in attempts)
    for item in items:
        name = item['file']
        if name != Path(name).name or '\\' in name:
            raise ValueError('invalid buffer file')
        if name in members and members[name]['sha256'] != item['sha256']:
            raise ValueError('conflicting buffer hash')
        members[name] = item
    return list(members.values())


@contextmanager
def snapshot_lock(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+b') as stream:
        if stream.tell() == 0: stream.write(b'0'); stream.flush()
        stream.seek(0)
        try:
            if sys.platform == 'win32':
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            yield False
            return
        try:
            yield True
        finally:
            stream.seek(0)
            if sys.platform == 'win32': msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else: fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def snapshot():
    with snapshot_lock(OUT/'monitor.lock') as acquired:
        if not acquired:
            print('PPO_SNAPSHOT_ALREADY_RUNNING', flush=True)
            return False
        return _snapshot()


def _snapshot():
    from scripts.kaggle_identity import api_for
    r=json.loads((OUT/'run-upload.json').read_text());profile=r.get('profile','flowkite');owner=r['kernel'].split('/')[0]
    api=api_for(profile);slug=r['kernel'].split('/')[1]
    state=json.loads(str(api.kernels_status(r['kernel']+'/'+str(r['version']))))
    cmd=[sys.executable,'-X','utf8',str(ROOT/'scripts/fetch_ui_kaggle_logs.py'),'--gpu','--owner',owner,
        '--profile',profile,'--slug',slug,'--version',str(r['version']),'--root',str(OUT)]
    with (OUT/'log-fetch.log').open('w',encoding='utf-8') as f:fetched=subprocess.run(cmd,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,timeout=60)
    log=OUT/'gpu-live.log';events=[]
    if log.exists():
        lines=log.read_text(encoding='utf-8').splitlines()
        for line in lines:
            if line.startswith('data: '):
                try:events.append(json.loads(line[6:]))
                except ValueError:pass
        if not events:
            try:events=json.loads('\n'.join(l for l in lines if not l.startswith('SNAPSHOT_READ_ENDED ')))
            except ValueError:pass
    text=''.join(e.get('data','') for e in events);parsed={}
    for line in text.splitlines():
        if line.startswith('CALL_') or line.startswith('STARTUP_PHASE ') or line.startswith('REPAIR_') or line.startswith('OUTCOME_'):
            tag,_,body=line.partition(' ')
            try:parsed.setdefault(tag,[]).append(json.loads(body))
            except ValueError:pass
    steps=parsed.get('CALL_PPO_STEP',[]);rollouts=parsed.get('CALL_PPO_ROLLOUT',[])
    result={'checked_at':datetime.now(timezone.utc).isoformat(),'kernel':r['kernel'],'version':r['version'],'kernel_status':state,
        'telemetry_available':fetched.returncode==0 and bool(events),
        'log_snapshot_at':datetime.fromtimestamp(log.stat().st_mtime,timezone.utc).isoformat() if events else None,
        'gpu_allocated':'ALLOCATED_GPU' in text,'model_loaded':bool(parsed.get('CALL_PPO_MODEL_READY')),
        'optimizer_steps_observed':len(steps),'optimizer_step_observed':bool(steps),'latest_optimizer_step':steps[-1] if steps else None,
        'rollouts_completed':len(rollouts),'last_rollout':rollouts[-1] if rollouts else None,'cycles':parsed.get('CALL_PPO_CYCLE',[]),
        'evaluations':parsed.get('CALL_PPO_EVAL',[]),'traceback_observed':'Traceback (most recent call last)' in text,
        'sequential_stages':parsed.get('CALL_PPO_SEQUENCE',[]),
        'startup_phases':parsed.get('STARTUP_PHASE',[]),
        'latest_collection':parsed.get('CALL_PPO_COLLECTION',[None])[-1],
        'completed_round_buffers':parsed.get('CALL_PPO_ROUND_READY',[]),
        'parity_failures':parsed.get('CALL_PPO_PARITY_FAILURE',[]),
        'proximal_scoring':parsed.get('CALL_PPO_PROXIMAL_SCORE',[None])[-1],
        'rollout_correction':parsed.get('CALL_PPO_ROLLOUT_CORRECTION',[None])[-1],
        'storage':parsed.get('CALL_PPO_STORAGE',[None])[-1],
        'storage_guards':parsed.get('CALL_PPO_STORAGE_GUARD',[]),
        'latest_gradient_accumulation':parsed.get('CALL_PPO_ACCUMULATE',[None])[-1],
        'batch_diagnostics':parsed.get('CALL_PPO_BATCH_DIAGNOSTIC',[]),
        'signal_quality':parsed.get('CALL_PPO_SIGNAL_QUALITY',[]),
        'signal_next':parsed.get('CALL_PPO_SIGNAL_NEXT',[]),
        'update_movement':parsed.get('CALL_PPO_UPDATE_MOVEMENT',[]),
        'verified_call_credit':parsed.get('CALL_PPO_VERIFIED_CREDIT',[]),
        'level_replay_plans':parsed.get('CALL_PPO_LEVEL_PLAN',[]),
        'value_and_cost_updates':parsed.get('OUTCOME_PPO_VALUE_AND_COST',[]),
        'verified_progress':parsed.get('CALL_PPO_VERIFIED_PROGRESS',[]),
        'success_gates':parsed.get('CALL_PPO_SUCCESS_GATE',[]),
        'success_progress':parsed.get('CALL_PPO_SUCCESS_PROGRESS',[]),
        'critic_quality_gates':parsed.get('CALL_PPO_CRITIC_QUALITY',[]),
        'inherited_buffer':parsed.get('CALL_PPO_BUFFER_REUSE',[None])[-1],
        'buffer_copy':parsed.get('CALL_PPO_BUFFER_COPY',[None])[-1],
        'repair_stage':parsed.get('REPAIR_STAGE',[None])[-1],
        'repair_selection':parsed.get('REPAIR_SELECTED',[None])[-1],
        'repair_evaluations':parsed.get('REPAIR_EVAL',[]),
        'repair_sft':parsed.get('REPAIR_SFT',[None])[-1],
        'repair_data_gate':parsed.get('REPAIR_DATA_GATE',[None])[-1],
        'KL_penalty':0,'target_KL_stop':False}
    if not events:
        # No logs is unknown execution state, never evidence of zero updates
        # or an unallocated GPU. Status/quota can advance before logs publish.
        for key in ['gpu_allocated','model_loaded','optimizer_steps_observed','optimizer_step_observed',
                    'rollouts_completed','traceback_observed']:result[key]=None
    dump(OUT/'latest-status.json',result);print(json.dumps(result,ensure_ascii=False),flush=True)
    terminal=state.get('status') in {'COMPLETE','ERROR','CANCELLED','CANCELED','CANCEL_ACKNOWLEDGED'}
    if not terminal:return False
    from scripts.fetch_ui_training_result import fetch
    deployment=json.loads((OUT/'deployment.json').read_text())
    sequential=deployment.get('execution_mode')=='all_game_rounds'
    errors=[];output=OUT/'output';prefix=deployment.get('result_prefix','gga-critic-ppo-results/')
    names=['status.json','latest.json','training-audit.zip','environment.json','comparison.json','pilot-selection.json',
        'critic-warmup.json','before-pilot.json','after-ppo.json','best-observed.json','sealed-after-only.json',
        'pilot-mc-update.json','pilot-linear-update.json','pilot-mlp-update.json']
    if sequential:names=['status.json','latest.json','training-audit.zip','environment.json','comparison.json',
                         'before-ppo.json','after-ppo.json','sequential-state.json']
    if parsed.get('CALL_PPO_PARITY_FAILURE'): names.append('parity-failure.json')
    if parsed.get('CALL_PPO_STORAGE_GUARD'): names.append('storage-failure.json')
    if parsed.get('REPAIR_STAGE'):
        names.extend(['repair-state.json','repair-comparison.json','model-selection.json',
            'selected-before.json','after-sft.json','correction-gate.json','repair-training-plan.json',
            'bootstrap-sft-progress.json','correction-sft-progress.json','target-motion-mse-training.json',
            'validation-before.json','validation-after-sft.json','validation-after-ppo.json','repair-failure.json'])
    for name in names:
        try:fetch(api,owner,r['version'],name,output/name,slug=slug,prefix=prefix)
        except Exception as error:
            if getattr(getattr(error,'response',None),'status_code',None)==429:raise
            errors.append({'file':name,'error':type(error).__name__})
    latest=output/'latest.json'
    if latest.is_file():
        saved=json.loads(latest.read_text());folder=saved['checkpoint'];target=output/folder
        try:
            fetch(api,owner,r['version'],folder+'/checkpoint.json',target/'checkpoint.json',slug=slug,prefix=prefix)
            cert=json.loads((target/'checkpoint.json').read_text())
            for name,digest in cert['files_sha256'].items():
                path=(target/name).resolve()
                if not path.is_relative_to(target.resolve()):raise ValueError('unsafe checkpoint output')
                fetch(api,owner,r['version'],folder+'/'+name,path,digest,slug=slug,prefix=prefix)
        except Exception as error:errors.append({'file':folder,'error':type(error).__name__})
    if sequential and (output/'sequential-state.json').is_file():
        sequence=json.loads((output/'sequential-state.json').read_text())
        if deployment['config'].get('retrieve_round_checkpoints'):
            for round_index in range(1,sequence['round']+1):
                folder=f'checkpoints/round-{round_index}';target=output/folder
                try:
                    fetch(api,owner,r['version'],folder+'/checkpoint.json',target/'checkpoint.json',slug=slug,prefix=prefix)
                    cert=json.loads((target/'checkpoint.json').read_text())
                    for name,want in cert['files_sha256'].items():
                        path=(target/name).resolve()
                        if not path.is_relative_to(target.resolve()):raise ValueError('unsafe round checkpoint output')
                        fetch(api,owner,r['version'],folder+'/'+name,path,want,slug=slug,prefix=prefix)
                except Exception as error:errors.append({'file':folder,'error':type(error).__name__})
        if sequence['stage'] in {'collect','update'}:
            name=f'round-buffers/round-{sequence["round"]:04d}/manifest.json'
            try:
                fetch(api,owner,r['version'],name,output/name,slug=slug,prefix=prefix)
                cache=json.loads((output/name).read_text())
                for item in buffer_members(cache):
                    if item['file']!=Path(item['file']).name:raise ValueError('invalid buffer file')
                    member=str(Path(name).parent/item['file']).replace('\\','/')
                    fetch(api,owner,r['version'],member,output/member,item['sha256'],slug=slug,prefix=prefix)
            except Exception as error:errors.append({'file':name,'error':type(error).__name__})
    dump(OUT/'retrieval.json',{'kernel_status':state,'download_errors':errors,'checked_at':result['checked_at']})
    if state.get('status')=='COMPLETE' and (output/'comparison.json').is_file():
        report=json.loads((output/'comparison.json').read_text());before={(x['game'],x.get('seed')):x for x in report['before']}
        pairs=[{'game':x['game'],'seed':x.get('seed'),'before':before[(x['game'],x.get('seed'))].get('normalized_score'),'after':x.get('normalized_score'),
            'raw_before':before[(x['game'],x.get('seed'))].get('raw_score'),'raw_after':x.get('raw_score')} for x in report['after'] if (x['game'],x.get('seed')) in before]
        valid=[x for x in pairs if isinstance(x['before'],(int,float)) and isinstance(x['after'],(int,float))]
        dump(OUT/'result-summary.json',{'games':pairs,'valid_pairs':len(valid),
            'before_mean':sum(x['before'] for x in valid)/max(1,len(valid)),
            'after_mean':sum(x['after'] for x in valid)/max(1,len(valid)),
            'scope':report.get('scope','real-time variance; not official Kaggle score'),
            'pilot':json.loads((output/'pilot-selection.json').read_text()) if (output/'pilot-selection.json').is_file() else None})
    return True


def monitor(*,once=False,poll_seconds=300,max_polls=400):
    if poll_seconds<60:raise ValueError('monitor polling must be at least60 seconds apart')
    for _ in range(max_polls):
        delay=poll_seconds
        try:done=snapshot()
        except Exception as error:
            try:terminal=json.loads((OUT/'latest-status.json').read_text()).get('kernel_status',{}).get('status')
            except (OSError,ValueError):terminal=None
            if terminal in {'COMPLETE','ERROR','CANCELLED','CANCELED','CANCEL_ACKNOWLEDGED'}:
                dump(OUT/'monitor-terminal-error.json',{'status':terminal,'error_type':type(error).__name__,
                    'automatic_retry':False,'reason':'terminal result-processing error; do not refetch completed artifacts repeatedly'})
                print('PPO_MONITOR_STOPPED_AFTER_TERMINAL_ERROR',type(error).__name__,flush=True)
                return
            response=getattr(error,'response',None)
            if response is not None and response.status_code in {429,503}:
                retry=response.headers.get('Retry-After','')
                try:delay=max(delay,float(retry))
                except ValueError:
                    try:delay=max(delay,(parsedate_to_datetime(retry)-datetime.now(timezone.utc)).total_seconds())
                    except (ValueError,TypeError):delay=max(delay,600)
            print('PPO_MONITOR_RETRY',type(error).__name__,'delay_s',delay,flush=True);done=False
        if done or once:return
        time.sleep(delay)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--once',action='store_true');p.add_argument('--revision2',action='store_true');p.add_argument('--root',type=Path)
    p.add_argument('--poll-seconds',type=int,default=300);a=p.parse_args()
    if a.revision2:OUT=ROOT/'.tools/critic-ppo-v2'
    if a.root:
        OUT=a.root.resolve()
        if not OUT.is_relative_to(ROOT/'.tools'):raise ValueError('project .tools root required')
    monitor(once=a.once,poll_seconds=a.poll_seconds)
