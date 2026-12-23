"""Policy712 bottleneck diagnosis and matched serial/1/2/4-environment benchmark."""
from __future__ import annotations
import argparse,hashlib,json,os,platform,statistics,time
from pathlib import Path
from pipeline_common import dump


def percentile(values,q):
    values=sorted(values)
    return values[min(len(values)-1,max(0,__import__('math').ceil(len(values)*q)-1))] if values else None


def summarize(run):
    rows=run['episodes'];calls=run['calls'];seconds=run['wall_s']
    latencies=[v for row in rows for v in row['client_call_latencies_s']]
    if len(latencies)!=len(calls):raise ValueError('server/client inference count mismatch')
    batches={}
    for c in calls:batches[c.get('batch_size',1)]=batches.get(c.get('batch_size',1),0)+1
    return {'concurrency':run['concurrency'],'decoder':run['decoder'],'completed_games':len(rows),
        'wall_s':seconds,'startup_to_first_ready_s':run['startup_to_first_ready_s'],
        'games_per_hour':len(rows)*3600/seconds,'model_requests_per_s':len(calls)/seconds,
        'output_tokens_per_s':sum(c['completion_tokens'] for c in calls)/seconds,
        'accepted_inputs_per_s':sum(r['action_audit']['accepted_non_skip_inputs'] for r in rows)/seconds,
        'model_calls':len(calls),'latency_mean_s':statistics.mean(latencies) if latencies else None,
        'latency_p50_s':percentile(latencies,.5),'latency_p95_s':percentile(latencies,.95),
        'queue_p95_s':percentile([c['queue_s'] for c in calls],.95),'requests_by_batch_size':batches,
        'scores_by_game':[{'game':r['game'],'seed':r['seed'],'score':r['raw_score'],'started':r['started'],
            'non_skip_steps':r['non_skip_steps'],'fallback_steps':r['fallback_steps']} for r in rows],
        'note':'throughput includes browser startup and IPC; latency is worker-observed request round trip including queue; model warm-up excluded; raw game scores not averaged together'}


def run(cfg,out):
    from context_experiment import setup
    _,environment=setup(cfg)
    from frozen_policy import FrozenPolicy
    from ppo_preflight import request_from_row
    from eval_inference import complete_batch
    from structured_actions import complete
    from inference_profile import ForwardProfile
    from parallel_evaluation import run_parallel,request_seed
    root=Path(cfg['input']).resolve();manifest=json.loads((root/'policy-loss-audit-input.json').read_text())
    for name,expected in manifest['files_sha256'].items():
        path=(root/name).resolve()
        if not path.is_relative_to(root) or hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
            raise ValueError('input integrity failed: '+name)
    policy=FrozenPolicy(cfg['model'],root/'policies/policy712',712)
    device=policy.torch.cuda.get_device_name(0)
    if 'RTX PRO 6000' not in device.upper():raise ValueError('requires authorized RTX Pro6000: '+device)
    before=policy.digest();environment.update(device=device,cuda=policy.torch.version.cuda,
        cpu_count=os.cpu_count(),platform=platform.platform(),policy_version=712,harness=cfg['benchmark_harness'])
    dump(out/'environment.json',environment)
    rows=[json.loads(line) for line in (root/'validation/validation.jsonl').read_text().splitlines()]
    selected=[];seen=set()
    for row in rows:
        game=row.get('game',row.get('game_id'))
        if row.get('role')=='main' and game not in seen:
            selected.append(row);seen.add(game)
        if len(selected)>=4:break
    if not selected:raise ValueError('no profiling examples')
    requests=[request_from_row(row,root/'validation') for row in selected]
    complete_batch(policy,[requests[0]],[55]);policy.calls.clear();policy.samples.clear()
    profile=[];policy.profile_inference=True
    for mode in ('legacy','evaluation'):
        for i,request in enumerate(requests):
            seed=request_seed(1927000,i+1);policy.calls.clear();policy.samples.clear()
            policy.torch.manual_seed(seed);policy.torch.cuda.manual_seed_all(seed)
            policy.torch.cuda.reset_peak_memory_stats()
            with ForwardProfile(policy) as forward:
                if mode=='legacy':responses=[complete(policy,request)]
                else:responses,_=complete_batch(policy,[request],[seed])
            call=policy.calls[-1]
            profile.append({'mode':mode,'case':i,'seed':seed,'usage':responses[0]['usage'],
                'valid':responses[0]['choices'][0]['finish_reason']=='stop','response':responses[0]['choices'][0]['message']['content'],
                'profile':call['inference_profile'],'forward':forward.summary,
                'peak_allocated_bytes':policy.torch.cuda.max_memory_allocated()})
            dump(out/'bottleneck-profile.json',profile)
            print('INFERENCE_PROFILE',mode,i,json.dumps(call['inference_profile']),flush=True)
    # Prove real multimodal batching works before starting a long benchmark.
    responses,records=complete_batch(policy,requests,[1928000+i for i in range(len(requests))])
    valid_count=sum(r['choices'][0]['finish_reason']=='stop' for r in responses)
    if not valid_count:raise ValueError('multimodal batch preflight produced no complete response')
    from structured_actions import validate_target
    for request,response in zip(requests,responses):
        if response['choices'][0]['finish_reason']=='stop':
            validate_target(json.loads(response['choices'][0]['message']['content']),request['response_schema'])
    dump(out/'batch-preflight.json',{'batch_size':len(requests),'valid_count':valid_count,'responses':responses,
        'request_seeds':[1928000+i for i in range(len(requests))]})
    # A short operator trace is diagnostic only; scored gameplay has no hooks.
    with policy.torch.profiler.profile(activities=[policy.torch.profiler.ProfilerActivity.CPU,
            policy.torch.profiler.ProfilerActivity.CUDA],record_shapes=True) as profiler:
        complete_batch(policy,[requests[0]],[1929000])
    profiler.export_chrome_trace(str(out/'torch-profile.json'))
    (out/'torch-profile.txt').write_text(profiler.key_averages().table(sort_by='self_device_time_total',row_limit=30))
    policy.calls.clear();policy.samples.clear()
    conditions=[('legacy_1','legacy',1),('eval_1','evaluation',1),('eval_2','evaluation',2),('eval_4','evaluation',4)]
    plan=[]
    for si,seed in enumerate(cfg['benchmark_seeds']):
        order=conditions if si%2==0 else list(reversed(conditions))
        for name,decoder,concurrency in order:
            cases=[]
            for gi,game in enumerate(cfg['benchmark_games']):
                cases.append({'game':game,'seed':seed,'condition':name,'label':f'{name}-{game}-{seed}',
                    'sampling_seed':cfg['benchmark_sampling_seed']+gi*len(cfg['benchmark_seeds'])+si,
                    'seconds':cfg['base_config']['eval_seconds_by_game'].get(game,cfg['base_config']['eval_seconds'])})
            plan.append({'condition':name,'decoder':decoder,'concurrency':concurrency,'seed':seed,'cases':cases})
    dump(out/'plan.json',{'rounds':plan,'same_policy':712,'same_harness':cfg['benchmark_harness'],
        'request_rng':'sha256(episode sampling seed:call index), independent of batching',
        'order':'reversed on second seed; all games/seeds identical across conditions',
        'real_time':True,'training':False})
    results=[]
    for entry in plan:
        directory=out/(entry['condition']+'-'+str(entry['seed']));directory.mkdir(exist_ok=False)
        started=time.monotonic()
        result=run_parallel(policy,cfg,entry['cases'],directory,concurrency=entry['concurrency'],decoder=entry['decoder'])
        dump(directory/'run.json',result)
        summary=summarize(result);summary.update(condition=entry['condition'],seed=entry['seed'])
        results.append(summary);dump(out/'throughput-results.json',results)
        print('THROUGHPUT_ROUND',json.dumps({k:v for k,v in summary.items() if k!='scores_by_game'}),flush=True)
    if before!=policy.digest():raise ValueError('benchmark changed policy weights')
    dump(out/'status.json',{'status':'complete','policy':712,'adapter_digest':before,'weights_unchanged':True,
        'live_cases':sum(x['completed_games'] for x in results),'rounds':len(results),'optimizer_created':False})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    args=p.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    try:run(json.loads(args.config.read_text()),args.out)
    except BaseException as error:
        dump(args.out/'status.json',{'status':'failed','error':repr(error),'partial_results_retained':True});raise
