"""Process-isolated realtime games sharing one inference-only batching server."""
from __future__ import annotations

import hashlib,json,multiprocessing as mp,os,time,traceback
from multiprocessing.connection import wait
from pathlib import Path


def request_seed(seed,index):
    return int.from_bytes(hashlib.sha256(f'{seed}:{index}'.encode()).digest()[:8],'little')%(2**63-1)


class RemoteEvaluationPolicy:
    supports_tool_ppo=False
    def __init__(self,connection,version,sampling_seed):
        import torch
        self.torch=torch;self.connection=connection;self.version=version;self.sampling_seed=sampling_seed
        self.next_id=0;self.samples=[];self.calls=[];self.client_latencies=[]
    def complete(self,request):
        import torch
        from eval_inference import EvaluationSample
        self.next_id+=1;submitted=time.monotonic()
        self.connection.send({'op':'infer','request':request,'seed':request_seed(self.sampling_seed,self.next_id),
            'submitted':submitted,'request_index':self.next_id})
        reply=self.connection.recv()
        if reply.get('error'):raise RuntimeError(reply['error'])
        response=reply['response'];record=reply['record'];record['request']=request
        record['latency_s']=time.monotonic()-submitted
        self.client_latencies.append(record['latency_s'])
        self.calls.append(record)
        self.samples.append(EvaluationSample(record['sample_id'],self.version,record['role'],
            torch.tensor(record['generated_token_ids'],dtype=torch.long)))
        return response


def environment_worker(connection,cfg,cases,out):
    # A spawned process owns its browser, environment variables, memory and stack.
    # It never initializes CUDA or loads another model copy.
    os.environ['CUDA_VISIBLE_DEVICES']=''
    try:
        if os.name=='nt' and cfg.get('local_fixture_smoke') and not hasattr(os,'getloadavg'):
            os.getloadavg=lambda:(0.,0.,0.)  # Fixture-only unavailable Linux host metric.
        from context_experiment import setup
        rollout,_=setup(cfg,check_model_environment=False)
        from pipeline_common import dump,episode_metrics
        from game_pipeline import objective_score
        if cfg.get('benchmark_harness','baseline')=='compact_feedback':
            from context_feedback import compact_agent_class
            rollout.MotorDelegatingAgent=compact_agent_class()
        connection.send({'op':'ready'})
        for case in cases:
            policy=RemoteEvaluationPolicy(connection,712,case['sampling_seed'])
            base=cfg['base_config'];label=case['label'];game=case['game'];seed=case['seed']
            ecfg={**base['rollout'],'seconds':case['seconds'],'heldout_games':base['eval_games'],
                'train_games':base['train_games'],'train_seeds':[],
                'eval_seeds':cfg['benchmark_seeds'],'sampling_seed':case['sampling_seed']}
            started=time.monotonic()
            episode,_,_=rollout.play_aligned_episode(policy,Path(out),ecfg,game_id=game,seed=seed,label=label,learn=False)
            if episode['status']!='complete':raise RuntimeError('driver failed: '+label)
            episode['objective_score']=objective_score(episode,Path(out)/label,base)
            dump(Path(out)/label/'episode.json',episode)
            metrics=episode_metrics(Path(out)/label);metrics.update(case,episode_wall_s=time.monotonic()-started)
            metrics['client_call_latencies_s']=policy.client_latencies
            connection.send({'op':'episode','metrics':metrics})
        connection.send({'op':'done'})
    except BaseException as error:
        connection.send({'op':'error','error':repr(error),'traceback':traceback.format_exc()})
    finally:connection.close()


def run_parallel(policy,cfg,cases,out,*,concurrency,decoder,batch_wait_s=.002):
    from pipeline_common import dump
    from eval_inference import complete_batch
    from structured_actions import complete
    if concurrency not in (1,2,4):raise ValueError('supported concurrency: 1,2,4')
    if decoder not in {'legacy','evaluation'} or decoder=='legacy' and concurrency!=1:
        raise ValueError('legacy reference is serial')
    if not cases:raise ValueError('empty benchmark cases')
    context=mp.get_context('spawn');workers=[];connections=[];records=[];episodes=[]
    started=time.monotonic();ready=set();done=set();first_ready=None;last_message=started
    try:
        for rank in range(min(concurrency,len(cases))):
            parent,child=context.Pipe()
            process=context.Process(target=environment_worker,args=(child,cfg,cases[rank::concurrency],str(out)))
            process.start();child.close();workers.append(process);connections.append(parent)
        while len(done)<len(workers):
            active=[c for c in connections if c not in done]
            readable=wait(active,timeout=.5)
            if not readable:
                if time.monotonic()-last_message>180:raise TimeoutError('environment/inference stalled')
                for i,process in enumerate(workers):
                    if not process.is_alive() and connections[i] not in done:raise RuntimeError('environment worker exited')
                continue
            pending=[]
            for connection in readable:
                message=connection.recv();last_message=time.monotonic()
                op=message['op']
                if op=='ready':
                    ready.add(connection)
                    if first_ready is None:first_ready=time.monotonic()
                elif op=='infer':pending.append((connection,message))
                elif op=='episode':
                    episodes.append(message['metrics']);dump(Path(out)/'partial-metrics.json',episodes)
                    m=message['metrics']
                    print('PARALLEL_EVAL_EPISODE',json.dumps({k:m.get(k) for k in
                        ('game','seed','condition','raw_score','started','model_calls','latency_mean_s')}),flush=True)
                elif op=='done':done.add(connection)
                elif op=='error':raise RuntimeError(message['error']+'\n'+message['traceback'])
                else:raise ValueError('unknown environment message')
            # Small bounded microbatch wait; never wait for a fixed batch to fill.
            if pending and concurrency>1:
                until=time.monotonic()+batch_wait_s
                taken={c for c,_ in pending}
                while time.monotonic()<until:
                    eligible=[c for c in active if c not in taken and c not in done]
                    more=wait(eligible,timeout=max(0,until-time.monotonic())) if eligible else []
                    if not more:break
                    for connection in more:
                        # Leave control packets for the outer dispatcher.
                        message=connection.recv()
                        if message['op']=='infer':pending.append((connection,message));taken.add(connection)
                        elif message['op']=='episode':
                            episodes.append(message['metrics']);dump(Path(out)/'partial-metrics.json',episodes)
                        elif message['op']=='ready':ready.add(connection)
                        elif message['op']=='done':done.add(connection)
                        elif message['op']=='error':raise RuntimeError(message['error'])
            if not pending:continue
            policy.samples.clear();policy.calls.clear();requests=[m['request'] for _,m in pending]
            seeds=[m['seed'] for _,m in pending];batch_start=time.monotonic()
            if decoder=='legacy':
                policy.torch.manual_seed(seeds[0]);policy.torch.cuda.manual_seed_all(seeds[0])
                responses=[complete(policy,requests[0])];batch_records=list(policy.calls)
            else:responses,batch_records=complete_batch(policy,requests,seeds)
            now=time.monotonic()
            for (connection,message),response,record in zip(pending,responses,batch_records):
                record.update(queue_s=max(0,batch_start-message['submitted']),
                    rpc_elapsed_s=now-message['submitted'],server_batch_wall_s=now-batch_start)
                transport={k:v for k,v in record.items() if k!='request'}
                connection.send({'response':response,'record':transport})
                records.append({**transport,'completion_tokens':response['usage']['completion_tokens'],
                    'prompt_tokens':response['usage']['prompt_tokens']})
            policy.samples.clear();policy.calls.clear();last_message=time.monotonic()
        if len(episodes)!=len(cases):raise ValueError('missing completed games')
        return {'episodes':episodes,'calls':records,'wall_s':time.monotonic()-started,
            'startup_to_first_ready_s':(first_ready or started)-started,
            'concurrency':concurrency,'decoder':decoder,'batch_wait_s':batch_wait_s,
            'batching':'bounded static microbatch; not continuous batching'}
    finally:
        for connection in connections:connection.close()
        for process in workers:
            process.join(timeout=2)
            if process.is_alive():process.terminate();process.join(timeout=5)
