"""Quota-bounded continuation from already collected data or an SFT checkpoint.

No control rerun, no old PPO-probability reuse, no fabricated advantages.
"""
import argparse
import copy
import json
import random
import sys
import time
from pathlib import Path

from pipeline_common import dump, sha


def verify_checkpoint(folder):
    folder=Path(folder)
    proof=json.loads((folder/'checkpoint.json').read_text())
    if proof['schema']!='gga-branch-pilot-checkpoint-v1':raise ValueError('unknown checkpoint')
    for name,expected in proof['files_sha256'].items():
        path=(folder/name).resolve()
        if not path.is_relative_to(folder.resolve()) or not path.is_file() or sha(path)!=expected:
            raise ValueError('checkpoint missing/corrupt: '+name)
    return json.loads((folder/'policy.json').read_text())


def choose_checkpoint(source):
    final=source/'checkpoints/sft-final'
    periodic=sorted((source/'checkpoints').glob('sft-[0-9]*'),key=lambda p:int(p.name.split('-')[-1]),reverse=True)
    # A cancellation may interrupt a checkpoint write. Only a complete SHA
    # certificate can make a checkpoint resumable; otherwise use an earlier one.
    for folder in [final,*periodic]:
        if not (folder/'checkpoint.json').is_file():continue
        try:info=verify_checkpoint(folder)
        except (ValueError,OSError):continue
        if folder==final:return folder,True,None,info
        completed=int(folder.name.split('-')[-1])
        if info['policy_version']!=944+completed:continue
        return folder,False,completed,info
    return None,False,0,None


def load_data(source,cfg):
    from correction_data import deduplicate,data_gate
    from grounded_collection import suffix_rows
    train=json.loads((source/'correction-train.json').read_text())
    validation=json.loads((source/'correction-validation.json').read_text())
    # A cancel can occur between a written positive demonstration and the next
    # game-level dataset flush. Recover only existing, fully recorded material.
    for gi,game in enumerate(cfg['train_games']):
        seed=cfg['train_seeds'][3]+gi*100
        path=source/'public-demonstrations'/game/str(seed)/'factual.json'
        if not path.is_file():continue
        factual=json.loads(path.read_text())
        if factual.get('source')!='public-teacher' or factual.get('outcome',0)<.05:continue
        records=[r['call_record'] for r in factual['calls']]
        actions=[{'trace':step['trace']} for step in factual['steps'] if not step.get('unexecuted')]
        rows=suffix_rows(records,actions,game,seed,{'source':'written public demonstration recovered after cancel',
            'final_reading':factual['final_reading'],'individual_call_causal_effect_verified':False})
        for row in rows:row['supervision_kind']='verified-positive-demonstration'
        validation.extend(rows)
    train=deduplicate(train);ids={r['id'] for r in train}
    validation=[r for r in deduplicate(validation) if r['id'] not in ids]
    train_gate=data_gate(train,cfg['train_games'],cfg['dataset']['train_gate'])
    val_gate=data_gate(validation,cfg['train_games'],cfg['dataset']['validation_gate'])
    if not train_gate['passed'] or not val_gate['passed']:
        raise ValueError('budget continuation data gate failed: '+str((train_gate,val_gate)))
    return train,validation,{'train':train_gate,'validation':val_gate}


def ppo_ready(records,minimum,games):
    return len(records)>=minimum and len({r['game'] for r in records})>=games


def run(cfg,source,out):
    from context_experiment import setup
    rollout,environment=setup(cfg)
    import torch
    from training.distributed_context import DistributedContext
    from training.registry import get_game
    from training.joint_policy import parameter_digest
    from pipeline_policy import make_policy,stream_update
    from context_budget_evaluation import verify_input
    from offline_ocr import prepare_input,OCRProcess
    from grounded_experiment import evaluate,supervised_validation,retention_rows
    from branch_experiment import correction_sample,save_checkpoint,persist_factual
    from branch_rollout import collect_factual,collect_nodes
    from ppo_preflight import request_from_row,verify
    from pipeline_common import write_analysis

    verify_input(Path(cfg['input']),json.loads((Path(cfg['input'])/cfg['input_manifest']).read_text()),cfg['runtime'])
    train,validation,quality=load_data(source,cfg)
    dump(out/'data-quality.json',quality)
    dump(out/'correction-train.json',train);dump(out/'correction-validation.json',validation)
    previous_validation=source/'validation-before-sft.json'
    if previous_validation.is_file():
        proof=json.loads(previous_validation.read_text())
        if {r['id'] for r in proof['rows']}=={r['id'] for r in validation}:
            dump(out/'validation-before-sft.json',proof)
    checkpoint,done,completed,info=choose_checkpoint(source)
    policy=make_policy(cfg,'cuda:0',checkpoint or cfg['initial_checkpoint'],resume=bool(checkpoint))
    if 'RTX PRO 6000' not in torch.cuda.get_device_name(0).upper():raise ValueError('retain approved GPU')
    if info and parameter_digest(policy.model)!=info['trainable_sha256']:raise ValueError('resume weights differ')
    if not checkpoint and policy.version!=944:raise ValueError('initial policy must be944')
    ctx=DistributedContext(0,1,gradient_backend='nccl')
    stop=lambda:time.time()>cfg['deadline_unix']-cfg['evaluation_reserve_seconds']
    dump(out/'environment.json',{**environment,'device':torch.cuda.get_device_name(0),
        'source_checkpoint':str(checkpoint),'initial_version':policy.version,'quota_hard_deadline':cfg['deadline_unix'],
        'reference':258,'protocol':'quota-budget-v1','official_kaggle_score':False})
    for arm in ['frozen','group-ppo']:
        rows=json.loads((source/(arm+'-evaluation.json')).read_text())
        if len(rows)!=len(cfg['eval_games'])*len(cfg['eval_seeds']):raise ValueError('incomplete saved control')
        dump(out/(arm+'-evaluation.json'),rows)
        for row in rows:
            print('GROUNDED_REAL_GAME',json.dumps({**{k:row.get(k) for k in
                ['arm','game','seed','raw_score','started','fallback_steps','latency_mean_s']},'reused':True}),flush=True)
    bundle,site=prepare_input(cfg['input_root'],out/'perception-worker',manifest_sha256=cfg['perception_manifest_sha256'])
    try:
        with OCRProcess(sys.executable,bundle,site_dir=site) as raw_ocr:
            cache={}
            def ocr(image):
                import hashlib
                key=hashlib.sha256(image).hexdigest()
                if key not in cache:
                    cache[key]=raw_ocr(image)
                    if len(cache)>256:cache.pop(next(iter(cache)))
                return copy.deepcopy(cache[key])
            data=Path(cfg['warmup_data'])
            warm=json.loads((data/'train.jsonl').open().readline())
            dump(out/'probability-preflight.json',verify(policy,request_from_row(warm,data)))
            if not done:
                supervised_validation(policy,validation,out/'validation-resume-before-sft.json')
                teachers=[correction_sample(policy,row) for row in train]
                for record in teachers:record['weight']=2.
                retained=retention_rows(policy,cfg)
                training=teachers*cfg['dataset']['correction_replay']+retained
                batch_size=cfg['minibatch_calls_per_rank'];counter=0;reports=[]
                for epoch in range(cfg['dataset']['sft_epochs']):
                    order=list(range(len(training)));random.Random(cfg['sampling_seed']+epoch).shuffle(order)
                    for offset in range(0,len(order),batch_size):
                        counter+=1
                        if counter<=completed:continue
                        if stop():raise InterruptedError('save time for evaluation before quota')
                        batch=[training[i] for i in order[offset:offset+batch_size]]
                        for record in batch:record['sample'].version=policy.version
                        report=stream_update(policy,ctx,batch,{**cfg,'learning_rate':cfg['warmup_lr']},supervised=True,should_stop=stop)
                        reports.append(report)
                        dump(out/'sft-training.json',{'prior_updates':completed,'updates':reports,'completed_batches':counter,
                            'unique_corrections':len(train),'retention_rows':len(retained)})
                        if counter%16==0:save_checkpoint(policy,out/f'checkpoints/sft-{counter:04}',arm='budget',phase='sft',cfg=cfg)
            save_checkpoint(policy,out/'checkpoints/sft-final',arm='budget',phase='sft',cfg=cfg)
            supervised_validation(policy,validation,out/'validation-after-sft.json')
            existing=json.loads((source/'sft-evaluation.json').read_text()) if done and (source/'sft-evaluation.json').is_file() else []
            for row in existing:
                print('GROUNDED_REAL_GAME',json.dumps({**{k:row.get(k) for k in
                    ['arm','game','seed','raw_score','started','fallback_steps','latency_mean_s']},'reused':True}),flush=True)
            policy.temperature=cfg['budget']['eval_temperature']
            sft=evaluate(policy,rollout,cfg,out,'sft',ocr,existing=existing)
            dump(out/'sft-evaluation.json',sft)
            policy.temperature=cfg['budget']['ppo_temperature']
            policy.samples.clear();policy.calls.clear()
            records=[];nodes=[]
            collect_end=min(time.time()+cfg['budget']['collection_seconds'],cfg['deadline_unix']-cfg['evaluation_reserve_seconds'])
            order=['general_maze_v1','general_memory_v1','general_target_v1']
            for round_index in range(cfg['budget']['max_ppo_rounds']):
                for name in order:
                    if time.time()>=collect_end:break
                    gi=cfg['train_games'].index(name);seed=cfg['ppo_train_seed']+round_index+gi*100
                    game=get_game(name,store=Path(cfg['runtime'])/'data/games')
                    bcfg={**cfg,'sampling_seed':cfg['sampling_seed']+seed,'deadline_unix':collect_end+600,
                        'branch':{**cfg['branch'],'horizon_seconds':cfg['budget']['horizons'][name]}}
                    factual=collect_factual(policy,game,seed,bcfg['sampling_seed'],bcfg,ocr)
                    folder=out/'ppo-data'/name/str(seed);persist_factual(factual,folder,torch)
                    current=[]
                    def capture(items):
                        for record in items:record['behavior_temperature']=policy.temperature
                        current[:]=items
                        dump(out/'ppo-coverage.json',{'records':len(records)+len(current),
                            'games':dict(__import__('collections').Counter(r['game'] for r in records+current)),
                            'behavior_version':policy.version,'behavior_temperature':policy.temperature})
                        torch.save([{**r,'sample':r['sample'].__dict__} for r in records+current],out/'ppo-experience.pt')
                    def on_node(report):
                        nodes.append({'game':name,'seed':seed,**report})
                        dump(out/'ppo-nodes.json',nodes)
                        print('GROUNDED_PPO_NODE',json.dumps({'game':name,'seed':seed,'call_index':report['call_index'],
                            'credit':report.get('credit'),'reason':report.get('reason')}),flush=True)
                    try:collect_nodes(policy,game,factual,bcfg,ocr,on_node,on_records=capture)
                    except InterruptedError:pass
                    records.extend(current)
                    if ppo_ready(records,cfg['budget']['preferred_min_records'],3):break
                if time.time()>=collect_end or ppo_ready(records,cfg['budget']['preferred_min_records'],3):break
            ready=ppo_ready(records,cfg['budget']['minimum_records'],cfg['budget']['minimum_games'])
            report=stream_update(policy,ctx,records,cfg,should_stop=stop) if ready else {'updated':False,'optimizer_steps':0,'reason':'insufficient native PPO signal within quota budget'}
            dump(out/'ppo-training.json',report)
            save_checkpoint(policy,out/'checkpoints/ppo-final',arm='budget',phase='ppo',cfg=cfg)
            policy.temperature=cfg['budget']['eval_temperature']
            final=evaluate(policy,rollout,cfg,out,'sft-ppo',ocr)
            control=json.loads((out/'group-ppo-evaluation.json').read_text())
            frozen=json.loads((out/'frozen-evaluation.json').read_text())
            write_analysis(out/'versus-group',control,final,labels=('existing group PPO','budget SFT + fresh PPO'))
            write_analysis(out/'versus-frozen',frozen,final,labels=('frozen944','budget SFT + fresh PPO'))
            write_analysis(out/'ppo-effect',sft,final,labels=('SFT','SFT + fresh PPO'))
            dump(out/'status.json',{'status':'complete','sft_executed':True,'ppo_executed':bool(report.get('updated')),
                'ppo_records':len(records),'ppo_games':sorted({r['game'] for r in records}),
                'ppo_steps':report.get('optimizer_steps',0),'sft_unique_rows':len(train),
                'sft_resumed_from_checkpoint':bool(checkpoint),'control_reused':True,
                'evaluation_cases':32,'reference':258,'kl_beta':cfg['kl_beta'],'target_kl':cfg['target_kl'],
                'official_kaggle_score':False})
    finally:
        if torch.distributed.is_initialized():torch.distributed.destroy_process_group()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True)
    p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    args=p.parse_args();args.out.mkdir(parents=True,exist_ok=False)
    try:run(json.loads(args.config.read_text()),args.source.resolve(),args.out.resolve())
    except BaseException as error:
        dump(args.out/'status.json',{'status':'paused' if isinstance(error,InterruptedError) else 'failed',
            'error':repr(error),'retained_checkpoints':True});raise
