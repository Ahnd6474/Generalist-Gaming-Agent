"""Human control-window + existing teacher SFT, then paired 38-game evaluation.

This run explicitly accepts user-observed browser inputs as human supervision.
They remain unverified native events and are never admitted to PPO/teacher gates.
"""
from __future__ import annotations
import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path
import random
import time

from pipeline_common import dump
from human_sft_data import load_human


def fixed_validation(rows,per_game=4,seed=2894000):
    groups=defaultdict(list)
    for row in rows:groups[row['game']].append(row)
    rng=random.Random(seed);result=[]
    for _,pool in sorted(groups.items()):
        pool=list(pool);rng.shuffle(pool);result.extend(pool[:per_game])
    return result


def training_schedule(teacher,human,batch_size,seed,epoch=0):
    """Visit every prepared row once; human quotas were balanced by scenario."""
    order=list(range(len(teacher)+len(human)))
    random.Random(seed+epoch).shuffle(order)
    return [order[i:i+batch_size] for i in range(0,len(order),batch_size)]


def row_record(row,root):
    from ppo_preflight import request_from_row
    from agent_runtime import canonical_target
    return {'request':request_from_row(row,root),'target':canonical_target(row['target']),
            'game':row['game'],'role':row['role'],'id':row['id']}


def run(cfg,out):
    if cfg.get('ppo_enabled') is not False:raise ValueError('this experiment is SFT only')
    if cfg.get('allow_human_observed_inputs') is not True:raise ValueError('explicit human SFT authorization required')
    from context_experiment import setup
    rollout,environment=setup(cfg)
    from training.distributed_context import DistributedContext
    from training.joint_policy import parameter_digest
    from train_multigame import load_data,inside
    from pipeline_policy import make_policy,stream_update
    from branch_experiment import correction_sample,save_checkpoint
    from grounded_experiment import evaluate,supervised_validation
    from paired_evaluation import write
    from offline_ocr import prepare_input,OCRProcess
    import torch
    deadline=cfg['deadline_unix'];stop_at=deadline-cfg['evaluation_reserve_seconds']
    teacher_root=Path(cfg['retention_data']);human_root=Path(cfg['human_data'])
    teacher,teacher_sha=load_data(teacher_root)
    human,human_spec=load_human(human_root,allow_human_observed_inputs=True,
        expected_manifest_sha=cfg['human_manifest_sha256'])
    rehearsal=[];rehearsal_root=None
    if cfg.get('rehearsal_data'):
        from observed_rehearsal import load_rehearsal
        rehearsal_root=Path(cfg['rehearsal_data'])
        rehearsal,_=load_rehearsal(rehearsal_root,cfg['rehearsal_manifest_sha256'])
    if set(r['game'] for r in teacher)!=set(cfg['retention_games']):raise ValueError('teacher game coverage differs')
    if (set(r['seed'] for r in teacher+human+rehearsal)&set(cfg['eval_seeds'])):raise ValueError('real evaluation seed overlap')
    vpath=inside(teacher_root,'validation.jsonl')
    validation=fixed_validation([json.loads(s) for s in vpath.read_text(encoding='utf-8').splitlines()],
        cfg.get('validation_per_game',4),cfg['sampling_seed']+71)
    if any(r.get('split')!='validation' for r in validation):raise ValueError('fixed validation split differs')
    if {r['id'] for r in teacher+human+rehearsal}&{r['id'] for r in validation}:raise ValueError('fixed validation leakage')
    dump(out/'fixed-validation-ids.json',[r['id'] for r in validation])
    records=[(r,teacher_root,'existing-teacher') for r in teacher]+[(r,human_root,'human-observed') for r in human]
    records += [(r,rehearsal_root,'executed-model-tracking-rehearsal') for r in rehearsal]*cfg.get('rehearsal_repeats',1)
    plan={'teacher_rows':len(teacher),'human_rows':len(human),'teacher_games':len({r['game'] for r in teacher}),
        'human_games':human_spec['games'],'roles':dict(Counter(r['role'] for r in teacher+human)),
        'teacher_manifest_sha256':teacher_sha,'human_manifest_sha256':cfg['human_manifest_sha256'],
        'validation_rows':len(validation),'validation_games':len({r['game'] for r in validation}),
        'epochs':cfg['human_sft_epochs'],'learning_rate':cfg['warmup_lr'],'ppo_enabled':False,
        'human_native_verification_claimed':False,'human_source_recordings_retained':True}
    plan.update(rehearsal_unique_rows=len(rehearsal),rehearsal_effective_rows=len(records)-len(teacher)-len(human))
    dump(out/'training-plan.json',plan)
    print('HUMAN_SFT_PLAN',json.dumps(plan),flush=True)
    ctx=DistributedContext(0,1,gradient_backend='nccl');updates=[]
    bundle,site=prepare_input(cfg['input_root'],out/'perception-worker',manifest_sha256=cfg['perception_manifest_sha256'])
    try:
        with OCRProcess(__import__('sys').executable,bundle,site_dir=site) as ocr:
            p=make_policy(cfg,'cuda:0',checkpoint=cfg['initial_checkpoint'])
            initial_digest=parameter_digest(p.model)
            if initial_digest!=cfg['initial_trainable_sha256']:raise ValueError('starting policy weights differ')
            dump(out/'environment.json',environment)
            dump(out/'status.json',{'status':'running','phase':'before-evaluation','ppo_enabled':False,'sft_optimizer_steps':0})
            before=evaluate(p,rollout,cfg,out,'before-human',ocr)
            dump(out/'before.json',before)
            validation_requests=[row_record(r,teacher_root) for r in validation]
            supervised_validation(p,validation_requests,out/'validation-before-sft.json')
            schedule=[(epoch,batch) for epoch in range(cfg['human_sft_epochs'])
                for batch in training_schedule(records,[],cfg['minibatch_calls_per_rank'],cfg['sampling_seed'],epoch)]
            stopped=lambda:time.time()>stop_at
            for batch_index,(epoch,ids) in enumerate(schedule):
                if stopped() or batch_index>=cfg.get('max_sft_batches',10000):break
                batch=[]
                for i in ids:
                    row,root,origin=records[i]
                    value=correction_sample(p,row_record(row,root));value['experience_origin']=origin
                    batch.append(value)
                try:update=stream_update(p,ctx,batch,{**cfg,'learning_rate':cfg['warmup_lr']},supervised=True,should_stop=stopped)
                except InterruptedError:break
                if update.get('objective')!='supervised CE' or update.get('kl_controls_applied'):
                    raise ValueError('expected plain SFT CE, not PPO')
                updates.append(update)
                report={'status':'running','phase':'sft','epoch':epoch+1,'epochs':cfg['human_sft_epochs'],
                    'batch':batch_index+1,'batches':len(schedule),'optimizer_steps':sum(u['optimizer_steps'] for u in updates),
                    'last_update':update,'ppo_enabled':False}
                dump(out/'sft-progress.json',report);dump(out/'status.json',report)
                print('HUMAN_SFT_PROGRESS',json.dumps(report),flush=True)
                if len(updates)%10==0:save_checkpoint(p,out/f'checkpoints/sft-{len(updates):04d}',arm='human-mixed-sft',phase='sft',cfg=cfg)
            final=save_checkpoint(p,out/'checkpoints/sft-final',arm='human-mixed-sft',phase='sft',cfg=cfg)
            dump(out/'sft-training.json',{'updates':updates,'planned_batches':len(schedule),'ppo_enabled':False})
            supervised_validation(p,validation_requests,out/'validation-after-sft.json')
            dump(out/'status.json',{'status':'running','phase':'after-evaluation','sft_optimizer_steps':len(updates),'ppo_enabled':False})
            after=evaluate(p,rollout,cfg,out,'after-human',ocr)
            dump(out/'after.json',after)
            if cfg.get('export_control_analysis'):
                from input_control_analysis import export
                export(out,cfg)
            comparison=write(out,before,after,cfg,before_weights=initial_digest,after_weights=parameter_digest(p.model))
            dump(out/'status.json',{'status':'complete','phase':'finished','sft_executed':bool(updates),
                'sft_optimizer_steps':sum(u['optimizer_steps'] for u in updates),
                'sft_training_complete':len(updates)==len(schedule),'checkpoint':str(final),
                'comparison':comparison,'ppo_enabled':False})
    finally:
        if torch.distributed.is_initialized():torch.distributed.destroy_process_group()


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--config',type=Path,required=True);parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=False)
    try:run(json.loads(args.config.read_text(encoding='utf-8')),args.out)
    except BaseException as error:
        dump(args.out/'status.json',{'status':'paused' if isinstance(error,InterruptedError) else 'failed',
            'error':repr(error),'partial_checkpoints_retained':True,'ppo_enabled':False})
        raise
