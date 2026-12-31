"""Selected-checkpoint SFT: curated humans, retained demonstrations and opponents.

PPO is deliberately unavailable. All auxiliary labels retain their provenance.
"""
import argparse
from collections import Counter,defaultdict
import copy
import json
from pathlib import Path
import random
import time
import zipfile

from human_sft_data import inside,lines,sha
from human_mined_data import load_mined
from human_sft_cycle import fixed_validation,row_record
from pipeline_common import dump


def load_opponent(root,expected):
    root=Path(root)
    if sha(inside(root,'manifest.json'))!=expected:raise ValueError('opponent manifest changed')
    spec=json.loads((root/'manifest.json').read_text())
    if spec['schema']!='gga-opponent-visual-sft-v1':raise ValueError('wrong opponent schema')
    for name,digest in spec['files_sha256'].items():
        if sha(inside(root,name))!=digest:raise ValueError('opponent file changed')
    rows=lines(root/'train.jsonl')
    if len(rows)!=spec['rows']:raise ValueError('opponent row count changed')
    for row in rows:
        s=row['supervision']
        image_frames=[int(Path(p['path']).stem) for m in row['messages'] for p in m['content'] if p['type']=='image']
        if (row.get('human_observed_input') is not False or row.get('native_event_verified') is not False
                or row.get('ppo_eligible') is not False or row.get('opponent_observation') is not True
                or s['future_results_in_prompt'] is not False or max(s['input_frames'])>=s['future_label_frame']
                or image_frames!=s['input_frames']):
            raise ValueError('invalid opponent observation provenance')
    return rows


def load_records(cfg):
    from train_multigame import load_data
    from observed_rehearsal import load_rehearsal
    retained=Path(cfg['retention_data']);curated=Path(cfg['curated_data'])
    teacher,_=load_data(retained)
    if {r['game'] for r in teacher}!=set(cfg['retention_games']):raise ValueError('retention game coverage changed')
    records=[(r,retained,'existing-demonstration',1.) for r in teacher]
    validation=[];parts={};actor=[]
    for category,origin,weight in [('actor','curated-human',1.),('auxiliary','ocr-pseudo-label',.25)]:
        for split in ['train','validation']:
            rows,spec=load_mined(curated/category,split=split,allow_human_observed_inputs=True,
                allow_ocr_supervision=True,expected_manifest_sha=cfg['curated_manifest_sha256'][category])
            parts[f'{category}_{split}']=len(rows)
            if split=='train':
                records += [(r,curated/category,origin,weight) for r in rows]
                if category=='actor':actor=rows
            else:validation += [(r,curated/category,origin) for r in rows]
    opponent=load_opponent(cfg['opponent_data'],cfg['opponent_manifest_sha256'])
    records += [(r,Path(cfg['opponent_data']),'opponent-motion-pseudo-label',.25) for r in opponent]
    rehearsal,_=load_rehearsal(cfg['rehearsal_data'],cfg['rehearsal_manifest_sha256'])
    records += [(r,Path(cfg['rehearsal_data']),'executed-model-tracking',1.) for r in rehearsal]*2
    # Actual, existing Tower examples receive additional exposure. No invented
    # start coordinates, teacher rules or relabelled failed clicks are added.
    tower=[(r,retained,'tower-retention-replay',1.) for r in teacher if r['game']=='general_tower_v2']
    tower += [(r,curated/'actor','tower-human-replay',1.) for r in actor if r['game']=='general_tower_v2']
    records += tower*2
    fixed=fixed_validation(lines(retained/'validation.jsonl'),cfg.get('validation_per_game',4),cfg['sampling_seed']+71)
    validation += [(r,retained,'existing-demonstration') for r in fixed]
    if {r['id'] for r,_,_,_ in records}&{r['id'] for r,_,_ in validation}:raise ValueError('validation ID leakage')
    eval_seeds=set(cfg['eval_seeds'])|set(cfg['focus_eval_seeds'])
    if {r['seed'] for r,_,_,_ in records}&eval_seeds:raise ValueError('evaluation seed overlap')
    training_groups={r.get('split_group') for r,_,_,_ in records if r.get('split_group')}
    if training_groups&{r.get('split_group') for r,_,_ in validation if r.get('split_group')}:
        raise ValueError('recording split leakage')
    parts.update(teacher_rows=len(teacher),opponent_rows=len(opponent),tracking_unique_rows=len(rehearsal),
        tracking_effective_rows=2*len(rehearsal),tower_extra_exposures=2*len(tower),effective_rows=len(records),
        source_counts=dict(Counter(origin for _,_,origin,_ in records)),
        source_weights={'ocr-pseudo-label':.25,'opponent-motion-pseudo-label':.25,'other':1.},
        unique_training_ids=len({r['id'] for r,_,_,_ in records}),ppo_enabled=False)
    return records,validation,parts


def validation_groups(policy,rows,out,label):
    from grounded_experiment import supervised_validation
    grouped=defaultdict(list)
    for row,root,origin in rows:grouped[origin].append(row_record(row,root))
    report={}
    for origin,items in grouped.items():
        path=out/f'validation-{label}-{origin}.json';supervised_validation(policy,items,path)
        result=json.loads(path.read_text());by_role=defaultdict(list)
        for row in result['rows']:by_role[row['role']].append(row['ce'])
        report[origin]={'rows':len(items),'mean_ce':result['mean_ce'],
            'by_role':{role:sum(values)/len(values) for role,values in by_role.items()}}
    dump(out/f'validation-{label}.json',report)
    return report


def focus_report(out,cfg,sets):
    cases=[];folders=[]
    for arm,rows in sets.items():
        for row in rows:
            if row['game'] not in {'general_pong_v1','general_tower_v2'}:continue
            folder=out/f'{arm}-{row["game"]}-{row["seed"]}';folders.append(folder)
            trace=lines(folder/'transitions.jsonl')
            details=[r.get('reading_after',{}).get('details',{}) for r in trace]
            maximum=lambda key:max((d.get(key,0) for d in details if type(d.get(key)) in {int,float}),default=None)
            case={'arm':arm,'game':row['game'],'seed':row['seed'],'started':row['started'],
                'raw_score':row.get('raw_score'),'last_details':row.get('last_details'),
                'tools':row.get('tools'),'fallback_steps':row.get('fallback_steps'),
                'repeated_steps':row.get('repeated_steps'),'rejected_inputs':row.get('rejected_inputs')}
            if row['game']=='general_tower_v2':
                case.update(max_towers=maximum('towers'),max_wave=maximum('wave'),max_kill_points=maximum('kill_points'))
            else:case.update(opponent_points=max((d['opponent'] for d in details if type(d.get('opponent')) in {int,float}),default=None))
            cases.append(case)
    dump(out/'focus-control-analysis.json',{'cases':cases,'scope':'native readings and executed input trace; no invented contact events'})
    with zipfile.ZipFile(out/'focus-original-observations.zip','w',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for folder in folders:
            for path in [folder/'episode.json',folder/'transitions.jsonl',*sorted((folder/'images').glob('*'))]:
                if path.is_file():z.write(path,path.relative_to(out).as_posix())


def run(cfg,out):
    if cfg.get('ppo_enabled') is not False:raise ValueError('PPO is held')
    from context_experiment import setup
    # A torchrun child does not inherit the notebook's Python import path.
    # Bootstrap the packaged runtime BEFORE any import from training.
    rollout,environment=setup(cfg,check_model_environment=not cfg.get('_startup_check',False))
    from training.distributed_context import DistributedContext
    from training.joint_policy import parameter_digest
    from pipeline_policy import make_policy,stream_update
    from branch_experiment import correction_sample,save_checkpoint
    from grounded_experiment import evaluate
    from paired_evaluation import write
    from offline_ocr import prepare_input,OCRProcess
    import torch
    records,validation,plan=load_records(cfg)
    plan.update(epochs=cfg['human_sft_epochs'],learning_rate=cfg['warmup_lr'],initial_policy=cfg['selected_policy'])
    dump(out/'training-plan.json',plan);dump(out/'environment.json',environment)
    print('CURATED_SFT_PLAN',json.dumps(plan),flush=True)
    if cfg.get('_startup_check'):
        import training  # noqa: F401 -- Registers the official protocol import path.
        module_path=Path(training.__file__).resolve()
        if not module_path.is_relative_to(Path(cfg['runtime']).resolve()):
            raise ValueError('training must be imported from the configured packaged runtime')
        dump(out/'startup-check.json',{'passed':True,'training_module':str(module_path),
            'records':len(records),'validation_rows':len(validation),'gpu_model_loaded':False,
            'ppo_enabled':False,'scope':'real subprocess imports, runtime bootstrap and all dataset loaders'})
        print('CURATED_STARTUP_CHECK_OK',len(records),len(validation),flush=True)
        return
    ctx=DistributedContext(0,1,gradient_backend='nccl');updates=[]
    focus={**copy.deepcopy(cfg),'eval_games':['general_pong_v1','general_tower_v2'],'eval_seeds':cfg['focus_eval_seeds'],
        'eval_sampling_seed':cfg['focus_eval_sampling_seed']}
    bundle,site=prepare_input(cfg['input_root'],out/'perception-worker',manifest_sha256=cfg['perception_manifest_sha256'])
    try:
        with OCRProcess(__import__('sys').executable,bundle,site_dir=site) as ocr:
            p=make_policy(cfg,'cuda:0',checkpoint=cfg['initial_checkpoint'])
            initial_digest=parameter_digest(p.model)
            if initial_digest!=cfg['initial_trainable_sha256']:raise ValueError('selected weight identity differs')
            dump(out/'status.json',{'phase':'before-evaluation','sft_optimizer_steps':0,'ppo_enabled':False})
            before=evaluate(p,rollout,cfg,out,'before-human',ocr);dump(out/'before.json',before)
            before_focus=evaluate(p,rollout,focus,out,'before-focused',ocr);dump(out/'before-focused.json',before_focus)
            validation_groups(p,validation,out,'before-sft')
            schedule=[]
            for epoch in range(cfg['human_sft_epochs']):
                order=list(range(len(records)));random.Random(cfg['sampling_seed']+epoch).shuffle(order)
                size=cfg['minibatch_calls_per_rank']
                schedule += [(epoch,order[i:i+size]) for i in range(0,len(order),size)]
            stopped=lambda:time.time()>cfg['deadline_unix']-cfg['evaluation_reserve_seconds']
            for index,(epoch,ids) in enumerate(schedule):
                if stopped():break
                batch=[]
                for i in ids:
                    row,root,origin,weight=records[i]
                    sample=correction_sample(p,row_record(row,root));sample.update(weight=weight,experience_origin=origin)
                    batch.append(sample)
                try:update=stream_update(p,ctx,batch,{**cfg,'learning_rate':cfg['warmup_lr']},supervised=True,should_stop=stopped)
                except InterruptedError:break
                if update.get('objective')!='supervised CE' or update.get('kl_controls_applied'):raise ValueError('unexpected non-SFT path')
                updates.append(update)
                report={'phase':'sft','epoch':epoch+1,'epochs':cfg['human_sft_epochs'],'batch':index+1,
                    'batches':len(schedule),'optimizer_steps':sum(u['optimizer_steps'] for u in updates),
                    'last_update':update,'ppo_enabled':False}
                dump(out/'sft-progress.json',report);dump(out/'status.json',report)
                print('HUMAN_SFT_PROGRESS',json.dumps(report),flush=True)
                if len(updates)%10==0:save_checkpoint(p,out/f'checkpoints/sft-{len(updates):04}',arm='curated-sft',phase='sft',cfg=cfg)
            final=save_checkpoint(p,out/'checkpoints/sft-final',arm='curated-sft',phase='sft',cfg=cfg)
            validation_groups(p,validation,out,'after-sft')
            dump(out/'status.json',{'phase':'after-evaluation','sft_optimizer_steps':len(updates),'ppo_enabled':False})
            after=evaluate(p,rollout,cfg,out,'after-human',ocr);dump(out/'after.json',after)
            after_focus=evaluate(p,rollout,focus,out,'after-focused',ocr);dump(out/'after-focused.json',after_focus)
            comparison=write(out,before,after,cfg,before_weights=initial_digest,after_weights=parameter_digest(p.model))
            focus_out=out/'focused';focus_out.mkdir()
            focused=write(focus_out,before_focus,after_focus,focus,before_weights=initial_digest,after_weights=parameter_digest(p.model))
            focus_report(out,cfg,{'before-human':before,'after-human':after,'before-focused':before_focus,'after-focused':after_focus})
            dump(out/'status.json',{'status':'complete','phase':'finished','sft_executed':bool(updates),
                'sft_optimizer_steps':sum(u['optimizer_steps'] for u in updates),'sft_training_complete':len(updates)==len(schedule),
                'checkpoint':str(final),'comparison':comparison,'focused_comparison':focused,'ppo_enabled':False})
    finally:
        if torch.distributed.is_initialized():torch.distributed.destroy_process_group()


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--config',type=Path,required=True);parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--startup-check',action='store_true')
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=False)
    cfg=json.loads(args.config.read_text(encoding='utf-8'))
    if args.startup_check:cfg['_startup_check']=True
    try:run(cfg,args.out)
    except BaseException as error:
        dump(args.out/'status.json',{'status':'failed','error':repr(error),'partial_checkpoints_retained':True,'ppo_enabled':False});raise
