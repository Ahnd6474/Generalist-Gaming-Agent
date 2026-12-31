"""Outcome-supported human replacement + 37-game demonstration SFT only.

Keep diagnostic training probes separate from held-out loss panels. Compare
identical fixed requests and actual game seeds before/after; never enable PPO.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import copy
import json
from pathlib import Path
import random
import time
import zipfile

from human_sft_data import inside, lines, sha
from game_unit_data import load_game_units
from human_sft_cycle import fixed_validation, row_record
from pipeline_common import dump


def verify_input(root, expected):
    root=Path(root);path=inside(root,'outcome-input-manifest.json')
    if sha(path)!=expected:raise ValueError('outcome Input identity changed')
    spec=json.loads(path.read_text())
    if spec['schema']!='gga-outcome-sft-input-v1' or spec['ppo_enabled'] is not False:raise ValueError('wrong Input schema')
    for name,digest in spec['files_sha256'].items():
        if sha(inside(root,name))!=digest:raise ValueError('outcome Input file changed: '+name)
    return spec


def load_records(cfg):
    from train_multigame import load_data
    root=Path(cfg['outcome_input']);spec=verify_input(root,cfg['outcome_input_manifest_sha256'])
    retained=Path(cfg['retention_data'])
    if sha(inside(retained,'manifest.json'))!=cfg['retention_manifest_sha256']:raise ValueError('retention manifest changed')
    teacher,_=load_data(retained)
    if {r['game'] for r in teacher}!=set(cfg['retention_games']):raise ValueError('37-game retention coverage changed')
    if len(teacher)!=cfg['expected_teacher_rows']:raise ValueError('retention row count changed')
    human_root=root/'actor'
    human,_=load_game_units(human_root,allow_human_observed_inputs=True,
        expected_manifest_sha=cfg['human_manifest_sha256'],require_games=cfg['human_games'])
    records=[(r,retained,'existing-demonstration',1.) for r in teacher]
    records += [(r,human_root,'outcome-human',r['source_weight']) for r in human['train']]
    def pictures(row,data_root):
        result=set()
        for message in row['messages']:
            if not isinstance(message['content'],list):continue
            for part in message['content']:
                if part['type']!='image':continue
                if data_root==retained:digest=teacher_spec['files_sha256'][part['path']]
                else:digest=spec['files_sha256'][('actor/' if data_root==human_root else 'loss-validation/')+part['path']]
                result.add(digest)
        return result
    teacher_spec=json.loads((retained/'manifest.json').read_text())
    training_pictures=set().union(*(pictures(r,data_root) for r,data_root,_,_ in records))
    validation=[(r,human_root,'outcome-human','human-attempt-or-recording-holdout') for r in human['validation']]
    fixed=fixed_validation(lines(retained/'validation.jsonl'),cfg['validation_per_game'],cfg['validation_seed'])
    validation += [(r,retained,'existing-demonstration','native-episode-holdout') for r in fixed]
    extra_root=root/'loss-validation'
    validation += [(r,extra_root,'native-loss-reuse',
        'shared-pixels-diagnostic' if r.get('shares_any_training_pixels') else 'native-episode-holdout')
        for r in lines(extra_root/'validation.jsonl')]
    validation=[(r,data_root,origin,'shared-pixels-diagnostic' if pictures(r,data_root)&training_pictures else panel)
        for r,data_root,origin,panel in validation]
    # Missing validation supervision is explicit. These are fixed TRAINING
    # probes, never relabelled held-out examples or used for model selection.
    covered={r['game'] for r,_,_,_ in validation}
    for game in sorted(set(cfg['retention_games'])-covered):
        pool=fixed_validation([r for r in teacher if r['game']==game],cfg['validation_per_game'],cfg['validation_seed'])
        validation += [(r,retained,'training-probe','train-diagnostic-not-validation') for r in pool]
    train_ids={r['id'] for r,_,_,_ in records}
    if any(r['id'] in train_ids for r,_,_,panel in validation if panel!='train-diagnostic-not-validation'):
        raise ValueError('held-out ID overlaps actual training')
    eval_seeds=set(cfg['eval_seeds'])|set(cfg['focus_eval_seeds'])
    if any(r.get('seed') in eval_seeds for r,_,_,_ in records+validation):raise ValueError('evaluation seed overlaps data')
    if {r.get('split_group') for r,_,_,_ in records if r.get('split_group')}&{
        r.get('split_group') for r,_,_,panel in validation if r.get('split_group') and panel!='train-diagnostic-not-validation'}:
        raise ValueError('human split-group leakage')
    if len(records)!=cfg['expected_teacher_rows']+cfg['expected_human_rows']:raise ValueError('unexpected training sources')
    plan={'teacher_rows':len(teacher),'teacher_games':len({r['game'] for r in teacher}),
        'human_rows':len(human['train']),'human_validation_rows':len(human['validation']),
        'unique_training_rows':len(train_ids),'effective_rows_per_epoch':len(records),
        'source_counts':dict(Counter(o for _,_,o,_ in records)),
        'human_weight_counts':dict(Counter(w for _,_,o,w in records if o=='outcome-human')),
        'loss_panel_counts':dict(Counter(panel for _,_,_,panel in validation)),
        'loss_games':len({r['game'] for r,_,_,_ in validation}),
        'training_probe_games':sorted({r['game'] for r,_,_,p in validation if p=='train-diagnostic-not-validation'}),
        'tower_extra_exposures':0,'old_human_actor_included':False,'auxiliary_or_opponent_included':False,
        'loss_reduction':'weighted mean of per-row mean assistant-token CE',
        'ppo_enabled':False,'input_files_verified':len(spec['files_sha256'])}
    return records,validation,plan


def sample_record(policy,row,root,origin,weight):
    from branch_experiment import correction_sample
    from structured_actions import order_required
    from sft_loss import encode_fields
    record=row_record(row,root);record['request']['max_tokens']=512
    sample=correction_sample(policy,record)
    target=order_required(record['target'],record['request']['response_schema'])
    ids,fields=encode_fields(policy.processor.tokenizer,target)
    if ids!=sample['sample'].tokens.tolist():raise ValueError('loss field attribution changed teacher tokens')
    sample['sample'].sft_fields=fields
    # stream_update normalizes weight * token_count. Inverse token length
    # gives the desired source-weighted mean of per-example mean CE.
    sample.update(weight=effective_weight(weight,len(ids)),experience_origin=origin)
    return sample


def effective_weight(source_weight,tokens):
    if source_weight<=0 or tokens<1:raise ValueError('positive weight and token count required')
    return source_weight/tokens


def summarize_loss(rows):
    from sft_loss import summarize
    def stats(items):
        return {'rows':len(items),'mean_ce':sum(r['ce'] for r in items)/len(items),
            'fields':summarize([r['fields'] for r in items])}
    groups=defaultdict(list)
    for row in rows:groups[(row['game'],row['origin'],row['panel'])].append(row)
    return {'rows':rows,'panels':[{'game':g,'origin':o,'panel':p,**stats(items)} for (g,o,p),items in sorted(groups.items())],
        'diagnostic_probes_are_validation':False,'official_kaggle_score':False}


def validation_loss(policy,validation,out,label):
    import torch
    from sft_loss import terms
    rows=[];path=out/f'validation-{label}.json'
    for row,root,origin,panel in validation:
        item=sample_record(policy,row,root,origin,1.);sample=item['sample']
        with torch.no_grad():
            distribution=policy.log_distribution(sample,training=False)
            distribution=(distribution*policy.temperature).log_softmax(-1)
            selected=distribution.gather(-1,sample.tokens.to(distribution.device)[:,None]).squeeze(-1)
            ce,fields=terms(selected,sample.sft_fields)
        rows.append({'id':row['id'],'game':row['game'],'role':row['role'],'origin':origin,'panel':panel,
            'ce':float(ce),'fields':fields,'tokens':len(sample.tokens)})
        del distribution,selected,item,sample,ce
        if len(rows)%10==0 or len(rows)==len(validation):
            dump(path,summarize_loss(rows))
            print('OUTCOME_VALIDATION_PROGRESS',json.dumps({'label':label,'completed':len(rows),'total':len(validation)}),flush=True)
    report=summarize_loss(rows)
    print('OUTCOME_VALIDATION_SUMMARY',json.dumps({'label':label,'completed':len(rows),
        'panels':[{k:v for k,v in p.items() if k!='fields'} for p in report['panels']]}),flush=True)
    return report


def compare_losses(before,after,out):
    key=lambda r:(r['game'],r['origin'],r['panel'],r['id'])
    if [key(r) for r in before['rows']]!=[key(r) for r in after['rows']]:raise ValueError('fixed validation requests changed')
    lookup={(r['game'],r['origin'],r['panel']):r for r in after['panels']};rows=[]
    for b in before['panels']:
        a=lookup[(b['game'],b['origin'],b['panel'])]
        rows.append({k:b[k] for k in ['game','origin','panel','rows']}|{
            'before_ce':b['mean_ce'],'after_ce':a['mean_ce'],'delta_ce':a['mean_ce']-b['mean_ce'],
            'before_fields':b['fields'],'after_fields':a['fields']})
    result={'panels':rows,'same_fixed_requests':True,'training_probes_are_heldout':False,
        'human_source_used_in_prior_policy1731':True,'official_kaggle_score':False}
    dump(out/'loss-comparison.json',result)
    text=['# 게임별 고정 CE 전후','', '학습 진단·초기 화면 중복·별도 시도 검증을 구분한다. 공식 점수가 아니다.','',
        '| 게임 | 자료 | 구분 | N | 전 | 후 | 차이 |','|---|---|---|---:|---:|---:|---:|']
    for r in rows:text.append(f"| {r['game']} | {r['origin']} | {r['panel']} | {r['rows']} | {r['before_ce']:.5f} | {r['after_ce']:.5f} | {r['delta_ce']:+.5f} |")
    (out/'loss-comparison.md').write_text('\n'.join(text)+'\n',encoding='utf-8')
    return result


def focus_report(out,sets):
    cases=[];folders=[]
    for arm,rows in sets.items():
        for row in rows:
            if row['game'] not in {'general_tower_v2','general_target_v1'}:continue
            folder=out/f'{arm}-{row["game"]}-{row["seed"]}';folders.append(folder)
            trace=lines(folder/'transitions.jsonl');details=[r.get('reading_after',{}).get('details',{}) for r in trace]
            maximum=lambda key:max((d[key] for d in details if type(d.get(key)) in {int,float}),default=None)
            cases.append({'arm':arm,'game':row['game'],'seed':row['seed'],'started':row['started'],
                'raw_score':row.get('raw_score'),'last_details':row.get('last_details'),
                'max_towers':maximum('towers'),'max_wave':maximum('wave'),'max_kill_points':maximum('kill_points'),
                'max_hits':maximum('hits'),'max_misses':maximum('misses'),'max_accuracy':maximum('accuracy'),
                'tools':row.get('tools'),'repeated_steps':row.get('repeated_steps'),
                'fallback_steps':row.get('fallback_steps'),'rejected_inputs':row.get('rejected_inputs'),
                'held_input_observations':sum(bool(r['observation']['held'].get('keys') or r['observation']['held'].get('buttons')) for r in trace)})
    dump(out/'focus-control-analysis.json',{'cases':cases,'scope':'native readings and actual input trace; missing fields remain null'})
    with zipfile.ZipFile(out/'focus-original-observations.zip','w',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for folder in folders:
            for path in [folder/'episode.json',folder/'transitions.jsonl',*sorted((folder/'images').glob('*'))]:
                if path.is_file():z.write(path,path.relative_to(out).as_posix())


def run(cfg,out,*,data_loader=None,analysis_export=None,policy_factory=None,post_sft=None,checkpoint_writer=None):
    if cfg.get('ppo_enabled') is not False or cfg.get('training_stage')!='sft_eval':raise ValueError('SFT only; PPO held')
    from context_experiment import setup
    rollout,environment=setup(cfg,check_model_environment=not cfg.get('_startup_check',False))
    from training.distributed_context import DistributedContext
    from training.joint_policy import parameter_digest
    from pipeline_policy import make_policy,stream_update
    from branch_experiment import save_checkpoint
    if checkpoint_writer is not None:save_checkpoint=checkpoint_writer
    from grounded_experiment import evaluate
    from paired_evaluation import write
    from offline_ocr import prepare_input,OCRProcess
    import torch
    records,validation,plan=(data_loader or load_records)(cfg)
    resumed=int(cfg.get('resume_completed_batches',0))
    if resumed:
        from realtime_resume import verify_reuse
        verify_reuse(cfg,records,validation)
        plan.update(resumed_optimizer_steps=resumed,new_optimizer_steps_planned=84-resumed,reuse_before_evaluation=True)
    plan.update(epochs=cfg['human_sft_epochs'],learning_rate=cfg['warmup_lr'],initial_policy=cfg['selected_policy'])
    dump(out/'training-plan.json',plan);dump(out/'environment.json',environment)
    dump(out/'fixed-loss-cases.json',[{'id':r['id'],'game':r['game'],'origin':o,'panel':panel} for r,_,o,panel in validation])
    print('OUTCOME_SFT_PLAN',json.dumps(plan),flush=True)
    if cfg.get('_startup_check'):
        import training  # noqa: F401 -- Registers the official protocol import path.
        if not Path(training.__file__).resolve().is_relative_to(Path(cfg['runtime']).resolve()):raise ValueError('wrong training runtime')
        dump(out/'startup-check.json',{'passed':True,'records':len(records),'validation_rows':len(validation),
            'runtime_bootstrap_verified':True,'gpu_model_loaded':False,'ppo_enabled':False});return
    ctx=DistributedContext(0,1,gradient_backend='nccl');updates=[]
    focus={**copy.deepcopy(cfg),'eval_games':cfg['focus_games'],'eval_seeds':cfg['focus_eval_seeds'],
        'eval_sampling_seed':cfg['focus_eval_sampling_seed']}
    bundle,site=prepare_input(cfg['input_root'],out/'perception-worker',manifest_sha256=cfg['perception_manifest_sha256'])
    try:
        with OCRProcess(__import__('sys').executable,bundle,site_dir=site) as ocr:
            p=(policy_factory or make_policy)(cfg,'cuda:0',checkpoint=cfg['initial_checkpoint']);loaded_digest=parameter_digest(p.model)
            if loaded_digest!=cfg.get('resume_trainable_sha256',cfg['initial_trainable_sha256']):raise ValueError('initial weights differ')
            initial_digest=cfg['initial_trainable_sha256']
            if resumed:
                from realtime_resume import restore_rng,reuse_before
                restore_rng(p,cfg);before_loss,before,before_focus=reuse_before(cfg,out)
                print('OUTCOME_BEFORE_REUSED',json.dumps({'before_completed':len(before),'focus_before_completed':len(before_focus),
                    'loss_rows':len(before_loss['rows']),'resumed_optimizer_steps':resumed,'policy':p.version}),flush=True)
            else:
                dump(out/'status.json',{'phase':'before-validation','sft_optimizer_steps':0,'ppo_enabled':False})
                before_loss=validation_loss(p,validation,out,'before-sft')
                dump(out/'status.json',{'phase':'before-evaluation','sft_optimizer_steps':0,'ppo_enabled':False})
                before=evaluate(p,rollout,cfg,out,'before-human',ocr);dump(out/'before.json',before)
                before_focus=evaluate(p,rollout,focus,out,'before-focused',ocr);dump(out/'before-focused.json',before_focus)
            schedule=[]
            for epoch in range(cfg['human_sft_epochs']):
                order=list(range(len(records)));random.Random(cfg['sampling_seed']+epoch).shuffle(order)
                size=cfg['minibatch_calls_per_rank'];schedule += [(epoch,order[i:i+size]) for i in range(0,len(order),size)]
            stopped=lambda:time.time()>cfg['deadline_unix']-cfg['evaluation_reserve_seconds']
            for index,(epoch,ids) in enumerate(schedule):
                if index<resumed:continue
                if stopped():break
                batch=[sample_record(p,*records[i]) for i in ids]
                try:update=stream_update(p,ctx,batch,{**cfg,'learning_rate':cfg['warmup_lr']},supervised=True,should_stop=stopped)
                except InterruptedError:break
                if update.get('objective')!='supervised CE' or update.get('kl_controls_applied'):raise ValueError('unexpected non-SFT update')
                updates.append(update)
                report={'phase':'sft','epoch':epoch+1,'epochs':cfg['human_sft_epochs'],'batch':index+1,'batches':len(schedule),
                    'optimizer_steps':resumed+sum(u['optimizer_steps'] for u in updates),'resumed_optimizer_steps':resumed,
                    'new_optimizer_steps':sum(u['optimizer_steps'] for u in updates),'last_update':update,'ppo_enabled':False}
                dump(out/'sft-progress.json',report);dump(out/'status.json',report)
                print('HUMAN_SFT_PROGRESS',json.dumps(report),flush=True)
                if (resumed+len(updates))%cfg['sft_checkpoint_steps']==0:save_checkpoint(p,out/f'checkpoints/sft-{resumed+len(updates):04}',arm='outcome-human-sft',phase='sft',cfg=cfg)
            save_checkpoint(p,out/'checkpoints/sft-language-final',arm='outcome-human-sft',phase='sft-before-heads',cfg=cfg)
            if post_sft is not None:post_sft(p,records,validation,cfg,out)
            final=save_checkpoint(p,out/'checkpoints/sft-final',arm='outcome-human-sft',phase='sft',cfg=cfg)
            dump(out/'sft-training.json',{'updates':updates,'resumed_optimizer_steps':resumed,'planned_batches':len(schedule),'ppo_enabled':False})
            dump(out/'status.json',{'phase':'after-validation','sft_optimizer_steps':resumed+len(updates),'ppo_enabled':False})
            after_loss=validation_loss(p,validation,out,'after-sft');compare_losses(before_loss,after_loss,out)
            dump(out/'status.json',{'phase':'after-evaluation','sft_optimizer_steps':resumed+len(updates),'ppo_enabled':False})
            after=evaluate(p,rollout,cfg,out,'after-human',ocr);dump(out/'after.json',after)
            after_focus=evaluate(p,rollout,focus,out,'after-focused',ocr);dump(out/'after-focused.json',after_focus)
            comparison=write(out,before,after,cfg,before_weights=initial_digest,after_weights=parameter_digest(p.model))
            focus_out=out/'focused';focus_out.mkdir()
            focused=write(focus_out,before_focus,after_focus,focus,before_weights=initial_digest,after_weights=parameter_digest(p.model))
            sets={'before-human':before,'after-human':after,'before-focused':before_focus,'after-focused':after_focus}
            focus_report(out,sets)
            if analysis_export is not None:analysis_export(out,sets)
            dump(out/'status.json',{'status':'complete','phase':'finished','sft_executed':bool(updates),
                'sft_optimizer_steps':resumed+sum(u['optimizer_steps'] for u in updates),'resumed_optimizer_steps':resumed,
                'new_optimizer_steps':sum(u['optimizer_steps'] for u in updates),'sft_training_complete':resumed+len(updates)==len(schedule),
                'checkpoint':str(final),'comparison':comparison,'focused_comparison':focused,'ppo_enabled':False})
    finally:
        if torch.distributed.is_initialized():torch.distributed.destroy_process_group()


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--config',type=Path,required=True);parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--startup-check',action='store_true');args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=False)
    cfg=json.loads(args.config.read_text(encoding='utf-8'))
    if args.startup_check:cfg['_startup_check']=True
    try:run(cfg,args.out)
    except BaseException as error:
        dump(args.out/'status.json',{'status':'failed','error':repr(error),'partial_checkpoints_retained':True,'ppo_enabled':False});raise
