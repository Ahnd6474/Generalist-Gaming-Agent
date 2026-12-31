"""Nonrecursive failure branches -> gated correction/retention SFT -> real games.

No PPO arm, actor likelihood collection, group control, or reference KL update.
Training forks use a deterministic simulated call delay; evaluation is real time.
"""
from __future__ import annotations
import argparse
import copy
import json
import random
import sys
import time
from collections import Counter,defaultdict
from pathlib import Path

from pipeline_common import dump


def validate_config(cfg):
    if cfg.get('ppo_enabled') is not False:raise ValueError('this cycle is SFT only')
    if set(cfg['train_games'])-set(cfg['eval_games']):raise ValueError('unknown training scope')
    heldout=set(cfg.get('heldout_games',['cavebots']))
    if heldout & set(cfg['train_games']):raise ValueError('heldout game in branch training')
    train={s+i*100 for s in cfg['branch_train_seeds'] for i in range(len(cfg['train_games']))}
    validation={s+i*100 for s in cfg['branch_validation_seeds'] for i in range(len(cfg['train_games']))}
    evaluation=set(cfg['eval_seeds'])|set(cfg.get('selection_eval_seeds',[]))
    if train & validation or (train|validation) & evaluation:raise ValueError('seed leakage')
    if cfg['branch']['candidates'] not in range(4,7):raise ValueError('4..6 candidate limit')
    if cfg['branch']['suffix_repeats']!=2:raise ValueError('two paired confirmations required')
    if cfg['dataset']['correction_replay']<1:raise ValueError('positive correction sampling required')
    if cfg.get('validation_collection')=='model-demonstrations':
        if cfg.get('sft_supervision_mode')!='verified-demonstrations-and-paired-corrections':
            raise ValueError('demonstration validation requires explicit SFT supervision mode')
        if cfg['collection_optimization'].get('continuation')!='policy':raise ValueError('model demonstration validation requires current model')
        if set(cfg['validation_demonstration_games'])-set(cfg['train_games']):raise ValueError('undeclared validation demo game')
        phases=cfg.get('validation_demonstration_phases',['observe','delegate'])
        if not phases or set(phases)-{'observe','delegate'}:raise ValueError('invalid validation curriculum phases')


def split_rows(train,validation):
    from correction_data import deduplicate
    validation=deduplicate(validation);keys={r['id'] for r in validation}
    train=[r for r in deduplicate(train) if r['id'] not in keys]
    return train,validation


def gate(rows,limits):
    from correction_data import data_gate
    # Coverage is across distinct successful games, not duplicated rows/epochs.
    counts=Counter(r['game'] for r in rows)
    covered=[g for g,n in counts.items() if n>=limits['min_rows_per_game']]
    result=data_gate(rows,covered,{k:v for k,v in limits.items() if k!='min_games'})
    if len(covered)<limits['min_games']:
        result['gaps'].append('distinct_game_coverage');result['passed']=False
    result['covered_games']=covered
    if limits.get('min_tool_chains',0) or limits.get('min_tool_chain_games',0):
        from tool_curriculum import chain_gate
        result['tool_chains']=chain_gate(rows,limits.get('min_tool_chains',0),limits.get('min_tool_chain_games',0))
        if not result['tool_chains']['passed']:
            result['gaps'].append('tool_chain_coverage');result['passed']=False
    return result


def retention_rows(root,allowed,excluded_seeds,per_game,seed):
    rows=[json.loads(line) for line in (Path(root)/'train.jsonl').read_text(encoding='utf-8').splitlines()]
    eligible=[]
    for row in rows:
        if row['game'] not in allowed or row['seed'] in excluded_seeds:continue
        if not row.get('native_event_verified') or row.get('kind','').startswith('public_tool_'):continue
        if row['target'].get('name') in {'skip','wait','wait_change','crop','scroll'}:continue
        eligible.append(row)
    random.Random(seed).shuffle(eligible)
    groups=defaultdict(list);seen=set()
    # Keep role diversity before filling each game's bounded quota.
    for row in eligible:
        key=(row['game'],row['role'])
        if key not in seen and len(groups[row['game']])<per_game:
            groups[row['game']].append(row);seen.add(key)
    ids={r['id'] for values in groups.values() for r in values}
    for row in eligible:
        if row['id'] not in ids and len(groups[row['game']])<per_game:
            groups[row['game']].append(row);ids.add(row['id'])
    return [r for game in sorted(groups) for r in groups[game]]


def retention_records(rows,root,validation):
    from correction_data import context_key
    from ppo_preflight import request_from_row
    protected={r['id'] for r in validation};kept=[];records=[]
    for row in rows:
        request=request_from_row(row,Path(root))
        if context_key(request) in protected:continue
        kept.append(row)
        records.append({'row':{'request':request,'target':row['target'],'game':row['game']},
                        'origin':'verified-success-retention'})
    return kept,records


def run(cfg,out):
    validate_config(cfg)
    from context_experiment import setup
    rollout,environment=setup(cfg)
    from training.distributed_context import DistributedContext
    from training.registry import get_game
    from training.joint_policy import parameter_digest
    from pipeline_policy import make_policy,stream_update
    from grounded_experiment import evaluate,supervised_validation
    from grounded_collection import collect_teacher_corrections
    from branch_rollout import collect_factual
    from branch_experiment import correction_sample,save_checkpoint,persist_factual
    from offline_ocr import prepare_input,OCRProcess
    from eval_inference import EvaluationPolicyView
    from paired_evaluation import write
    import torch
    deadline=cfg['deadline_unix'];reserve=cfg['evaluation_reserve_seconds']
    collection_stop=deadline-reserve-cfg['sft_reserve_seconds']
    bundle,site=prepare_input(cfg['input_root'],out/'perception-worker',
                             manifest_sha256=cfg['perception_manifest_sha256'])
    ctx=DistributedContext(0,1,gradient_backend='nccl')
    p=None;updates=[];train=[];validation=[]
    try:
        with OCRProcess(sys.executable,bundle,site_dir=site) as raw:
            cache={}
            def ocr(image):
                import hashlib
                key=hashlib.sha256(image).hexdigest()
                if key not in cache:
                    cache[key]=raw(image)
                    if len(cache)>256:cache.pop(next(iter(cache)))
                return copy.deepcopy(cache[key])
            if cfg.get('collection_optimization',{}).get('training_clock_rate',1)>1:
                from clock_validation import verify
                candidates=cfg['collection_optimization'].get('fast_clock_verified_games',[])
                clock_proof=verify(cfg,ocr,candidates) if candidates else {'verified_games':[],'games':[]}
                cfg['collection_optimization']['fast_clock_verified_games']=clock_proof['verified_games']
                dump(out/'training-clock-parity.json',clock_proof)
            p=make_policy(cfg,'cuda:0',checkpoint=cfg['initial_checkpoint'])
            initial_digest=parameter_digest(p.model)
            if initial_digest!=cfg['initial_trainable_sha256']:raise ValueError('selected weights differ')
            dump(out/'environment.json',environment)
            dump(out/'status.json',{'status':'running','phase':'before-evaluation','ppo_executed':False})
            reuse_root=Path(cfg['reuse_collection']) if cfg.get('reuse_collection') else None
            if reuse_root:
                from branch_reuse import load_previous
                train,validation=load_previous(reuse_root,cfg)
                raw_train=json.loads((reuse_root/'correction-train.json').read_text())
                raw_validation=json.loads((reuse_root/'correction-validation.json').read_text())
                dump(out/'reuse-label-filter.json',{'continuation_required':cfg.get('collection_optimization',{}).get('continuation','public-teacher'),
                    'train_rows_excluded':len(raw_train)-len(train),'validation_rows_excluded':len(raw_validation)-len(validation),
                    'legacy_files_preserved_in_pinned_input':True})
                inherited_roots=sum(r['supervision_kind']=='root-correction' for r in train)
                extra=cfg.get('collection_budget',{}).get('min_new_root_corrections',0)
                cfg['dataset']['train_gate']['min_root_corrections']=max(
                    cfg['dataset']['train_gate']['min_root_corrections'],inherited_roots+extra)
                reuse_summary={'train_rows':len(train),'train_roots':inherited_roots,'validation_rows':len(validation),
                    'required_total_roots':cfg['dataset']['train_gate']['min_root_corrections'],
                    'policy':p.version,'source':cfg.get('reuse_source_identity')}
                dump(out/'reuse-summary.json',reuse_summary)
                print('BRANCH_SFT_REUSE',json.dumps(reuse_summary),flush=True)
            # Reusing a completed before evaluation requires the same weights,
            # runtime and evaluation configuration, checked by the preparer.
            if cfg.get('reuse_before_evaluation'):
                proof=cfg['reuse_certificate']
                if proof['initial_trainable_sha256']!=initial_digest or proof['eval_seeds']!=cfg['eval_seeds']:
                    raise ValueError('before evaluation reuse identity differs')
                import hashlib
                for name,expected_sha in proof['files_sha256'].items():
                    if hashlib.sha256((reuse_root/name).read_bytes()).hexdigest()!=expected_sha:
                        raise ValueError('pinned prior collection changed: '+name)
                before=json.loads((reuse_root/'before.json').read_text())
                expected={(g,s) for g in cfg['eval_games'] for s in cfg['eval_seeds']}
                if {(r['game'],r['seed']) for r in before}!=expected or len(before)!=len(expected):
                    raise ValueError('incomplete reused before evaluation')
                dump(out/'before-reuse.json',proof)
                print('BRANCH_SFT_BEFORE_REUSED',len(before),flush=True)
            else:before=evaluate(p,rollout,cfg,out,'before-branch',ocr)
            dump(out/'before.json',before)
            games={g:get_game(g,store=Path(cfg['runtime'])/'data/games') for g in cfg['train_games']}
            from branch_reuse import collection_schedule,validation_allowed,factual_path,load_factual,ContextOwnership
            ownership=ContextOwnership(train,validation)
            if reuse_root and cfg.get('collection_optimization',{}).get('continuation')=='policy':
                # Preserve historical split ownership without treating teacher
                # labels as model-continuation labels or counting their roots.
                for row in raw_train:ownership.owners.setdefault(row['id'],'train')
                for row in raw_validation:ownership.owners[row['id']]='validation'
            collected=[];quality={};stop_collection=False
            validation_episodes=0;validation_seconds=0
            def accepted(rows,split):
                return ownership.filter(rows,split)
            def save_data():
                nonlocal train,validation,quality
                from branch_diagnostics import split_summary
                split_audit=split_summary(train,validation)
                dump(out/'split-audit.json',split_audit)
                print('BRANCH_SFT_SPLIT_AUDIT',json.dumps(split_audit),flush=True)
                train,validation=split_rows(train,validation)
                quality={'train':gate(train,cfg['dataset']['train_gate']),
                         'validation':gate(validation,cfg['dataset']['validation_gate'])}
                for q in quality.values():q['supervision_mode']=cfg.get('sft_supervision_mode','paired-root-correction')
                for filename,value in [('correction-train.json',train),('correction-validation.json',validation),
                                       ('collection-summary.json',collected),('data-quality.json',quality)]:dump(out/filename,value)
                dump(out/'status.json',{'status':'running','phase':'branch-collection',**quality,'ppo_executed':False})
                print('BRANCH_SFT_DATA_GATE',json.dumps(quality),flush=True)
            save_data()
            if cfg.get('validation_collection')=='model-demonstrations':
                from model_demonstrations import collect_model_demonstration,validation_schedule
                demo_started=time.monotonic()
                demo_budget=cfg.get('validation_demonstration_wall_seconds',1200)
                for name,seed,phase in validation_schedule(cfg):
                    if quality['validation']['passed'] or time.time()>collection_stop:break
                    remaining=demo_budget-(time.monotonic()-demo_started)
                    if remaining<=0:break
                    represented=sum(r['game']==name for r in validation)
                    child_rows=sum(r['role']!='main' for r in validation)
                    chains_missing=not quality['validation'].get('tool_chains',{'passed':True})['passed']
                    if represented>=cfg['dataset']['validation_gate']['min_rows_per_game'] and not chains_missing and not (
                        phase=='delegate' and child_rows<cfg['dataset']['validation_gate'].get('min_subagent_rows',0)):continue
                    local=copy.deepcopy(cfg);local['collection_deadline_unix']=min(collection_stop,time.time()+remaining)
                    folder=out/'demonstration-validation'/name/str(seed)
                    try:
                        rows,factual,report=collect_model_demonstration(p,games[name],seed,local,ocr,initial_phase=phase)
                        persist_factual(factual,folder,__import__('torch'))
                        rows=accepted(rows,'validation');validation.extend(rows)
                        dump(folder/'rows.json',rows);dump(folder/'report.json',report)
                        collected.append({'game':name,'seed':seed,'split':'validation','rows':len(rows),
                            'collection_kind':'positive-model-demonstration','native_gain':report['native_gain']})
                        print('BRANCH_SFT_DEMONSTRATION',json.dumps({**report,'accepted_rows':len(rows)}),flush=True)
                    except (ValueError,RuntimeError,InterruptedError) as error:
                        dump(folder/'rejected.json',{'error':str(error),'rows_used':0})
                        collected.append({'game':name,'seed':seed,'split':'validation','rejected':str(error)})
                    finally:cache.clear()
                    save_data()
                plan=[] if quality['train']['passed'] else [r for r in collection_schedule(cfg) if r[0]=='train']
            else:plan=collection_schedule(cfg)
            for split,name,seed in plan:
                if all(q['passed'] for q in quality.values()):break
                if split=='validation' and not validation_allowed(cfg,quality,validation_episodes,validation_seconds):continue
                if time.time()>collection_stop:stop_collection=True;break
                game=games[name];episode_start=time.monotonic();episode_rows=[];partial_reports=[]
                local=copy.deepcopy(cfg)
                local['collection_optimization']['candidates']=cfg['collection_optimization'].get('candidates',4)
                local['deadline_unix']=min(cfg['deadline_unix'],collection_stop+cfg['evaluation_reserve_seconds'])
                if split=='validation':
                    local['branch']['nodes_per_episode']=1
                    left=cfg.get('collection_budget',{}).get('max_validation_seconds',900)-validation_seconds
                    local['deadline_unix']=min(local['deadline_unix'],time.time()+left+cfg['evaluation_reserve_seconds'])
                local['collection_deadline_unix']=local['deadline_unix']-cfg['evaluation_reserve_seconds']
                view=EvaluationPolicyView(p,cfg['sampling_seed']+seed)
                folder=out/'collection'/split/name/str(seed)
                try:
                    previous=factual_path(reuse_root,split,name,seed) if reuse_root else None
                    if previous and previous.is_file():
                        factual=load_factual(previous,local,split,name,seed,p.version)
                        folder.mkdir(parents=True,exist_ok=False)
                        dump(folder/'factual.json',factual)
                        print('BRANCH_SFT_FACTUAL_REUSED',json.dumps({'game':name,'seed':seed,'calls':len(factual['calls'])}),flush=True)
                    else:
                        factual=collect_factual(view,game,seed,cfg['sampling_seed']+seed,local,ocr)
                        persist_factual(factual,folder,torch)
                    def accept_context(request):
                        return ownership.accept(request,split)
                    def on_node(report,current):
                        episode_rows[:]=accepted(current,split)
                        partial_reports.append(report)
                        dump(folder/'nodes-partial.json',partial_reports)
                        dump(folder/'nodes-live.json',{'last_node':report})
                        # Retain completed labels even if the next fork times out.
                        dump(folder/'rows-live.json',episode_rows)
                        print('BRANCH_SFT_NODE',json.dumps({'game':name,'seed':seed,'split':split,
                            'continuation_source':report.get('continuation_source'),
                            'candidate_count':report.get('candidate_count'),'winner':report.get('winner'),
                            'candidate_names':(report.get('candidate_generation') or {}).get('selected_names'),
                            'rejected':report.get('rejected'),'rejected_stage':report.get('rejected_stage'),
                            'diagnostics':report.get('diagnostics'),'rows':len(current)}),flush=True)
                        if split=='validation' and gate(validation+episode_rows,cfg['dataset']['validation_gate'])['passed']:
                            raise InterruptedError('validation gate satisfied; stop extra collection')
                        if split=='train' and quality['validation']['passed'] and gate(
                            train+episode_rows,cfg['dataset']['train_gate'])['passed']:
                            raise InterruptedError('training gate satisfied; proceed to SFT')
                    rows,reports=collect_teacher_corrections(view,game,factual,local,ocr,on_node,accept_context)
                    dump(folder/'nodes.json',reports)
                    episode_rows[:]=accepted(rows,split)
                    collected.append({'game':name,'seed':seed,'split':split,'nodes':len(reports),'rows':len(episode_rows),
                                      'factual_reused':bool(previous and previous.is_file())})
                except InterruptedError as error:
                    if split=='train':stop_collection=True
                    collected.append({'game':name,'seed':seed,'split':split,'partial_rows':len(episode_rows),
                                      'stop_reason':str(error)})
                except (ValueError,RuntimeError) as error:
                    # A reader/replay failure is not a successful zero-score branch.
                    dump(folder/'rejected.json',{'error':str(error),'rows_used':len(episode_rows)})
                    collected.append({'game':name,'seed':seed,'split':split,'rejected':str(error)})
                finally:
                    (validation if split=='validation' else train).extend(episode_rows)
                    if split=='validation':
                        validation_episodes+=1;validation_seconds+=time.monotonic()-episode_start
                    view.samples.clear();view.calls.clear();cache.clear()
                save_data()
                if stop_collection:break
            if parameter_digest(p.model)!=initial_digest:raise ValueError('collection mutated model weights')
            if not quality or not all(q['passed'] for q in quality.values()):
                dump(out/'status.json',{'status':'data_insufficient','sft_executed':False,'ppo_executed':False,
                                      'quality':quality,'new_data_retained':True});return
            supervised_validation(p,validation,out/'validation-before-sft.json')
            old=retention_rows(cfg['retention_data'],cfg['retention_games'],
                set(cfg['eval_seeds'])|set(cfg['selection_eval_seeds']),cfg['dataset']['retention_per_game'],cfg['sampling_seed'])
            old,retained=retention_records(old,cfg['retention_data'],validation)
            def record_origin(row):
                if cfg.get('sft_supervision_mode')=='verified-demonstrations-and-paired-corrections':
                    return 'forced-paired-correction-sft' if row['supervision_kind']=='root-correction' else 'forced-positive-demonstration-sft'
                return 'branch-correction'
            records=[{'row':r,'origin':record_origin(r)} for r in train]*cfg['dataset']['correction_replay']
            records += retained
            dump(out/'retention-summary.json',{'unique_rows':len(old),'games':dict(Counter(r['game'] for r in old)),
                'roles':dict(Counter(r['role'] for r in old)),'raw_public_tool_replays_used':False})
            dump(out/'training-plan.json',{'unique_corrections':len(train),'retention_unique':len(old),
                'correction_replay':cfg['dataset']['correction_replay'],'epochs':cfg['dataset']['sft_epochs'],
                'supervision_mode':cfg.get('sft_supervision_mode','paired-root-correction'),
                'paired_root_rows':sum(r['supervision_kind']=='root-correction' for r in train),
                'ppo_enabled':False,'expanded_rows_are_not_unique':True})
            stopped=lambda:time.time()>deadline-reserve
            for epoch in range(cfg['dataset']['sft_epochs']):
                order=list(range(len(records)));random.Random(cfg['sampling_seed']+epoch).shuffle(order)
                size=cfg['minibatch_calls_per_rank']
                for offset in range(0,len(order),size):
                    if stopped():break
                    batch=[]
                    for index in order[offset:offset+size]:
                        record=records[index];sample=correction_sample(p,record['row'])
                        sample['experience_origin']=record['origin'];batch.append(sample)
                    try:
                        update=stream_update(p,ctx,batch,{**cfg,'learning_rate':cfg['warmup_lr']},supervised=True,should_stop=stopped)
                    except InterruptedError:
                        break
                    if update.get('objective')!='supervised CE' or update.get('kl_controls_applied'):
                        raise ValueError('unexpected non-SFT optimizer path')
                    updates.append(update)
                    report={'phase':'sft','epoch':epoch+1,'epochs':cfg['dataset']['sft_epochs'],
                        'optimizer_steps':sum(r['optimizer_steps'] for r in updates),'batch':offset//size+1,
                        'batches':(len(order)+size-1)//size,'last_update':update,'ppo_executed':False}
                    dump(out/'sft-progress.json',report);print('BRANCH_SFT_PROGRESS',json.dumps(report),flush=True)
                    if len(updates)%10==0:save_checkpoint(p,out/f'checkpoints/sft-{len(updates):04}',arm='branch-sft',phase='sft',cfg=cfg)
                if stopped():break
            final=save_checkpoint(p,out/'checkpoints/sft-final',arm='branch-sft',phase='sft',cfg=cfg)
            dump(out/'sft-training.json',{'updates':updates,'ppo_executed':False})
            supervised_validation(p,validation,out/'validation-after-sft.json')
            dump(out/'status.json',{'status':'running','phase':'after-evaluation','ppo_executed':False})
            after=evaluate(p,rollout,cfg,out,'after-branch',ocr)
            summary=write(out,before,after,cfg,before_weights=initial_digest,after_weights=parameter_digest(p.model))
            planned=cfg['dataset']['sft_epochs']*((len(records)+cfg['minibatch_calls_per_rank']-1)//cfg['minibatch_calls_per_rank'])
            dump(out/'status.json',{'status':'complete','sft_executed':bool(updates),'ppo_executed':False,
                'checkpoint':str(final),'comparison':summary,'sft_optimizer_steps':sum(r['optimizer_steps'] for r in updates),
                'sft_planned_steps':planned,'sft_training_complete':sum(r['optimizer_steps'] for r in updates)==planned})
    finally:
        if torch.distributed.is_initialized():torch.distributed.destroy_process_group()


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True);args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    try:run(json.loads(args.config.read_text()),args.out)
    except BaseException as error:
        dump(args.out/'status.json',{'status':'paused' if isinstance(error,InterruptedError) else 'failed',
            'error':repr(error),'partial_data_and_checkpoints_retained':True,'ppo_executed':False})
        raise
