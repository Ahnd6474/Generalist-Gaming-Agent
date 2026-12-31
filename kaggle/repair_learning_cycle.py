"""Paired1215/1227 selection -> supervised repair/MSE ->74-case rounds ->12-case evaluation."""
import argparse
import copy
import json
import random
import sys
import time
import zipfile
from collections import Counter
from pathlib import Path

from pipeline_common import dump,sha

def startup(cfg,out):
    from critic_ppo_cycle import startup as base,verify_resume_checkpoint
    base(cfg,out)
    if cfg.get('repair_learning_cycle') is not True or cfg['episodes_per_game']!=2 or cfg['training_rounds']!=2:
        raise ValueError('explicit repaired 37 x 2 x 2 experiment required')
    if len(cfg['train_games'])!=37 or len(cfg['repair_eval_seeds'])!=3 or len(set(cfg['repair_eval_seeds']))!=3:
        raise ValueError('37 training games and three paired evaluation seeds required')
    if len(cfg['sequential_eval_games'])!=4:raise ValueError('fixed four-game panel required')
    root=Path(cfg['critic_input'])
    policies={1215:root/'checkpoint',1227:root/'policy1227'}
    for number,path in policies.items():
        if verify_resume_checkpoint(path)['policy']!=number:raise ValueError('candidate policy identity differs')
    motion=root/'motion-data';manifest=json.loads((motion/'manifest.json').read_text())
    for name,digest in manifest['files_sha256'].items():
        path=(motion/name).resolve()
        if not path.is_relative_to(motion.resolve()) or sha(path)!=digest:raise ValueError('native MSE input mismatch')
    splits={s:[json.loads(l) for l in (motion/(s+'.jsonl')).read_text().splitlines()] for s in ['train','validation']}
    if {r['episode'] for r in splits['train']} & {r['episode'] for r in splits['validation']}:
        raise ValueError('native MSE episode leakage')
    from repair_learning_data import retention
    teachers=retention(cfg);held=retention(cfg,validation=True)
    if {r['id'] for r in teachers} & {r['id'] for r in held}:raise ValueError('retention validation leakage')
    if cfg.get('reuse_completed_repair_stages'):completed_stages(cfg)
    dump(out/'repair-startup-check.json',{'passed':True,'candidate_policies':[1215,1227],
        'train_games':37,'episodes_per_game':2,'rounds':2,'evaluation_cases_per_arm':12,
        'retention_rows':len(teachers),'validation_rows':len(held),
        'motion_train_rows':len(splits['train']),'motion_validation_rows':len(splits['validation']),
        'automatic_controllers':False,'native_truth_at_inference':False})
    return policies

def switch_policy(p,path,cfg):
    from safetensors.torch import load_file
    from peft import set_peft_model_state_dict
    from frozen_checkpoint_audit import saved_manifest
    from training.joint_policy import parameter_digest
    from restored_point_head import attach
    manifest=saved_manifest(path)
    p.reference.activate_default()
    set_peft_model_state_dict(p.model,load_file(path/'adapter/adapter_model.safetensors'),adapter_name='default')
    if parameter_digest(p.model)!=manifest['digest']:raise ValueError('selected adapter restore mismatch')
    p.version=manifest['policy'];p.optimizer.state.clear();p.samples.clear();p.calls.clear()
    p.next_id=0;p.baselines={};p.anchor.snapshot()
    cfg['initial_checkpoint']=str(path);cfg['initial_trainable_sha256']=manifest['digest']
    attach(p,cfg);p.context_recovery_enabled=True
    for head in [p.point_head,p.motion_head]:
        head.eval()
        for parameter in head.parameters():parameter.requires_grad_(False)
    return manifest

def evaluate_panel(p,rollout,cfg,out,ocr,arm):
    from critic_gameplay import play
    path=out/(arm+'.json');rows=json.loads(path.read_text()) if path.exists() else []
    for gi,game in enumerate(cfg['sequential_eval_games']):
        for si,seed in enumerate(cfg['repair_eval_seeds']):
            if any(r['game']==game and r['seed']==seed for r in rows):continue
            if time.time()+cfg.get('eval_seconds_by_game',{}).get(game,cfg['eval_seconds'])+45>cfg['deadline_unix']-120:
                raise InterruptedError('session boundary before completed paired panel')
            case={'game':game,'seed':seed,'sampling_seed':cfg['sequential_eval_sampling_seed']+gi*3+si,
                  'seconds':cfg.get('eval_seconds_by_game',{}).get(game,cfg['eval_seconds'])}
            metric,_,_,_=play(p,rollout,cfg,out,case,f'{arm}-{game}-{seed}',ocr,learn=False)
            if metric['status']!='complete' or not metric.get('reward_valid',True):raise ValueError('invalid panel episode')
            metric['arm']=arm;rows.append(metric);dump(path,rows)
            print('REPAIR_EVAL',json.dumps({k:metric.get(k) for k in ['arm','game','seed','policy_version','raw_score','normalized_score','started','tools','roles']}),flush=True)
    return rows

def validate_loss(p,rows,path):
    from grounded_experiment import supervised_validation
    if not rows:raise ValueError('fixed supervised validation empty')
    supervised_validation(p,rows,path)

def sft_context(policy,out,*,gradient_backend='nccl'):
    """One explicit file rendezvous, reused by both supervised phases."""
    from training.distributed_context import DistributedContext
    if not hasattr(policy,'repair_sft_context'):
        init=(Path(out)/'sft-rendezvous').resolve()
        policy.repair_sft_context=DistributedContext(0,1,gradient_backend=gradient_backend,init_method=init.as_uri())
    return policy.repair_sft_context

def completed_stages(cfg):
    if not cfg.get('reuse_completed_repair_stages'):return None
    from repair_learning_data import select_model
    folder=Path(cfg['critic_input'])/'completed'
    cert=json.loads((folder/'reuse.json').read_text())
    if sha(folder/'reuse.json')!=cfg['completed_repair_sha256']:raise ValueError('completed-stage identity changed')
    for name,digest in cert['files_sha256'].items():
        p=(folder/name).resolve()
        if not p.is_relative_to(folder.resolve()) or sha(p)!=digest:raise ValueError('completed-stage file differs')
    arms={n:json.loads((folder/f'select-policy{n}.json').read_text()) for n in [1215,1227]}
    selected,reports=select_model(arms,cfg['sequential_eval_games'],cfg['repair_eval_seeds'])
    original=json.loads((folder/'model-selection.json').read_text())
    if selected!=original['selected_policy'] or reports!=original['reports']:raise ValueError('completed model selection differs')
    mse=json.loads((folder/'target-motion-mse-training.json').read_text())
    base=mse['before']['mse']+.0005*mse['before']['safe_bce']
    if not mse.get('warm_start_from_selected_policy') or any(r['mse']+.0005*r['safe_bce']<base for r in mse['history']):
        raise ValueError('MSE reuse requires proof that original head was retained')
    if sha(Path(cfg['critic_input'])/'policy1227/target_motion_head.safetensors')!=cert['retained_motion_head_sha256']:
        raise ValueError('retained selected-policy head differs')
    return {'arms':arms,'selected':selected,'reports':reports,'mse':mse,'source':cert['source']}

def fit(p,rows,cfg,out,name,epochs):
    from pipeline_policy import stream_update
    from branch_experiment import correction_sample
    ctx=sft_context(p,out);reports=[]
    if not rows:raise ValueError('SFT rows empty')
    for epoch in range(epochs):
        order=list(rows);random.Random(cfg['sampling_seed']+epoch).shuffle(order)
        for offset in range(0,len(order),cfg['minibatch_calls_per_rank']):
            batch=[correction_sample(p,row) for row in order[offset:offset+cfg['minibatch_calls_per_rank']]]
            update=stream_update(p,ctx,batch,{**cfg,'learning_rate':cfg['repair_sft_lr']},supervised=True,
                                 should_stop=lambda:time.time()>cfg['deadline_unix']-600)
            reports.append(update)
            status={'phase':name,'epoch':epoch+1,'epochs':epochs,'batch':offset//cfg['minibatch_calls_per_rank']+1,
                    'batches':(len(order)+cfg['minibatch_calls_per_rank']-1)//cfg['minibatch_calls_per_rank'],
                    'optimizer_steps':sum(x['optimizer_steps'] for x in reports),'last_update':update}
            dump(out/(name+'-progress.json'),status);print('REPAIR_SFT',json.dumps(status),flush=True)
    dump(out/(name+'-training.json'),{'rows':len(rows),'epochs':epochs,'reports':reports,'ppo_executed':False})
    return reports

def rehearse(p,cfg,out,stop):
    from repair_learning_data import retention,point_supervision
    from branch_experiment import correction_sample
    from clipped_call_ppo import rehearsal
    rows=retention({**cfg,'retention_sft_per_game':cfg['rehearsal_per_game']})
    point_rows=point_supervision(p,cfg,'train',8)
    rows+=point_rows
    samples=[correction_sample(p,r) for r in rows]
    report=rehearsal(p,samples,cfg,stop=stop)
    if report.get('paused'):raise InterruptedError('rehearsal boundary requires complete PPO transaction rollback')
    report['games']=sorted({r['game'] for r in rows})
    report['native_coordinate_tool_rows']=len(point_rows)
    dump(out/f'rehearsal-policy{p.version}.json',report)
    return report

def collect_repairs(p,cfg,out,ocr):
    from branch_rollout import collect_factual
    from training.registry import get_game
    from grounded_collection import collect_teacher_corrections,suffix_rows
    from model_demonstrations import collect_model_demonstration,observed_actions
    from tool_curriculum import chain_evidence
    from correction_data import deduplicate
    from training.joint_policy import parameter_digest
    local=copy.deepcopy(cfg)
    local['initial_trainable_sha256']=parameter_digest(p.model)
    local['collection_deadline_unix']=min(time.time()+cfg['repair_collection_seconds'],cfg['deadline_unix']-15000)
    local['branch']=dict(cfg['repair_branch'])
    local['collection_optimization']=dict(cfg['repair_collection_optimization'])
    rows=[];reports=[];chains=[]
    games=cfg['repair_collection_games']
    def persist():
        dump(out/'correction-train.json',deduplicate(rows));dump(out/'branch-reports.json',reports)
        dump(out/'tool-chain-evidence.json',chains)
    for rep in range(cfg['repair_collection_passes']):
        for gi,game_id in enumerate(games):
            if time.time()>local['collection_deadline_unix']:raise InterruptedError('correction collection boundary; data retained')
            game=get_game(game_id,store=Path(cfg['runtime'])/'data/games')
            seed=cfg['repair_collection_seed']+rep*1000+gi
            label=f'correction-{rep}-{game_id}-{seed}'
            demo, factual, demo_report=collect_model_demonstration(p,game,seed,local,ocr,
                initial_phase='delegate' if (gi+rep)%2 else 'observe')
            # A complete observed protocol is auxiliary SFT evidence even when
            # game score does not improve. Never call it a native success or PPO sample.
            actual_chains=chain_evidence(observed_actions(factual));chains.extend(actual_chains)
            if actual_chains:
                records=[{'request':c['request'],'target':json.loads(c['response']['choices'][0]['message']['content']),
                    'sample_id':c['response']['_sample_id'],'step':c['step'],
                    'evidence':{'source':'observed model protocol; task success not claimed'}} for c in factual['calls']
                    if c['response']['choices'][0].get('finish_reason')=='stop']
                protocol=suffix_rows(records,observed_actions(factual),game_id,seed,
                    {'tool_chains':actual_chains,'protocol_verified':True,'native_success_claimed':False})
                for row in protocol:
                    row.update(supervision_kind='verified-protocol-demonstration',native_verified=False)
                rows.extend(protocol)
            rows.extend(demo);reports.append({'kind':'guided-model-demonstration',**demo_report,'verified_protocol_chains':len(actual_chains)})
            # Branch only an unguided factual trajectory, not a guided/new timeline.
            seed+=500000
            factual=collect_factual(p,game,seed,cfg['sampling_seed']+seed,local,ocr)
            saved={**factual,'calls':[{k:v for k,v in c.items() if k!='sample'} for c in factual['calls']]}
            dump(out/(label+'-factual.json'),saved)
            def node_done(report,new_rows):
                dump(out/(label+'-nodes.json'),report)
                print('REPAIR_BRANCH_NODE',json.dumps({'game':game_id,'seed':seed,'new_rows':report.get('new_rows',0),
                    'winner':report.get('winner'),'rejected':report.get('rejected'),'stage':report.get('rejected_stage')}),flush=True)
            new,details=collect_teacher_corrections(p,game,factual,local,ocr,on_node=node_done)
            rows.extend(new);reports.extend({'game':game_id,'seed':seed,**r} for r in details)
            p.samples.clear();p.calls.clear();persist()
            unique=deduplicate(rows);roots=sum(r['supervision_kind']=='root-correction' for r in unique)
            gate={'unique_rows':len(unique),'paired_root_corrections':roots,'protocol_chains':len(chains),
                  'rows_by_kind':dict(Counter(r['supervision_kind'] for r in unique)),
                  'ppo_eligible_rows':sum(r.get('ppo_eligible') is not False for r in unique)}
            gate['passed']=len(unique)>=cfg['repair_min_rows'] and roots>=cfg['repair_min_roots'] and len(chains)>=cfg['repair_min_tool_chains']
            dump(out/'correction-gate.json',gate);print('REPAIR_DATA_GATE',json.dumps(gate),flush=True)
            if gate['passed']:return unique
    raise ValueError('correction quality gate incomplete; preserve evidence and checkpoint, do not claim SFT/PPO complete')

def run(cfg,out):
    paths=startup(cfg,out)
    from context_experiment import setup
    rollout,environment=setup(cfg)
    from pipeline_policy import make_policy
    from restored_point_head import attach
    from call_value import ValueRuntime
    from critic_ppo_cycle import save
    from offline_ocr import prepare_input,OCRProcess
    from repair_learning_data import retention,select_model,point_supervision
    from learned_pointer_tool import install
    from target_motion_mse import train as train_mse
    from sequential_ppo_cycle import run_sequential
    import torch
    if 'RTX PRO 6000' not in torch.cuda.get_device_name(0).upper():raise ValueError('retain approved RTX Pro6000')
    p=attach(make_policy(cfg,'cuda:0',checkpoint=paths[1215]),cfg);p.context_recovery_enabled=True
    value=ValueRuntime(p,lr=cfg['critic_learning_rate'],mc_only=True);p.critic_runtime=value
    install(p);dump(out/'environment.json',environment)
    print('CALL_PPO_MODEL_READY',json.dumps({'policy':p.version,'mode':'repair-learning','gpu':torch.cuda.get_device_name(0)}),flush=True)
    def stage(name):
        state={'stage':name,'policy':p.version,'selected_source_policy':cfg.get('selected_source_policy'),'time_unix':time.time()}
        dump(out/'repair-state.json',state);print('REPAIR_STAGE',json.dumps(state),flush=True)
    bundle,site=prepare_input(cfg['input_root'],out/'perception-worker',manifest_sha256=cfg['perception_manifest_sha256'])
    def checkpoint(label,phase):
        progress={'phase':phase,'selected_source_policy':cfg.get('selected_source_policy'),
                  'actor_optimizer_steps':0,'selected_advantage':'mc','pilot_complete':True,
                  'action_policy':cfg['action_policy']}
        return save(p,value,cfg,out,label,progress)
    with OCRProcess(sys.executable,bundle,site_dir=site) as ocr:
        stage('model-selection')
        reused=completed_stages(cfg)
        arms=reused['arms'] if reused else {}
        if reused:
            for number,rows in arms.items():dump(out/f'select-policy{number}.json',rows)
            dump(out/'completed-stage-reuse.json',{'source':reused['source'],'selection_cases_reused':24,
                'MSE_original_head_retained':True,'SFT_updates_reused':0,'PPO_buffers_reused':False})
        else:
            for number,path in paths.items():
                switch_policy(p,path,cfg)
                arms[number]=evaluate_panel(p,rollout,cfg,out,ocr,f'select-policy{number}')
        selected,reports=select_model(arms,cfg['sequential_eval_games'],cfg['repair_eval_seeds'])
        dump(out/'model-selection.json',{'selected_policy':selected,'reports':reports,'candidates':[1215,1227],
                                       'evaluation_seeds_reused_for_final_comparison':True,'sealed_test_claimed':False})
        print('REPAIR_SELECTED',json.dumps({'selected_policy':selected,'reports':reports}),flush=True)
        switch_policy(p,paths[selected],cfg);cfg['selected_source_policy']=selected
        dump(out/'selected-before.json',arms[selected]);checkpoint('selected','selected-before-training')
        # Training-only native labels are never installed in a played browser.
        stage('target-native-mse');cfg['outcome_input']=cfg['critic_input']
        torch.manual_seed(cfg['sampling_seed']);torch.cuda.manual_seed_all(cfg['sampling_seed'])
        if reused:
            report=reused['mse'];p.motion_head_enabled=report['enabled']
            p.stats['target_motion_mse']={k:v for k,v in report.items() if k not in {'history','ppo_enabled'}}
            dump(out/'target-motion-mse-training.json',report)
        else:train_mse(p,cfg,out)
        for param in p.motion_head.parameters():param.requires_grad_(False)
        teachers=retention(cfg);held=retention(cfg,validation=True)
        point_train=point_supervision(p,cfg,'train',32)
        point_validation=point_supervision(p,cfg,'validation',8)
        if {r['id'] for r in point_train}&{r['id'] for r in point_validation}:raise ValueError('native coordinate SFT validation leakage')
        teachers+=point_train;held+=point_validation
        dump(out/'native-coordinate-sft.json',{'train_rows':len(point_train),'validation_rows':len(point_validation),
            'native_truth_in_prompt':False,'gameplay_success_claimed':False,'actual_head_predictions_used':True})
        validate_loss(p,held,out/'validation-before.json')
        p.version=max(paths)  # New run versions begin after both immutable source policies.
        stage('bootstrap-sft');fit(p,teachers,cfg,out,'bootstrap-sft',1);checkpoint('bootstrap-sft','before-fresh-branch-collection')
        stage('model-branch-and-tool-collection')
        corrections=collect_repairs(p,cfg,out,ocr)
        held_ids={r['id'] for r in held}
        new=[r for r in corrections if r['id'] not in held_ids]
        train=new*cfg.get('repair_correction_replay',2)+teachers
        dump(out/'repair-training-plan.json',{'unique_corrections':len(new),'retention_unique':len(teachers),
            'correction_replay':cfg.get('repair_correction_replay',2),'expanded_rows':len(train),
            'forced_rows_ppo_eligible':False,'retention_games':len({r['game'] for r in teachers})})
        stage('correction-sft');fit(p,train,cfg,out,'correction-sft',cfg['repair_sft_epochs'])
        validate_loss(p,held,out/'validation-after-sft.json');checkpoint('sft-final','before-ppo')
        stage('after-sft-evaluation');after_sft=evaluate_panel(p,rollout,cfg,out,ocr,'after-sft')
        cfg['repair_baseline_rows']=after_sft
    stage('two-round-all-game-ppo');state=run_sequential(p,value,cfg,out,rollout)
    if state['status']=='complete':
        validate_loss(p,held,out/'validation-after-ppo.json')
        comparison={'selection':arms,'selected_source_policy':selected,'selected_before':arms[selected],
                    'after_sft':after_sft,'after_ppo':state['evaluation'],
                    'scope':'same four games and three seeds; selection/validation panel, not official or sealed score'}
        dump(out/'repair-comparison.json',comparison);stage('complete')
        with zipfile.ZipFile(out/'training-audit.zip','w',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
            for path in out.rglob('*'):
                if path.is_file() and 'checkpoints' not in path.parts and path.suffix in {'.json','.jsonl'}:
                    z.write(path,path.relative_to(out).as_posix())
    return state

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True);parser.add_argument('--startup-check',action='store_true')
    args=parser.parse_args();cfg=json.loads(args.config.read_text());args.out.mkdir(parents=True,exist_ok=False)
    try:
        if args.startup_check:startup(cfg,args.out)
        else:run(cfg,args.out)
    except BaseException as error:
        dump(args.out/'repair-failure.json',{'error':repr(error),'type':type(error).__name__,
             'checkpoints_and_collections_retained':True,'requested_experiment_complete':False})
        raise
    finally:
        import torch.distributed as dist
        if dist.is_initialized():dist.destroy_process_group()
