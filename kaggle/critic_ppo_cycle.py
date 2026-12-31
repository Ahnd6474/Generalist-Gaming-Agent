"""Policy1194 -> critic/MC pilot -> long PPO-Clip with verified native gameplay."""
import argparse
import copy
import json
import os
from pathlib import Path
import random
import shutil
import time
import zipfile


def branch_audit_config(cfg,cycle,now):
    """Complete fork contract, separate from the real-time actor objective."""
    return {**copy.deepcopy(cfg),'collection_deadline_unix':min(now+cfg['branch_audit_seconds'],cfg['deadline_unix']-cfg['evaluation_reserve_seconds']),
        'branch':{'candidates':4,'policy_draws':3,'suffix_repeats':2,'nodes_per_episode':1,'train_seconds':20,
            'step_frames':4,'call_frames':24,'horizon_steps':100,'horizon_seconds':6,'min_margin':.0001,
            'cost_cap':0.,'discount_per_second':1.,'cycles':1,
            'inference_only_suffix':True,'failure_sampling':True},
        'collection_optimization':{'training_clock_rate':1,'save_controller_observations':False}}


def verify_resume_checkpoint(checkpoint):
    from pipeline_common import sha
    from frozen_checkpoint_audit import saved_manifest
    root=Path(checkpoint).resolve();cert=json.loads((root/'checkpoint.json').read_text())
    for name,digest in cert['files_sha256'].items():
        path=(root/name).resolve()
        if not path.is_relative_to(root) or sha(path)!=digest:raise ValueError('resume checkpoint changed: '+name)
    manifest=saved_manifest(root)
    meta=json.loads((root/'point_head.json').read_text())
    if meta['trunk_sha256']!=manifest['digest'] or meta.get('enabled') is not False:raise ValueError('resume disabled-point-head/trunk mismatch')
    return manifest


def validate(cfg):
    if cfg.get('ppo_enabled') is not True:raise ValueError('explicit PPO enable required')
    if cfg.get('kl_beta')!=0 or cfg.get('target_kl_stop') is not False:raise ValueError('PPO-Clip is the requested control')
    if not 0<cfg['clip_ratio']<=.2 or cfg['ppo_epochs'] not in {1,2}:raise ValueError('unsafe initial clip/epoch setting')
    if not isinstance(cfg['selected_policy'],int) or cfg['selected_policy']<1:raise ValueError('explicit saved policy required')
    if cfg.get('preserve_automatic_controllers') is not False or cfg.get('action_policy')!='model-owned-actions-v1':
        raise ValueError('model-owned actions without autonomous game controllers required')
    if len(cfg['train_games'])<30 or 'cavebots' in cfg['train_games']:raise ValueError('retain diverse training pool and held-out Cavebots')
    if set(cfg['sentinel_games'])-set(cfg['eval_games']):raise ValueError('unknown validation game')
    if cfg['train_seed'] in cfg['eval_seeds'] or cfg['train_seed']==cfg['sentinel_seed']:raise ValueError('training/evaluation overlap')
    if cfg.get('execution_mode')=='all_game_rounds':
        from sequential_ppo_cycle import validate_sequential
        validate_sequential(cfg)


def startup(cfg,out):
    from pipeline_common import dump,sha
    from context_experiment import setup
    from frozen_checkpoint_audit import saved_manifest
    validate(cfg);setup(cfg,check_model_environment=False)
    root=Path(cfg['critic_input']);spec=json.loads((root/'critic-input-manifest.json').read_text())
    if sha(root/'critic-input-manifest.json')!=cfg['critic_input_sha256']:raise ValueError('wrong PPO Input')
    for name,digest in spec['files_sha256'].items():
        p=(root/name).resolve()
        if not p.is_relative_to(root.resolve()) or sha(p)!=digest:raise ValueError('PPO Input changed: '+name)
    check=saved_manifest(root/'checkpoint')
    if check['policy']!=cfg['selected_policy'] or check['digest']!=spec['policy_digest']:raise ValueError('wrong initial source')
    data=Path(cfg['retention_data'])
    if sha(data/'manifest.json')!=cfg['retention_manifest_sha256']:raise ValueError('success rehearsal manifest changed')
    rows=[json.loads(s) for s in (data/'train.jsonl').read_text().splitlines()]
    if any(r['split']!='train' or r['game'] not in cfg['train_games'] for r in rows):raise ValueError('rehearsal train split invalid')
    if len({r['game'] for r in rows if r.get('native_event_verified')})<30:raise ValueError('verified rehearsal coverage invalid')
    from critic_gameplay import DisabledStartupReward
    DisabledStartupReward(cfg['rollout']['startup_reward'])
    if cfg.get('reward_repair'):
        from repair_rewards import validate as validate_rewards
        validate_rewards(cfg['reward_repair'])
    for key in ['resume_checkpoint','carried_best_checkpoint']:
        if cfg.get(key):verify_resume_checkpoint(cfg[key])
    dump(out/'startup-check.json',{'passed':True,'policy':check['policy'],'adapter_tensors':len(check['names']),
        'train_games':len(cfg['train_games']),'critic_heads':['linear','mlp'],'PPO_control':'clip','KL_penalty':0,'target_KL_stop':False,
        'no_GPU_backbone_loaded':True})
    return spec


def schedule(cfg,cycle):
    # Every37-game sweep is covered; official/weak games recur as an explicit
    # additional mixture, never a permanent replacement of external diversity.
    chosen=[];count=len(cfg['train_games'])
    for position in range(cycle*cfg['games_per_buffer'],(cycle+1)*cfg['games_per_buffer']):
        games=list(cfg['train_games']);random.Random(cfg['sampling_seed']+position//count).shuffle(games)
        chosen.append(games[position%count])
    if cycle%3==2:
        chosen.append(cfg['sentinel_games'][(cycle//3)%len(cfg['sentinel_games'])])
    chosen=list(dict.fromkeys(chosen));cases=[]
    for game in chosen:
        for rep in range(2):
            seed=cfg['train_seed']+cycle*100+cfg['train_games'].index(game)*2+rep
            cases.append({'game':game,'seed':seed,'sampling_seed':cfg['sampling_seed']+cycle*1000+len(cases),
                'seconds':cfg['train_seconds_by_game'].get(game,cfg['train_seconds'])})
    return cases


def save(policy,value,cfg,out,label,progress):
    from pipeline_common import dump,sha
    from training.joint_policy import parameter_digest
    from training.joint_kl import cpu_copy
    import torch
    folder=out/'checkpoints'/label;temp=folder.with_name(folder.name+'.partial');temp.mkdir(parents=True,exist_ok=False)
    policy.reference.activate_default();digest=parameter_digest(policy.model)
    policy.model.save_pretrained(temp/'adapter',selected_adapters=['default'],safe_serialization=True)
    dump(temp/'policy.json',{'policy_version':policy.version,'trainable_sha256':digest,'stats':policy.stats})
    torch.save({'optimizer':cpu_copy(policy.optimizer.state_dict()),'version':policy.version,'baselines':policy.baselines,
        'rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all()},temp/'learner.pt')
    torch.save(cpu_copy(value.state()),temp/'critic.pt')
    source=Path(cfg['initial_checkpoint'])
    for name in ['point_head.safetensors','target_motion_head.safetensors','target_motion_head.json']:
        shutil.copyfile(source/name,temp/name)
    if cfg.get('learned_pointer_tool'):
        from safetensors.torch import save_file
        save_file({n:p.detach().cpu().contiguous() for n,p in policy.motion_head.state_dict().items()},temp/'target_motion_head.safetensors')
        dump(temp/'target_motion_head.json',{'format':'gga-public-motion-native-mse-v1',
            'enabled':policy.motion_head_enabled,'file_sha256':sha(temp/'target_motion_head.safetensors'),
            'stats':policy.stats['target_motion_mse'],'input':'public two-frame patches and selected region',
            'private_truth_at_inference':False,'ppo_compatible':False,'dispatch':'explicit read-only predict_point; no action rewrite'})
    meta=json.loads((source/'point_head.json').read_text());meta.update(trunk_sha256=digest,
        trained=False if digest!=cfg['initial_trainable_sha256'] else meta['trained'],enabled=False)
    if digest!=cfg['initial_trainable_sha256']:
        meta.update(calibration={},source_trunk_sha256=cfg['initial_trainable_sha256'],
            note='frozen disabled head retained; must recalibrate before enabling on PPO trunk')
    dump(temp/'point_head.json',meta);dump(temp/'progress.json',{'progress':progress,'config':cfg})
    dump(temp/'checkpoint.json',{'schema':'gga-call-ppo-checkpoint-v1',
        'files_sha256':{p.relative_to(temp).as_posix():sha(p) for p in temp.rglob('*') if p.is_file()}})
    temp.replace(folder);dump(out/'latest.json',{'checkpoint':str(folder.relative_to(out)),'policy_version':policy.version,'weights_sha256':digest,**progress})
    return folder


def run(cfg,out,*,resume=None,startup_only=False):
    from pipeline_common import dump
    spec=startup(cfg,out)
    if startup_only:return
    from context_experiment import setup
    rollout,environment=setup(cfg)
    from pipeline_policy import make_policy
    from restored_point_head import attach
    from context_recovery_eval import install_view
    from call_value import ValueRuntime
    from call_advantage import records_for_episode,prepare_advantages
    from clipped_call_ppo import snapshot,restore,update,rehearsal
    from critic_gameplay import play
    from training.joint_policy import parameter_digest
    from training.registry import get_game
    from offline_ocr import prepare_input,OCRProcess
    from human_sft_cycle import row_record
    from branch_experiment import correction_sample
    import torch
    if 'RTX PRO 6000' not in torch.cuda.get_device_name(0).upper():raise ValueError('retain approved RTX Pro6000')
    dump(out/'environment.json',environment);cfg['initial_checkpoint']=str(Path(cfg['critic_input'])/'checkpoint')
    p=attach(make_policy(cfg,'cuda:0',checkpoint=cfg['initial_checkpoint']),cfg)
    if parameter_digest(p.model)!=spec['policy_digest']:raise ValueError('loaded1194 adapter differs')
    p.context_recovery_enabled=True;p.stats.update(ppo_control='clip',target_kl_stop=False,fixed_reference_kl_penalty=0.,
        critic='public prefix + role/time; detached backbone features',opportunity_cost='native real time + remaining-time value; no duplicate time penalty')
    for head in [p.point_head,p.motion_head]:
        head.eval()
        for parameter in head.parameters():parameter.requires_grad_(False)
    value=ValueRuntime(p,lr=cfg['critic_learning_rate'],mc_only=cfg.get('execution_mode')=='all_game_rounds');p.critic_runtime=value
    install_view();stop_train=lambda:time.time()>cfg['deadline_unix']-cfg['evaluation_reserve_seconds']
    def have(seconds):return time.time()+seconds<cfg['deadline_unix']
    progress={'cycle':0,'actor_optimizer_steps':0,'attempted_optimizer_steps':0,'rehearsal_steps':0,'selected_advantage':'mc','pilot_complete':False,'games_seen':[]}
    def status(stage,**details):
        dump(out/'status.json',{'status':'running','stage':stage,'policy':p.version,'progress':progress,
            'updated_at_unix':time.time(),'ppo_enabled':True,'control':'clip',**details})
    if resume:
        checkpoint=Path(resume);restored=verify_resume_checkpoint(checkpoint)
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file
        set_peft_model_state_dict(p.model,load_file(checkpoint/'adapter/adapter_model.safetensors'))
        state=torch.load(checkpoint/'learner.pt',map_location='cpu',weights_only=True);p.optimizer.load_state_dict(state['optimizer']);p.version=state['version'];p.baselines=state['baselines']
        torch.set_rng_state(state['rng']);torch.cuda.set_rng_state_all(state['cuda_rng'])
        v=torch.load(checkpoint/'critic.pt',map_location='cpu',weights_only=True)
        for k in value.heads:value.heads[k].load_state_dict(v['heads'][k]);value.optimizers[k].load_state_dict(v['optimizers'][k])
        progress=json.loads((checkpoint/'progress.json').read_text())['progress']
        if parameter_digest(p.model)!=restored['digest'] or p.version!=restored['policy']:raise ValueError('loaded resume actor differs')
        if progress['selected_advantage']!='mc':raise ValueError('MC continuation required')
        if progress.get('action_policy')!=cfg['action_policy']:
            progress.update(action_policy=cfg['action_policy'],source_actor_optimizer_steps=progress['actor_optimizer_steps'],
                source_games_seen=progress['games_seen'],games_seen=[],clean_actor_optimizer_steps=0,
                baseline_sentinel=[],selected_dev_score=0.,legacy_scores_comparable=False)
    print('CALL_PPO_MODEL_READY',json.dumps({'policy':p.version,'train_games':len(cfg['train_games']),'KL':'diagnostic only','resume':bool(resume)}),flush=True)
    status('model-ready')
    if cfg.get('execution_mode')=='all_game_rounds':
        from sequential_ppo_cycle import run_sequential
        return run_sequential(p,value,cfg,out,rollout)
    native_root=Path(cfg['retention_data']);json.loads((native_root/'manifest.json').read_text())
    teachers=[json.loads(l) for l in (native_root/'train.jsonl').read_text().splitlines()]
    teachers=[r for r in teachers if r['split']=='train' and r.get('native_event_verified') and r['game'] in cfg['train_games']
        and r['target'].get('name') not in {'skip','wait','wait_change','vision','crop','scene_snapshot','effect','find_ui','track_objects','verify_transition'}]
    if len({r['game'] for r in teachers})<25:raise ValueError('success rehearsal coverage missing')
    bundle,site=prepare_input(cfg['input_root'],out/'perception-worker',manifest_sha256=cfg['perception_manifest_sha256'])
    def cases_for(games,seed,offset):
        return [{'game':g,'seed':seed,'sampling_seed':offset+i,'seconds':cfg['eval_seconds_by_game'].get(g,cfg['eval_seconds'])} for i,g in enumerate(games)]
    def evaluate(cases,label,ocr):
        result=[];before=parameter_digest(p.model);status(label)
        for i,c in enumerate(cases):
            if not have(c['seconds']+45):break
            metric,_,_,_=play(p,rollout,cfg,out,c,f'{label}-{c["game"]}-{c["seed"]}',ocr,learn=False)
            metric['arm']=label;result.append(metric);dump(out/(label+'.json'),result)
            print('CALL_PPO_EVAL',json.dumps({'arm':label,'game':c['game'],'seed':c['seed'],'raw_score':metric['raw_score'],'started':metric['started'],
                'action_policy':metric['action_policy'],'action_ownership':metric['action_ownership']}),flush=True)
        if parameter_digest(p.model)!=before:raise ValueError('evaluation changed actor')
        return result
    def collect(cases,label,ocr):
        records=[];reports=[];p.anchor.snapshot();before=parameter_digest(p.model);status(label)
        for i,c in enumerate(cases):
            if stop_train():break
            name=f'{label}-{i}-{c["game"]}-{c["seed"]}';os.environ['GGA_CONTEXT_RECOVERY_DIR']=str(out/name/'context-recovery')
            metric,samples,points,rows=play(p,rollout,cfg,out,c,name,ocr,learn=True)
            if metric['status']=='complete':
                game=get_game(c['game'],store=Path(cfg['runtime'])/'data/games')
                try:
                    items,ledger=records_for_episode(samples,points,rows,c['game'],game.spec.scoring,cfg,name)
                    # Preserve the established physical owner ledger separately
                    # from the team value return; never mint a second reward.
                    from training.tool_ppo_credit import call_credit
                    owners=call_credit(rows,{**cfg['rollout'],'gamma_per_second':cfg['gamma_per_second']})
                    ledger['ownership_scope']=owners['note'];dump(out/name/'call-value-credit.json',{
                        'native_ledger':ledger,'physical_owners':[{'step':r['step'],'owners':r['effect_owner_sample_ids']} for r in owners['intervals']],
                        'calls':[{k:v for k,v in r.items() if k!='sample'}|{'sample_id':r['sample'].id} for r in items]})
                    records.extend(items);progress['games_seen']=sorted(set(progress['games_seen'])|{c['game']})
                except ValueError as error:
                    dump(out/name/'rejected-credit.json',{'reason':str(error),'actor_update':False});print('CALL_CREDIT_REJECTED',c['game'],str(error),flush=True)
            reports.append(metric);print('CALL_PPO_ROLLOUT',json.dumps({'game':c['game'],'seed':c['seed'],'policy':p.version,
                'raw_score':metric['raw_score'],'calls':metric['model_calls'],'eligible_calls':sum(r['eligible'] for r in records),
                'status':metric['status']}),flush=True)
        if parameter_digest(p.model)!=before:raise ValueError('actor changed during collection')
        return records,reports
    def replay_rows(cycle,corrections=()):
        if cfg['rehearsal_rows']<=0:return []
        chosen=[];pool=list(teachers);random.Random(cfg['sampling_seed']+cycle).shuffle(pool);games=set()
        for row in pool:
            if row['game'] in games:continue
            try:item=correction_sample(p,row_record(row,native_root))
            except ValueError:continue
            item.update(ppo_eligible=False,experience_origin='verified-success-CE');chosen.append(item);games.add(row['game'])
            if len(chosen)>=cfg['rehearsal_rows']:break
        for row in corrections[:2]:
            item=correction_sample(p,row);item.update(ppo_eligible=False,experience_origin='verified-forced-branch-CE');chosen.append(item)
        return chosen
    def actor_records(records,kind,seed):
        from collections import defaultdict
        groups=defaultdict(list)
        for row in prepare_advantages(records,kind):groups[row['episode']].append(row)
        chosen=[]
        for episode,rows in sorted(groups.items()):
            random.Random(seed+sum(episode.encode())).shuffle(rows)
            selected=rows[:cfg['max_update_calls_per_episode']]
            for row in selected:row['weight']*=len(rows)/len(selected)
            chosen.extend(selected)
        return chosen
    def score(rows):
        valid=[r for r in rows if r.get('reward_valid',True) and isinstance(r.get('normalized_score'),(int,float))]
        return sum(r['normalized_score'] for r in valid)/max(1,len(valid))
    def branch_audit(cycle,ocr):
        from branch_rollout import collect_factual,collect_nodes
        before=len(p.samples);probe=value.probe;value.probe=None
        game_name=['general_target_v1','general_memory_v1'][cycle%2]
        bcfg=branch_audit_config(cfg,cycle,time.time())
        try:
            game=get_game(game_name,store=Path(cfg['runtime'])/'data/games')
            factual=collect_factual(p,game,cfg['train_seed']+800000+cycle,cfg['sampling_seed']+cycle,bcfg,ocr)
            actor,corrections,report=collect_nodes(p,game,factual,bcfg,ocr)
            dump(out/f'branch-audit-{cycle}.json',{'game':game_name,'reports':report,'forced_corrections':len(corrections),
                'actor_experience_used':False,'reason':'controlled-clock finite-horizon audit; all branch actor samples excluded from real-time PPO'})
            print('CALL_BRANCH_AUDIT',json.dumps({'cycle':cycle,'reports':len(report),'corrections':len(corrections)}),flush=True)
            return corrections
        except (ValueError,KeyError,InterruptedError) as error:
            dump(out/f'branch-audit-{cycle}.json',{'deferred':True,'reason':str(error),'actor_experience_used':False});return []
        finally:del p.samples[before:];p.calls.clear();value.probe=probe
    with OCRProcess(__import__('sys').executable,bundle,site_dir=site) as ocr:
        sentinel=cases_for(cfg['sentinel_games'],cfg['sentinel_seed'],cfg['sentinel_sampling_seed'])
        if not progress['pilot_complete']:
            reused=Path(cfg['critic_input'])/'before-pilot-reused.json'
            if reused.is_file():
                baseline=json.loads(reused.read_text())
                expected={(c['game'],c['seed']) for c in sentinel}
                if {(r['game'],r['seed']) for r in baseline}!=expected or any(r['policy_version']!=1194 or r['status']!='complete' for r in baseline):
                    raise ValueError('invalid reused1194 development controls')
                print('CALL_PPO_REUSED_BASELINE',len(baseline),flush=True)
            else:baseline=evaluate(sentinel,'before-pilot',ocr)
            dump(out/'baseline-sentinel.json',baseline);dump(out/'before-pilot.json',baseline)
            save(p,value,cfg,out,'initial1194',progress)
            warm,_=collect(schedule(cfg,0),'critic-warmup',ocr)
            if len(warm)<16:raise ValueError('insufficient real on-policy calls for critic warmup')
            report=value.fit(warm,epochs=cfg['critic_epochs'],seed=cfg['sampling_seed']);dump(out/'critic-warmup.json',report)
            del warm
            records,_=collect(schedule(cfg,1),'pilot-buffer',ocr)
            initial=snapshot(p);arms={};scores={};arm_steps={}
            for kind in ['mc','linear','mlp']:
                if stop_train():break
                restore(p,initial);p.anchor.snapshot()
                actor=actor_records(records,kind,cfg['sampling_seed'])
                try:update_report=update(p,actor,cfg,stop=stop_train,max_steps=cfg['pilot_update_steps'])
                except InterruptedError:break
                arm_steps[kind]=update_report.get('optimizer_steps',0)
                progress['attempted_optimizer_steps']+=arm_steps[kind]
                metrics=evaluate(sentinel,'pilot-'+kind,ocr);scores[kind]=score(metrics)
                arms[kind]=snapshot(p);dump(out/f'pilot-{kind}-update.json',update_report)
                save(p,value,cfg,out,'pilot-'+kind,progress)
            best=max(scores,key=scores.get) if scores else 'mc';baseline_score=score(baseline)
            # Preserve1194 when the tiny pilot does not show an improvement.
            retained=not scores or scores[best]<baseline_score+.01
            if retained:restore(p,initial);best='mc'
            else:restore(p,arms[best])
            progress['actor_optimizer_steps']=0 if retained else arm_steps[best]
            progress.update(pilot_complete=True,cycle=2,selected_advantage=best)
            progress['baseline_sentinel']=baseline
            progress['selected_dev_score']=baseline_score if retained else scores[best]
            dump(out/'pilot-selection.json',{'scores':scores,'baseline':baseline_score,'chosen_advantage':best,
                'interpretation':'small development panel; not unbiased final performance','baseline_retained':parameter_digest(p.model)==cfg['initial_trainable_sha256']})
            save(p,value,cfg,out,'pilot-selected',progress);del records,arms,initial
        baseline=progress.get('baseline_sentinel',[])
        baseline_score=score(baseline)
        best_checkpoint=save(p,value,cfg,out,'resume-selected',progress) if resume else out/'checkpoints/pilot-selected'
        best_score=progress.get('selected_dev_score',baseline_score)
        if resume and cfg.get('carried_best_checkpoint'):
            best_checkpoint=out/'checkpoints/carried-best'
            shutil.copytree(cfg['carried_best_checkpoint'],best_checkpoint)
            verify_resume_checkpoint(best_checkpoint)
            print('CALL_PPO_CARRIED_BEST',json.dumps({'policy':json.loads((best_checkpoint/'policy.json').read_text())['policy_version'],'score':best_score}),flush=True)
        if resume and cfg.get('resume_evaluate_first'):
            metrics=evaluate(sentinel,'resume-audit',ocr)
            if not baseline:
                baseline=metrics;baseline_score=score(metrics);best_score=baseline_score
                progress['baseline_sentinel']=baseline;progress['selected_dev_score']=baseline_score
                dump(out/'baseline-sentinel.json',baseline)
            elif score(metrics)>best_score:best_score=score(metrics);best_checkpoint=out/'checkpoints/resume-selected'
        while not stop_train():
            cycle=progress['cycle'];records,episodes=collect(schedule(cfg,cycle),f'cycle-{cycle}',ocr)
            if len(records)<8:
                dump(out/f'cycle-{cycle}-no-update.json',{'reason':'not enough valid fresh calls','episodes':episodes});break
            reports=value.fit(records,epochs=cfg['critic_epochs'],seed=cfg['sampling_seed']+cycle)
            kind=progress['selected_advantage']
            ev=reports.get(kind,{}).get('before',{}).get('explained_variance') if kind!='mc' else None
            if kind!='mc' and (ev is None or ev<0):kind='mc'
            actor=actor_records(records,kind,cfg['sampling_seed']+cycle)
            try:update_report=update(p,actor,cfg,stop=stop_train,max_steps=cfg['main_update_steps'])
            except InterruptedError:break
            progress['actor_optimizer_steps']+=update_report.get('optimizer_steps',0)
            progress['clean_actor_optimizer_steps']=progress.get('clean_actor_optimizer_steps',0)+update_report.get('optimizer_steps',0)
            progress['attempted_optimizer_steps']+=update_report.get('optimizer_steps',0)
            # Optional audit/CE failures must never discard a completed actor
            # update. A resume from here advances to fresh on-policy collection.
            save(p,value,cfg,out,f'cycle-{cycle}-ppo',{**progress,'cycle':cycle+1,
                'pending_auxiliary_cycle':cycle,'auxiliary_updates_in_checkpoint':False})
            corrections=branch_audit(cycle,ocr) if cfg.get('branch_audit_enabled',True) and cycle%cfg['branch_audit_every']==0 and not stop_train() else []
            bc=rehearsal(p,replay_rows(cycle,corrections),cfg,stop=stop_train)
            progress['rehearsal_steps']+=bc.get('updates',0);progress['cycle']=cycle+1
            dump(out/f'cycle-{cycle}.json',{'critic':reports,'selected_advantage':kind,'ppo':update_report,'rehearsal':bc,
                'episodes':episodes,'games_seen':progress['games_seen']})
            checkpoint=save(p,value,cfg,out,f'cycle-{cycle}',progress)
            if cycle%cfg['sentinel_every']==0 and not stop_train():
                metrics=evaluate(sentinel,f'sentinel-{cycle}',ocr);current=score(metrics)
                if current>best_score:best_score=current;best_checkpoint=checkpoint
                # Game-score regression gate, never a KL threshold.
                drops=[r['normalized_score']-b['normalized_score'] for r,b in zip(metrics,baseline)
                    if isinstance(r.get('normalized_score'),(int,float)) and isinstance(b.get('normalized_score'),(int,float))]
                if len(drops)>=3 and sum(d<-.2 for d in drops)>=2 and current<baseline_score-.05:
                    dump(out/'regression-stop.json',{'cycle':cycle,'drops':drops,'reason':'multiple-game performance regression','KL_gate':False});break
            print('CALL_PPO_CYCLE',json.dumps({**progress,'policy':p.version,'chosen':kind,'remaining_training_s':max(0,cfg['deadline_unix']-cfg['evaluation_reserve_seconds']-time.time())}),flush=True)
            del records,actor,corrections
            torch.cuda.empty_cache()
        save(p,value,cfg,out,'last-trained',progress)
        if best_checkpoint:
            dump(out/'best-observed.json',{'checkpoint':str(best_checkpoint.relative_to(out)),'sentinel_score':best_score})
            # Preserve the final training state, then evaluate the best saved
            # development checkpoint, including its matching critic/optimizer.
            from peft import set_peft_model_state_dict
            from safetensors.torch import load_file
            set_peft_model_state_dict(p.model,load_file(best_checkpoint/'adapter/adapter_model.safetensors'))
            state=torch.load(best_checkpoint/'learner.pt',map_location='cpu',weights_only=True)
            p.optimizer.load_state_dict(state['optimizer']);p.version=state['version']
            v=torch.load(best_checkpoint/'critic.pt',map_location='cpu',weights_only=True)
            for k in value.heads:value.heads[k].load_state_dict(v['heads'][k]);value.optimizers[k].load_state_dict(v['optimizers'][k])
            chosen=json.loads((best_checkpoint/'progress.json').read_text())['progress']
            progress.update(selected_checkpoint=str(best_checkpoint.relative_to(out)),
                actor_optimizer_steps=chosen['actor_optimizer_steps'],rehearsal_steps=chosen['rehearsal_steps'])
        final=save(p,value,cfg,out,'final',progress)
        # New sealed evaluation seed is never consumed by training or pilot selection.
        after=evaluate(cases_for(cfg['eval_games'],cfg['eval_seeds'][0],cfg['eval_sampling_seed']),'after-ppo',ocr)
        dump(out/'comparison.json',{'before':[],'after':after,
            'scope':'model-owned harness after-only38; legacy controller-assisted scores are not comparable; no official Kaggle score'})
        if have(600):
            dev=evaluate(sentinel,'final-dev',ocr)
            dump(out/'model-owned-dev-comparison.json',{'before':baseline,'after':dev,
                'scope':'paired development panel under identical model-owned harness; used for checkpoint selection'})
        if have(600):evaluate(cases_for(cfg['sentinel_games'],cfg['sealed_seed'],cfg['sealed_sampling_seed']),'sealed-after-only',ocr)
        dump(out/'status.json',{'status':'complete','policy':p.version,'progress':progress,'final_checkpoint':str(final.relative_to(out)),
            'final_evaluation_cases':len(after),'ppo_enabled':True,'control':'clip','KL_penalty':0,'target_KL_stop':False})
        with zipfile.ZipFile(out/'training-audit.zip','w',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
            for f in out.rglob('*'):
                if f.is_file() and 'checkpoints' not in f.parts and f.suffix in {'.json','.jsonl','.md'} and f.stat().st_size<50*1024**2:
                    z.write(f,f.relative_to(out).as_posix())


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--startup-check',action='store_true');p.add_argument('--resume',type=Path);a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    try:run(json.loads(a.config.read_text()),a.out,resume=a.resume,startup_only=a.startup_check)
    except BaseException as error:
        from pipeline_common import dump
        dump(a.out/'status.json',{'status':'failed','error':repr(error),'ppo_enabled':True,'retained_checkpoints':True});raise
