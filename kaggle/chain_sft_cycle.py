"""Balanced main-chain SFT from model-authored, paired native-outcome forks."""
import argparse
from collections import Counter
import copy
import json
from pathlib import Path
import sys
import time
import zipfile

from pipeline_common import dump


def gate(train):
    unique={r.get('id'):r for r in train if r.get('id')}
    roots=[]
    for r in unique.values():
        e=r.get('evidence',{})
        if r.get('supervision_kind')!='root-correction':continue
        b=e.get('baseline_returns',[]);w=e.get('winning_returns',[])
        if r['role']=='main' and e.get('prefix_verified') and e.get('continuation_source')=='policy' and e.get('candidate_count') in range(4,7) and len(b)==len(w)==2 and all(y>0 and y>x for x,y in zip(b,w)):
            roots.append(r)
    return {'passed':len(roots)>=6 and len({r['game'] for r in roots})>=2 and len(train)>=32,
        'roots':len(roots),'root_games':dict(Counter(r['game'] for r in roots)),
        'rows':len(train),'main_rows':sum(r['role']=='main' for r in train)}


def startup(cfg,out):
    from context_experiment import setup
    setup(cfg,check_model_environment=False)
    from critic_ppo_cycle import verify_resume_checkpoint
    from chain_sft_data import pools
    from structured_actions import validate_target
    if cfg.get('ppo_enabled') is not False or cfg.get('preserve_automatic_controllers') is not False:raise ValueError('SFT only, model-owned actions')
    if verify_resume_checkpoint(Path(cfg['initial_checkpoint']))['policy']!=cfg['initial_policy']:raise ValueError('selected checkpoint changed')
    progress,retention,held,report=pools(cfg)
    if cfg.get('reuse_collection'):
        from chain_repair_collection import load_reuse
        load_reuse(cfg)
    for row in progress+retention+held:validate_target(row['target'],row['request']['response_schema'])
    if any(r['role']!='main' for r in progress):raise ValueError('progress pool must teach main execution')
    dump(out/'startup-check.json',{'passed':True,'initial_policy':cfg['initial_policy'],
        'progress_rows':len(progress),'retention_rows':len(retention),'held_rows':len(held),
        'data':report,'candidates':4,'paired_repeats':2,'continuation':'same model','ppo_enabled':False})
    return progress,retention,held


def archive(out):
    with zipfile.ZipFile(out/'training-audit.zip','w',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for p in out.rglob('*'):
            if p.is_file() and 'checkpoints' not in p.parts and (p.suffix in {'.json','.jsonl'} or p.name.endswith('.json.gz')):z.write(p,p.relative_to(out).as_posix())


def collect(policy,cfg,out,ocr):
    if cfg.get('reuse_collection'):
        from chain_repair_collection import collect as repaired_collect
        return repaired_collect(policy,cfg,out,ocr)
    from branch_rollout import collect_factual,choice,ReplayMismatch
    from grounded_collection import replay_fork
    from policy_continuation import PolicyContinuation
    from eval_inference import EvaluationPolicyView
    from model_candidates import generate_candidates
    from failure_sampling import select_failures
    from correction_data import teacher_winner,correction_row,deduplicate,context_key
    from chain_sft_data import progress_rows,return_chain_rows
    from training.registry import get_game
    local=copy.deepcopy(cfg)
    local.pop('reward_repair',None)
    local['branch']=dict(cfg['chain_branch']);local['branch']['final_outcome_only']=True
    local['reward_metrics']={'general_tower_v2':'kill_points','general_memory_v1':'pairs','general_target_v1':'hits'}
    local['reward_references']={'general_tower_v2':2000,'general_memory_v1':8,'general_target_v1':8}
    local['collection_deadline_unix']=min(time.time()+cfg['collection_seconds'],cfg['deadline_unix']-4200)
    train=[];held=[];reports=[];owners={};count=0
    def persist():
        nonlocal train,held
        train=deduplicate(train);held=deduplicate(held)
        dump(out/'correction-train.json',train);dump(out/'correction-validation.json',held)
        dump(out/'collection-reports.json',reports);dump(out/'data-quality.json',gate(train))
    def add(rows,split):
        target=held if split=='validation' else train
        for r in rows:
            key=context_key(r['request'])
            if key in owners and owners[key]!=split:continue
            owners[key]=split;r.setdefault('source_weight',1.);r.setdefault('kind',r['supervision_kind']);r['phase']='progress';r['panel']='collected-'+split
            target.append(r)
    games=cfg['collection_games']
    if local.get('collection_optimization',{}).get('training_clock_rate',1)>1:
        from clock_validation import verify
        proof=verify(local,ocr,games)
        local['collection_optimization']['fast_clock_verified_games']=proof['verified_games']
        dump(out/'training-clock-parity.json',proof)
    for rep in range(8):
        for gi,g in enumerate(games):
            if time.time()>local['collection_deadline_unix']:persist();return train,held,reports
            split='validation' if rep==1 else 'train'
            seed=cfg['collection_seed']+rep*100+gi;case=f'{g}-{seed}'
            game=get_game(g,store=Path(cfg['runtime'])/'data/games')
            actual=copy.deepcopy(local);actual['branch']['train_seconds']=cfg['collection_seconds_by_game'][g]
            actual['branch']['horizon_seconds']=cfg['suffix_seconds_by_game'][g]
            view=EvaluationPolicyView(policy,cfg['sampling_seed']+seed)
            try:
                factual=collect_factual(view,game,seed,cfg['sampling_seed']+seed,actual,ocr)
                dump(out/'collection'/case/'factual.json',{**factual,'calls':[{k:v for k,v in c.items() if k!='sample'} for c in factual['calls']]})
            except InterruptedError:
                persist();return train,held,reports
            except (ValueError,ReplayMismatch) as error:
                reports.append({'game':g,'seed':seed,'stage':'factual','error':str(error)});persist();continue
            candidates_at=select_failures(factual,2,actual)
            for selected in candidates_at:
                if time.time()>local['collection_deadline_unix']:persist();return train,held,reports
                index=selected['index'];node=factual['calls'][index];original=choice(node['response'])
                label=f'{case}-node{index}';outcomes={};records={};proposal=None
                try:
                    candidates,proposal=generate_candidates(policy,node['request'],original,count=4,
                        seed=cfg['sampling_seed']+seed+index,cfg={'candidate_plan':'compact-diverse','candidate_retry_budget':4,
                        'candidate_max_tokens':256,'collection_deadline_unix':local['collection_deadline_unix']})
                    for candidate in candidates:
                        outcomes[candidate.key]=[];records[candidate.key]=[]
                        for repeat in range(2):
                            if time.time()>local['collection_deadline_unix']:raise InterruptedError('collection deadline')
                            suffix_seed=cfg['sampling_seed']+seed*31+index*11+repeat
                            decoder=PolicyContinuation(policy,suffix_seed)
                            try:
                                result=replay_fork(policy,game,factual,index,candidate.value,suffix_seed,actual,ocr,continuation=decoder)
                                root={'request':node['request'],'target':candidate.value,'sample_id':node['response']['_sample_id'],'step':node['step'],
                                    'evidence':{'source':'model-authored intervention, paired replay verified'}}
                                record=[root,*decoder.records]
                                outcomes[candidate.key].append(result);records[candidate.key].append(record)
                                if result['task_return']>0:
                                    add(progress_rows(record,result['actions'],g,seed,
                                        {'prefix_verified':True,'continuation_source':'policy','policy_version':policy.version,
                                         'parent_call':index,'suffix_seed':suffix_seed,'paired_root_improvement_claimed':False},
                                        (node.get('clock_before') or factual['steps'][node['step']]['before'])['reading']),split)
                            except (ReplayMismatch,ValueError) as error:
                                outcomes[candidate.key].append({'valid':False,'replay_verified':False,'reason':str(error)});records[candidate.key].append([])
                    winner=teacher_winner(candidates,outcomes,actual['branch']['min_margin'])
                    if winner and all(r['task_return']>0 for r in outcomes[winner.key]):
                        evidence={'prefix_verified':True,'continuation_source':'policy','policy_version':policy.version,
                            'candidate_generation':'model-diverse-candidates-v1','candidate_count':len(candidates),
                            'continuation_weights_sha256':cfg['initial_trainable_sha256'],
                            'parent_call':index,'baseline_returns':[r['task_return'] for r in outcomes[candidates[0].key]],
                            'winning_returns':[r['task_return'] for r in outcomes[winner.key]],'final_objective_only':True,
                            'not_a_policy_value_estimate':True}
                        root=correction_row(node['request'],winner.value,g,seed,kind='root-correction',evidence=evidence)
                        add([root],split)
                        for outcome,observed in zip(outcomes[winner.key],records[winner.key]):
                            add(return_chain_rows(observed,outcome['actions'],g,seed,evidence),split)
                    report={'game':g,'seed':seed,'split':split,'node':index,'selection':selected,'proposal':proposal,
                        'outcomes':outcomes,'winner':winner.key if winner else None,'quality':gate(train)}
                except (ValueError,ReplayMismatch) as error:
                    report={'game':g,'seed':seed,'node':index,'split':split,'error':str(error),'proposal':proposal}
                except InterruptedError:
                    reports.append({'game':g,'seed':seed,'node':index,'split':split,'paused':True,'outcomes':outcomes});persist();return train,held,reports
                reports.append(report);dump(out/'collection'/label/'comparison.json',report);persist();count+=1
                print('HUMAN_REPAIR_STATUS',json.dumps({'stage':'model-branch-collection','game':g,'seed':seed,'nodes':count,
                    'winner':report.get('winner'),'quality':gate(train),'validation_rows':len(held),'ppo_enabled':False}),flush=True)
            view.samples.clear();view.calls.clear()
            if gate(train)['passed'] and len(held)>=4:return train,held,reports
    persist();return train,held,reports


def run(cfg,out):
    progress,retention,held=startup(cfg,out)
    from context_experiment import setup
    from pipeline_policy import make_policy,stream_update
    from restored_point_head import attach
    from learned_pointer_tool import install as point_install
    from observation_recall import install as recall_install
    from context_recovery_eval import install_view
    from call_value import ValueRuntime
    from critic_gameplay import play
    from critic_ppo_cycle import save
    from repair_learning_cycle import sft_context
    from human_repair_cycle import sample,validation
    from chain_sft_data import BalancedSampler
    from offline_ocr import prepare_input,OCRProcess
    import torch
    if 'RTX PRO 6000' not in torch.cuda.get_device_name(0).upper():raise ValueError('approved GPU required')
    rollout,environment=setup(cfg);dump(out/'environment.json',environment)
    quality_gate=gate
    if cfg.get('reuse_collection'):
        from chain_repair_collection import load_reuse,quality
        reuse,reuse_manifest=load_reuse(cfg);quality_gate=quality
        from replay_verification import verify
        verify(cfg,out/'replay-render-verification.json',repeats=2)
    p=attach(make_policy(cfg,'cuda:0',checkpoint=cfg['initial_checkpoint']),cfg)
    for head in [p.point_head,p.motion_head]:
        head.eval()
        for parameter in head.parameters():parameter.requires_grad_(False)
    p.context_recovery_enabled=True;point_install(p);recall_install();install_view()
    value=ValueRuntime(p,lr=cfg['critic_learning_rate'],mc_only=True);p.critic_runtime=value
    ctx=sft_context(p,out);bundle,site=prepare_input(cfg['input_root'],out/'perception-worker',manifest_sha256=cfg['perception_manifest_sha256'])
    def status(stage,**kw):
        r={'stage':stage,'policy':p.version,'ppo_enabled':False,**kw};dump(out/'status.json',r);print('HUMAN_REPAIR_STATUS',json.dumps(r),flush=True)
    def evaluate(arm,ocr):
        rows=[]
        for gi,g in enumerate(cfg['sequential_eval_games']):
            for si,seed in enumerate(cfg['repair_eval_seeds']):
                if time.time()>cfg['deadline_unix']-180:raise InterruptedError('evaluation deadline')
                case={'game':g,'seed':seed,'sampling_seed':cfg['sequential_eval_sampling_seed']+gi*3+si,
                    'seconds':cfg.get('eval_seconds_by_game',{}).get(g,cfg['eval_seconds'])}
                metric,_,_,_=play(p,rollout,cfg,out,case,f'{arm}-{g}-{seed}',ocr,learn=False)
                if metric['status']!='complete':raise ValueError('incomplete real game')
                metric['arm']=arm;rows.append(metric);dump(out/(arm+'.json'),rows)
                print('HUMAN_REPAIR_EVAL',json.dumps({k:metric.get(k) for k in ['arm','game','seed','policy_version','raw_score','started','tools','action_ownership']}),flush=True)
        return rows
    with OCRProcess(sys.executable,bundle,site_dir=site) as ocr:
        status('full-processor-preflight')
        for row in progress+retention+held:sample(p,row)
        dump(out/'actual-processor-preflight.json',{'passed':True,'rows':len(progress+retention+held),'updates_before_check':0})
        if cfg.get('reuse_collection'):
            before_loss=json.loads((reuse/'validation-baseline.json').read_text())
            before=json.loads((reuse/'baseline.json').read_text())
            expected={(g,s) for g in cfg['sequential_eval_games'] for s in cfg['repair_eval_seeds']}
            if len(before)!=len(expected) or {(r['game'],r['seed']) for r in before}!=expected or any(r['policy_version']!=p.version for r in before):
                raise ValueError('baseline reuse panel/model mismatch')
            dump(out/'baseline.json',before);dump(out/'validation-baseline.json',before_loss)
            dump(out/'baseline-reuse.json',{'source':reuse_manifest['source_kernel'],'weights_sha256':cfg['initial_trainable_sha256'],
                'same_fixed_seeds':True,'concurrent_baseline_rerun':False,'reason':'unchanged weights/real-time harness; conserve GPU quota'})
            status('baseline-reused',cases=len(before))
        else:
            before_loss=validation(p,held,out,'baseline');status('baseline-evaluation');before=evaluate('baseline',ocr)
        status('model-branch-collection');corrections,extraheld,reports=collect(p,cfg,out,ocr)
        if not quality_gate(corrections)['passed']:
            save(p,value,cfg,out,'collection-paused',{'quality':quality_gate(corrections),'ppo_enabled':False})
            status('collection-paused',status='paused',quality=quality_gate(corrections),sft_started=False);archive(out);return
        fixed=held+extraheld
        if 'general_tower_v2' in cfg['train_games']:
            from tower_wave_data import eligible
            if not any(r.get('game')=='general_tower_v2' and eligible(r) for r in corrections+progress+retention):
                save(p,value,cfg,out,'tower-data-paused',{'reason':'no verified1x whole-wave mechanical Tower labels','ppo_enabled':False})
                status('tower-data-paused',status='paused',sft_started=False,reason='collect verified1x Tower waves before SFT')
                archive(out);return
        status('collection-complete',quality=quality_gate(corrections),validation_rows=len(extraheld))
        # Encode every newly collected label before any optimizer update.
        for row in corrections+extraheld:sample(p,row)
        collected_before=validation(p,fixed,out,'collected-baseline')
        sampler=BalancedSampler(corrections,progress,retention,cfg['sampling_seed']);updates=[]
        for step in range(cfg['chain_sft_steps']):
            if time.time()>cfg['deadline_unix']-1800:raise InterruptedError('SFT boundary; checkpoints retained')
            rows=sampler.draw(step);update=stream_update(p,ctx,[sample(p,r) for r in rows],{**cfg,'learning_rate':cfg['repair_sft_lr']},supervised=True)
            updates.append(update);status('sft',step=step+1,steps=cfg['chain_sft_steps'],last_update=update)
            if (step+1)%50==0:save(p,value,cfg,out,f'chain-{step+1:04}',{'step':step+1,'ppo_enabled':False})
        save(p,value,cfg,out,'chain-final',{'step':len(updates),'ppo_enabled':False})
        dump(out/'training-chain.json',{'updates':updates,'sampling':'4correction/4verified-progress(2focal+2broad)/2retention, game-balanced, least-used rows','source_policy':cfg['initial_policy']})
        after_loss=validation(p,fixed,out,'after');status('after-evaluation');after=evaluate('after',ocr)
        dump(out/'comparison.json',{'arms':{'baseline':before,'after':after},'fixed_loss':{'before':collected_before,'after':after_loss},'original_panel_loss_before':before_loss,
            'scope':'same harness, fresh three-seed four-game panel; not official score','ppo_enabled':False})
        status('complete',status='complete',updates=len(updates),evaluation_cases=24);archive(out)


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--config',type=Path,required=True);a.add_argument('--out',type=Path,required=True);a.add_argument('--startup-check',action='store_true');args=a.parse_args()
    cfg=json.loads(args.config.read_text());args.out.mkdir(parents=True,exist_ok=False)
    try:
        if args.startup_check:startup(cfg,args.out)
        else:run(cfg,args.out)
    except BaseException as error:
        dump(args.out/'failure.json',{'type':type(error).__name__,'error':str(error)});archive(args.out);raise
    finally:
        import torch.distributed as dist
        if dist.is_initialized():dist.destroy_process_group()
