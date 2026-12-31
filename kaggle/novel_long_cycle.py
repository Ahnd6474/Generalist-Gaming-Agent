"""Continue identical new-skill SFT with optimizer/RNG and periodic real play."""
import argparse
from collections import Counter
import copy
import json
from pathlib import Path
import time
import zipfile

from pipeline_common import dump

EVAL_KEYS=['sequential_eval_games','repair_eval_seeds','sequential_eval_sampling_seed','eval_seconds',
    'eval_seconds_by_game','max_pixels','model_revision','action_policy','agent_harness',
    'preserve_automatic_controllers','learned_pointer_tool','max_sequence_length']


def verify_reuse(cfg,held,controller=None):
    from novel_skill_data import sha
    root=Path(cfg['baseline_reuse']).resolve();spec=json.loads((root/'reuse.json').read_text())
    if spec['policy']!=cfg['initial_policy'] or spec['policy_sha256']!=cfg['initial_trainable_sha256']:raise ValueError('baseline weights differ')
    for name,digest in spec['files_sha256'].items():
        p=(root/name).resolve()
        if not p.is_relative_to(root) or sha(p)!=digest:raise ValueError('baseline reuse file changed: '+name)
    prior=json.loads((root/'config.json').read_text())
    if any(cfg.get(k)!=prior.get(k) for k in EVAL_KEYS):raise ValueError('baseline evaluation conditions changed')
    controller=Path(controller).resolve() if controller else Path(__file__).resolve().parent
    for name,digest in spec['harness_sha256'].items():
        p=(controller/name).resolve()
        if not p.is_relative_to(controller) or sha(p)!=digest:raise ValueError('baseline harness changed: '+name)
    status=json.loads((root/'status.json').read_text())
    if status.get('status')!='complete' or status.get('policy')!=cfg['initial_policy']:raise ValueError('baseline policy incomplete')
    rows=json.loads((root/'games.json').read_text());validation=json.loads((root/'validation.json').read_text())
    expected={(g,s) for g in cfg['sequential_eval_games'] for s in cfg['repair_eval_seeds']}
    if len(rows)!=len(expected) or {(r['game'],r['seed']) for r in rows}!=expected:raise ValueError('incomplete reused game panel')
    if any(r['policy_version']!=cfg['initial_policy'] or r['status']!='complete' or r['action_ownership']['automatic_game_actions'] for r in rows):raise ValueError('baseline is not the selected model-owned policy')
    if sorted(r['id'] for r in held)!=sorted(r['id'] for r in validation['rows']):raise ValueError('fixed validation rows changed')
    return rows,validation


def restore_training_state(policy,checkpoint):
    """Called at the training boundary, after validation/preprocessing RNG use."""
    import torch
    saved=torch.load(Path(checkpoint)/'learner.pt',map_location='cpu',weights_only=True)
    if saved['version']!=policy.version:raise ValueError('optimizer policy version differs')
    policy.optimizer.load_state_dict(saved['optimizer']);policy.baselines=copy.deepcopy(saved['baselines'])
    torch.set_rng_state(saved['rng'])
    if saved.get('cuda_rng'):
        if not torch.cuda.is_available() or len(saved['cuda_rng'])!=torch.cuda.device_count():raise ValueError('saved CUDA RNG/device count differs')
        torch.cuda.set_rng_state_all(saved['cuda_rng'])
    current=policy.optimizer.state_dict()
    def steps(state):return sorted({int(v['step']) for v in state['state'].values() if 'step' in v})
    if steps(current)!=steps(saved['optimizer']) or len(current['state'])!=len(saved['optimizer']['state']):raise ValueError('optimizer moments not restored')
    return {'policy':policy.version,'optimizer_states':len(current['state']),'optimizer_steps':steps(current),
        'cpu_rng_restored':True,'cuda_rng_states':len(saved.get('cuda_rng',[]))}


def startup(cfg,out):
    from context_experiment import setup
    setup(cfg,check_model_environment=False)
    from critic_ppo_cycle import verify_resume_checkpoint
    from novel_skill_cycle import materialize
    from structured_actions import validate_target
    if cfg.get('ppo_enabled') is not False or cfg.get('preserve_automatic_controllers') is not False:raise ValueError('SFT-only model-owned actions required')
    if cfg['initial_policy']!=200300 or verify_resume_checkpoint(Path(cfg['initial_checkpoint']))['policy']!=200300:raise ValueError('continue verified policy200300')
    if cfg['minibatch_calls_per_rank']!=8 or cfg['repair_sft_lr']!=1e-6 or cfg['sampling_start_step']!=120:raise ValueError('preserve existing SFT method')
    if cfg['novel_sft_steps']!=2400 or cfg['long_eval_steps']!=[600,1200,1800,2400]:raise ValueError('registered long-run schedule changed')
    native,novel,held,_=materialize(cfg)
    for row in native+novel+held:validate_target(row['target'],row['request']['response_schema'])
    if {r['id'] for r in native+novel}&{r['id'] for r in held}:raise ValueError('validation overlap')
    verify_reuse(cfg,held,controller=cfg.get('frozen_controller'))
    report={'passed':True,'initial_policy':200300,'native_rows':len(native),'native_games':len({r['game'] for r in native}),
        'novel_rows':len(novel),'held_rows':len(held),'additional_updates':2400,'sampling_start_step':120,
        'checkpoint_interval':200,'paired_game_evaluations_at_steps':cfg['long_eval_steps'],
        'reused_baseline_cases':12,'planned_fresh_evaluations':48,'ppo_enabled':False}
    dump(out/'startup-check.json',report);return native,novel,held


def archive(out):
    temp=out/'training-audit.partial.zip'
    with zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for path in out.rglob('*'):
            if path.is_file() and 'checkpoints' not in path.parts and path.suffix in {'.json','.jsonl'}:z.write(path,path.relative_to(out).as_posix())
    temp.replace(out/'training-audit.zip')


def run(cfg,out):
    native,novel,held=startup(cfg,out)
    from context_experiment import setup
    from pipeline_policy import make_policy,stream_update
    from human_repair_cycle import sample,validation
    from novel_skill_cycle import batch
    from repair_learning_cycle import sft_context
    from restored_point_head import attach
    from learned_pointer_tool import install as point_install
    from observation_recall import install as recall_install
    from context_recovery_eval import install_view
    from critic_gameplay import play
    from critic_ppo_cycle import save
    from call_value import ValueRuntime
    from offline_ocr import prepare_input,OCRProcess
    import torch,sys
    if 'RTX PRO 6000' not in torch.cuda.get_device_name(0).upper():raise ValueError('approved RTX Pro6000 required')
    rollout,environment=setup(cfg);dump(out/'environment.json',environment)
    p=attach(make_policy(cfg,'cuda:0',checkpoint=cfg['initial_checkpoint'],resume=True),cfg)
    for head in [p.point_head,p.motion_head]:
        head.eval()
        for parameter in head.parameters():parameter.requires_grad_(False)
    p.context_recovery_enabled=True;point_install(p);recall_install();install_view()
    value=ValueRuntime(p,lr=cfg['critic_learning_rate'],mc_only=True);p.critic_runtime=value
    ctx=sft_context(p,out);bundle,site=prepare_input(cfg['input_root'],out/'perception-worker',manifest_sha256=cfg['perception_manifest_sha256'])
    updates=[];exposures=Counter();kinds=Counter();arms={};losses={}
    def status(stage,**kw):
        r={'stage':stage,'policy':p.version,'ppo_enabled':False,**kw};dump(out/'status.json',r)
        print('HUMAN_REPAIR_STATUS',json.dumps(r),flush=True)
    def progress(step,phase):
        return {'additional_step':step,'sampling_next_step':cfg['sampling_start_step']+step,
            'initial_policy':cfg['initial_policy'],'phase':phase,'ppo_enabled':False}
    def record_training():
        dump(out/'training-novel.json',{'updates':updates,'steps':len(updates),'source_policy':200300,
            'sampling_start_step':120,'game_exposures':dict(exposures),'kinds':dict(kinds),'ppo_enabled':False})
    def comparison():
        dump(out/'comparison.json',{'arms':arms,'fixed_loss':losses,'steps_completed':len(updates),
            'scope':'same harness; baseline reused from completed policy200300; four games x three seeds per milestone; not official score'})
    def evaluate(arm,ocr):
        rows=[]
        for gi,g in enumerate(cfg['sequential_eval_games']):
            for si,seed in enumerate(cfg['repair_eval_seeds']):
                if time.time()>cfg['deadline_unix']-180:raise InterruptedError('evaluation deadline; checkpoint already saved')
                case={'game':g,'seed':seed,'sampling_seed':cfg['sequential_eval_sampling_seed']+gi*3+si,
                    'seconds':cfg.get('eval_seconds_by_game',{}).get(g,cfg['eval_seconds'])}
                metric,_,_,_=play(p,rollout,cfg,out,case,f'{arm}-{g}-{seed}',ocr,learn=False)
                if metric['status']!='complete':raise ValueError('incomplete milestone game')
                metric['arm']=arm;rows.append(metric);dump(out/f'{arm}.json',rows)
                print('HUMAN_REPAIR_EVAL',json.dumps({k:metric.get(k) for k in ['arm','game','seed','policy_version','raw_score','started','tools','action_ownership']}),flush=True)
        return rows
    with OCRProcess(sys.executable,bundle,site_dir=site) as ocr:
        status('full-processor-preflight');lengths=[]
        for row in native+novel+held:
            s=sample(p,row)['sample'];lengths.append(int(s.inputs['input_ids'].shape[-1]));del s
        dump(out/'actual-processor-preflight.json',{'passed':True,'rows':len(lengths),'max_prefix_tokens':max(lengths),'updates_before_check':0})
        before,before_loss=verify_reuse(cfg,held,controller=cfg.get('frozen_controller'))
        arms['baseline']=before;losses['baseline']=before_loss
        dump(out/'baseline.json',before);dump(out/'validation-baseline.json',before_loss)
        status('baseline-reused',cases=12,source_policy=200300)
        audit=restore_training_state(p,cfg['initial_checkpoint'])
        if audit['optimizer_steps']!=[120]:raise ValueError('source optimizer must continue completed120SFTupdates')
        dump(out/'resume-audit.json',audit)
        started=time.time()
        for step in range(cfg['novel_sft_steps']):
            if time.time()>cfg['deadline_unix']-1800:
                save(p,value,cfg,out,f'paused-{step:04}',progress(step,'budget-paused'))
                record_training();comparison();status('paused',status='paused',step=step,steps=2400);archive(out);return
            rows=batch(native,novel,cfg['sampling_start_step']+step,cfg['sampling_seed'])
            records=[sample(p,r) for r in rows]
            update=stream_update(p,ctx,records,{**cfg,'learning_rate':cfg['repair_sft_lr']},supervised=True)
            if update['optimizer_steps']!=1:raise ValueError('one-update batch changed')
            updates.append(update);exposures.update(r['game'] for r in rows);kinds.update(r.get('kind','unknown') for r in rows)
            status('sft',step=step+1,steps=2400,sampling_step=cfg['sampling_start_step']+step,
                elapsed_training_and_evaluation_s=round(time.time()-started,1),last_update=update)
            if (step+1)%200==0:
                save(p,value,cfg,out,f'long-{step+1:04}',progress(step+1,'checkpoint'))
                record_training()
            if step+1 in cfg['long_eval_steps']:
                arm=f'step{step+1:04}'
                status('milestone-validation',step=step+1,arm=arm);losses[arm]=validation(p,held,out,arm)
                # Evaluations consume sampling RNG. Preserve the learner's RNG
                # boundary so diagnostics do not alter subsequent SFT updates.
                status('milestone-evaluation',step=step+1,arm=arm);arms[arm]=evaluate(arm,ocr)
                restore_training_state(p,out/'checkpoints'/f'long-{step+1:04}')
                comparison();archive(out)
        status('complete',status='complete',updates=len(updates),fresh_evaluation_cases=48,reused_baseline_cases=12)
        record_training();comparison();archive(out)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--config',type=Path,required=True);parser.add_argument('--out',type=Path,required=True);parser.add_argument('--startup-check',action='store_true');args=parser.parse_args()
    cfg=json.loads(args.config.read_text());args.out.mkdir(parents=True,exist_ok=False)
    try:
        if args.startup_check:startup(cfg,args.out)
        else:run(cfg,args.out)
    except BaseException as e:
        dump(args.out/'failure.json',{'type':type(e).__name__,'error':str(e),'checkpoints_retained':True});archive(args.out);raise
    finally:
        import torch.distributed as dist
        if dist.is_initialized():dist.destroy_process_group()
