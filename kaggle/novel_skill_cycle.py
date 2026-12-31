"""New skill CE is primary; 37-game successes preserve the source policy."""
import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path
import random
import time
import zipfile

from pipeline_common import dump


def materialize(cfg):
    from human_repair_cycle import native_rows
    from novel_skill_data import materialize as novel
    data,manifest=novel(cfg)
    native=native_rows(cfg);held=native_rows(cfg,True)+data['validation']
    from human_repair_data import request
    from novel_skill_data import sha
    root=Path(cfg['retention_holdout']).resolve();certificate=json.loads((root/'manifest.json').read_text())
    for name,digest in certificate['files_sha256'].items():
        p=(root/name).resolve()
        if not p.is_relative_to(root) or sha(p)!=digest:raise ValueError('retention holdout changed')
    for row in json.loads((root/'examples.json').read_text()):
        if row['split']!='validation':raise ValueError('retention holdout must be validation-only')
        held.append({**row,'request':request(row,root),'panel':'fixed-human-actor-retention'})
    return native,data['train'],held,manifest


def startup(cfg,out):
    from context_experiment import setup
    setup(cfg,check_model_environment=False)
    from critic_ppo_cycle import verify_resume_checkpoint
    from structured_actions import validate_target
    if cfg.get('ppo_enabled') is not False or cfg.get('preserve_automatic_controllers') is not False:raise ValueError('SFT-only model-owned inputs')
    if verify_resume_checkpoint(Path(cfg['initial_checkpoint']))['policy']!=200180:raise ValueError('preserve Tower-capable source200180')
    native,novel,held,manifest=materialize(cfg)
    for row in native+novel+held:validate_target(row['target'],row['request']['response_schema'])
    if {r['id'] for r in native+novel}&{r['id'] for r in held}:raise ValueError('validation overlap')
    if cfg['minibatch_calls_per_rank']!=8:raise ValueError('registered five-new/three-retention batch')
    if not {'general_tower_v2','general_memory_v1','general_target_v1'}<={r['game'] for r in held}:raise ValueError('focal loss coverage missing')
    dump(out/'startup-check.json',{'passed':True,'initial_policy':200180,'native_rows':len(native),'native_games':len({r['game'] for r in native}),
        'novel_rows':len(novel),'novel_kinds':dict(Counter(r['kind'] for r in novel)),
        'held_rows':len(held),'updates':cfg['novel_sft_steps'],'ppo_enabled':False})
    return native,novel,held


def batch(native,novel,step,seed):
    groups=defaultdict(list)
    for r in native:groups[r['game']].append(r)
    rng=random.Random(seed+step);games=sorted(groups)
    # Every complete 37-slot cycle covers all games; source weights express
    # confidence, not a hidden change in the ratio of new and retention lessons.
    kept=[rng.choice(groups[games[(step*3+i)%len(games)]]) for i in range(3)]
    q=[r for r in novel if r['kind']=='select_region'];a=[r for r in novel if r['kind']=='use_prediction']
    return [rng.choice(q),rng.choice(a),*[rng.choice(novel) for _ in range(3)],*kept]


def run(cfg,out):
    native,novel,held=startup(cfg,out)
    from context_experiment import setup
    from pipeline_policy import make_policy,stream_update
    from human_repair_cycle import sample,validation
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
    if 'RTX PRO 6000' not in torch.cuda.get_device_name(0).upper():raise ValueError('approved GPU required')
    rollout,environment=setup(cfg);dump(out/'environment.json',environment)
    p=attach(make_policy(cfg,'cuda:0',checkpoint=cfg['initial_checkpoint']),cfg)
    p.optimizer.state.clear() # fresh optimizer for the deliberately new objective
    for head in [p.point_head,p.motion_head]:
        head.eval()
        for parameter in head.parameters():parameter.requires_grad_(False)
    p.context_recovery_enabled=True;point_install(p);recall_install();install_view()
    value=ValueRuntime(p,lr=cfg['critic_learning_rate'],mc_only=True);p.critic_runtime=value
    ctx=sft_context(p,out);bundle,site=prepare_input(cfg['input_root'],out/'perception-worker',manifest_sha256=cfg['perception_manifest_sha256'])
    def status(stage,**kw):
        r={'stage':stage,'policy':p.version,'ppo_enabled':False,**kw};dump(out/'status.json',r)
        print('HUMAN_REPAIR_STATUS',json.dumps(r),flush=True)
    def evaluate(arm,ocr):
        rows=[]
        for gi,g in enumerate(cfg['sequential_eval_games']):
            for si,seed in enumerate(cfg['repair_eval_seeds']):
                if time.time()>cfg['deadline_unix']-180:raise InterruptedError('evaluation paused; retained checkpoint')
                case={'game':g,'seed':seed,'sampling_seed':cfg['sequential_eval_sampling_seed']+gi*3+si,
                    'seconds':cfg.get('eval_seconds_by_game',{}).get(g,cfg['eval_seconds'])}
                metric,_,_,_=play(p,rollout,cfg,out,case,f'{arm}-{g}-{seed}',ocr,learn=False)
                if metric['status']!='complete':raise ValueError('incomplete paired game')
                metric['arm']=arm;rows.append(metric);dump(out/f'{arm}.json',rows)
                print('HUMAN_REPAIR_EVAL',json.dumps({k:metric.get(k) for k in ['arm','game','seed','policy_version','raw_score','started','tools','action_ownership']}),flush=True)
        return rows
    with OCRProcess(sys.executable,bundle,site_dir=site) as ocr:
        status('full-processor-preflight');lengths=[]
        for row in native+novel+held:
            s=sample(p,row)['sample'];lengths.append(int(s.inputs['input_ids'].shape[-1]));del s
        dump(out/'actual-processor-preflight.json',{'passed':True,'rows':len(lengths),'max_prefix_tokens':max(lengths),'updates_before_check':0})
        status('baseline-validation');before_loss=validation(p,held,out,'baseline')
        status('baseline-evaluation');before=evaluate('baseline',ocr)
        updates=[];exposures=Counter();kinds=Counter()
        for step in range(cfg['novel_sft_steps']):
            if time.time()>cfg['deadline_unix']-3600:raise InterruptedError('training boundary; saved checkpoints retained')
            rows=batch(native,novel,step,cfg['sampling_seed']);records=[sample(p,r) for r in rows]
            update=stream_update(p,ctx,records,{**cfg,'learning_rate':cfg['repair_sft_lr']},supervised=True)
            if update['optimizer_steps']!=1:raise ValueError('registered one-update batch')
            updates.append(update);exposures.update(r['game'] for r in rows);kinds.update(r.get('kind','unknown') for r in rows)
            status('sft',step=step+1,steps=cfg['novel_sft_steps'],last_update=update)
            if (step+1)%30==0:save(p,value,cfg,out,f'novel-{step+1:04}',{'step':step+1,'ppo_enabled':False})
        save(p,value,cfg,out,'novel-final',{'step':len(updates),'ppo_enabled':False})
        dump(out/'training-novel.json',{'updates':updates,'steps':len(updates),'source_policy':200180,'game_exposures':dict(exposures),'kinds':dict(kinds),'ppo_enabled':False})
        status('after-validation');after_loss=validation(p,held,out,'novel')
        status('after-evaluation');after=evaluate('novel',ocr)
        dump(out/'comparison.json',{'arms':{'baseline':before,'novel':after},'fixed_loss':{'baseline':before_loss,'novel':after_loss},
            'scope':'same-harness paired four-game evaluation; new region-choice labels + 37-game retention; not official score'})
        status('complete',status='complete',updates=len(updates),evaluation_cases=24)
        with zipfile.ZipFile(out/'training-audit.zip','w',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
            for path in out.rglob('*'):
                if path.is_file() and 'checkpoints' not in path.parts and path.suffix in {'.json','.jsonl'}:z.write(path,path.relative_to(out).as_posix())


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--config',type=Path,required=True);parser.add_argument('--out',type=Path,required=True);parser.add_argument('--startup-check',action='store_true');a=parser.parse_args()
    cfg=json.loads(a.config.read_text());a.out.mkdir(parents=True,exist_ok=False)
    try:
        if a.startup_check:startup(cfg,a.out)
        else:run(cfg,a.out)
    except BaseException as e:
        dump(a.out/'failure.json',{'type':type(e).__name__,'error':str(e),'checkpoints_retained':True});raise
    finally:
        import torch.distributed as dist
        if dist.is_initialized():dist.destroy_process_group()
