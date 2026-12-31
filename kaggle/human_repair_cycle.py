"""Equal-update native-only vs human/recall SFT; model-owned paired evaluation."""
import argparse
from collections import Counter,defaultdict
import copy
import json
from pathlib import Path
import random
import time
import zipfile

from pipeline_common import dump

FOCAL={'general_tower_v2','general_target_v1','general_memory_v1'}


def native_rows(cfg,validation=False):
    from repair_learning_data import unsafe_target
    from ppo_preflight import request_from_row
    root=Path(cfg['retention_data']);path=root/('validation.jsonl' if validation else 'train.jsonl')
    pools=defaultdict(list)
    for text in path.read_text().splitlines():
        r=json.loads(text);t=r['target']
        if r['game'] not in cfg['train_games'] or not r.get('native_event_verified') or unsafe_target(t):continue
        if r['game']=='general_tower_v2' and ('cancel' in r.get('kind','') or '"Escape"' in json.dumps(t)):continue
        if r['game']=='general_memory_v1' and ('memory' in t or 'cards' in json.dumps(t)):continue
        if r.get('kind','').startswith('public_tool_'):continue
        pools[r['game']].append(r)
    result=[];rng=random.Random(cfg['sampling_seed']+(1 if validation else 0))
    for game,pool in sorted(pools.items()):
        rng.shuffle(pool)
        # Critical main inputs precede detached child recommendations.
        limit=2 if validation else (24 if game in FOCAL else 8)
        chosen=[]
        if game=='general_tower_v2' and not validation:
            for kind in ['tower_start_act','tower_select_act','tower_place_act','tower_wave_act']:
                phase=[r for r in pool if r.get('kind')==kind and r['role']=='main']
                if not phase:raise ValueError('Tower main chain missing '+kind)
                chosen.extend(phase[:2])
        main=[r for r in pool if r['role']=='main' and r not in chosen]
        chosen.extend(main[:max(0,limit-2-len(chosen))])
        child=[r for r in pool if r['role']!='main' and r not in chosen]
        chosen.extend(child[:max(0,limit-len(chosen))])
        chosen.extend(r for r in pool if r not in chosen)
        for row in chosen[:limit]:
            request=request_from_row(row,root)
            if game=='general_memory_v1':
                from agent_runtime import payloads
                if payloads(request['messages'])[0].get('memory'):continue
            result.append({'id':row['id'],'game':game,'role':row['role'],'origin':'native-retention',
                           'kind':row.get('kind'),
                           'request':request,'target':copy.deepcopy(row['target']),
                           'source_weight':1.,'panel':'native-holdout' if validation else 'native-train'})
    if not validation and set(cfg['train_games'])!={r['game'] for r in result}:raise ValueError('native retention lost a game')
    return result


def materialize(cfg):
    from human_repair_data import load,request
    root=Path(cfg['human_data']);data,manifest=load(root)
    native=native_rows(cfg);native_val=native_rows(cfg,True);humans=[];human_val=[]
    for row in data['train']:
        humans.append({**row,'request':request(row,root),'panel':'human-train'})
    # One fixed source-unit panel, keeping query/actor siblings together.
    groups=defaultdict(list)
    for row in data['validation']:groups[(row['game'],row['source_id'])].append(row)
    rng=random.Random(cfg['sampling_seed']+51)
    for game in sorted({g for g,_ in groups}):
        units=[v for (g,_),v in groups.items() if g==game];rng.shuffle(units)
        chosen=[];kinds=set()
        for unit in units:
            if unit[-1]['kind'] not in kinds:chosen.append(unit);kinds.add(unit[-1]['kind'])
        chosen.extend(unit for unit in units if unit not in chosen)
        for unit in chosen[:(12 if game in FOCAL else 2)]:
            for row in unit:human_val.append({**row,'request':request(row,root),'panel':'human-fixed-holdout'})
    if any(not any(r['game']==g for r in human_val) for g in FOCAL):raise ValueError('focal validation coverage missing')
    if {r['id'] for r in native+humans}&{r['id'] for r in native_val+human_val}:raise ValueError('validation ID leakage')
    return native,humans,native_val+human_val,manifest


def sample(policy,row):
    from branch_experiment import correction_sample
    from structured_actions import order_required
    from sft_loss import encode_fields
    item=correction_sample(policy,row);target=order_required(row['target'],row['request']['response_schema'])
    ids,fields=encode_fields(policy.processor.tokenizer,target)
    if ids!=item['sample'].tokens.tolist():raise ValueError('field CE token mismatch')
    item['sample'].sft_fields=fields
    item.update(weight=row['source_weight']/len(ids),experience_origin=row['origin'])
    return item


def validation(policy,rows,out,arm):
    import torch
    from sft_loss import terms,summarize
    measured=[]
    for r in rows:
        s=sample(policy,r)['sample']
        with torch.no_grad():
            d=policy.log_distribution(s,training=False);d=(d*policy.temperature).log_softmax(-1)
            lp=d.gather(-1,s.tokens.to(d.device)[:,None]).squeeze(-1);ce,fields=terms(lp,s.sft_fields)
        measured.append({'id':r['id'],'game':r['game'],'origin':r['origin'],'kind':r.get('kind'),'panel':r['panel'],'ce':float(ce),'fields':fields})
        del s,d,lp,ce
    groups=defaultdict(list)
    for r in measured:groups[r['game']].append(r)
    kinds=defaultdict(list)
    for r in measured:kinds[str(r['kind'])].append(r)
    report={'arm':arm,'rows':measured,'per_kind':{k:{'rows':len(rs),'mean_ce':sum(r['ce'] for r in rs)/len(rs),
                  'fields':summarize([r['fields'] for r in rs])} for k,rs in kinds.items()},'per_game':{g:{'rows':len(rs),'mean_ce':sum(r['ce'] for r in rs)/len(rs),
                  'fields':summarize([r['fields'] for r in rs])} for g,rs in groups.items()},'scope':'fixed labels; real gameplay evaluated separately'}
    dump(out/f'validation-{arm}.json',report)
    print('HUMAN_REPAIR_VALIDATION',json.dumps({'arm':arm,'games':{g:{'n':len(rs),'ce':sum(r['ce'] for r in rs)/len(rs)} for g,rs in groups.items()}}),flush=True)
    return report


def balanced_batch(native,human,batch_size,rng,focus_games=None):
    # Equal games inside each source; source_weight remains the confidence weight.
    groups=defaultdict(list)
    for r in native:groups[r['game']].append(r)
    hg=defaultdict(list)
    for r in human:hg[r['game']].append(r)
    focus=sorted(focus_games or hg or groups)
    if set(focus)-set(groups):raise ValueError('control arm lacks a focused game')
    # Draw every game before drawing source rows. Different pool lengths must
    # not change the game distribution of the treatment/control comparison.
    games=[rng.choice(focus if i%2==0 else sorted(groups)) for i in range(batch_size)]
    chosen=[]
    for i,g in enumerate(games):
        pool=hg if human and i%2==0 else groups
        chosen.append(rng.choice(pool[g]))
    return chosen


def startup(cfg,out):
    from context_experiment import setup
    setup(cfg,check_model_environment=False)
    from critic_ppo_cycle import verify_resume_checkpoint
    if cfg.get('ppo_enabled') is not False or cfg.get('preserve_automatic_controllers') is not False:raise ValueError('SFT only, model-owned inputs required')
    if verify_resume_checkpoint(Path(cfg['initial_checkpoint']))['policy']!=1227:raise ValueError('preserve selected source1227')
    native,human,held,manifest=materialize(cfg)
    from structured_actions import validate_target
    for row in native+human+held:validate_target(row['target'],row['request']['response_schema'])
    report={'passed':True,'source_policy':1227,'native_rows':len(native),'native_games':len({r['game'] for r in native}),
            'human_rows':len(human),'human_games':len({r['game'] for r in human}),'human_rows_by_game':dict(Counter(r['game'] for r in human)),
            'held_rows':len(held),'focal_validation':{g:sum(r['game']==g for r in held) for g in FOCAL},
            'equal_arm_updates':cfg['human_repair_steps'],'ppo_enabled':False}
    dump(out/'startup-check.json',report);return native,human,held


def run(cfg,out):
    native,human,held=startup(cfg,out)
    from context_experiment import setup
    from pipeline_policy import make_policy,stream_update
    from repair_learning_cycle import sft_context,switch_policy
    from restored_point_head import attach
    from learned_pointer_tool import install as point_install
    from observation_recall import install as recall_install
    from context_recovery_eval import install_view
    from critic_gameplay import play
    from critic_ppo_cycle import save
    from call_value import ValueRuntime
    from offline_ocr import prepare_input,OCRProcess
    import torch,sys
    if 'RTX PRO 6000' not in torch.cuda.get_device_name(0).upper():raise ValueError('retain approved RTX Pro6000')
    rollout,environment=setup(cfg);dump(out/'environment.json',environment)
    p=attach(make_policy(cfg,'cuda:0',checkpoint=cfg['initial_checkpoint']),cfg)
    for head in [p.point_head,p.motion_head]:
        head.eval()
        for parameter in head.parameters():parameter.requires_grad_(False)
    p.context_recovery_enabled=True;point_install(p);recall_install();install_view()
    value=ValueRuntime(p,lr=cfg['critic_learning_rate'],mc_only=True);p.critic_runtime=value
    ctx=sft_context(p,out);bundle,site=prepare_input(cfg['input_root'],out/'perception-worker',manifest_sha256=cfg['perception_manifest_sha256'])
    source=Path(cfg['initial_checkpoint']);comparisons={};losses={};exposure_reports={}
    def status(stage,**kw):
        report={'stage':stage,'policy':p.version,'ppo_enabled':False,**kw};dump(out/'status.json',report)
        print('HUMAN_REPAIR_STATUS',json.dumps(report),flush=True)
    def evaluate(arm,ocr):
        rows=[]
        for gi,g in enumerate(cfg['sequential_eval_games']):
            for si,seed in enumerate(cfg['repair_eval_seeds']):
                if time.time()>cfg['deadline_unix']-180:raise InterruptedError('evaluation boundary; checkpoints retained')
                case={'game':g,'seed':seed,'sampling_seed':cfg['sequential_eval_sampling_seed']+gi*3+si,
                      'seconds':cfg.get('eval_seconds_by_game',{}).get(g,cfg['eval_seconds'])}
                metric,_,_,_=play(p,rollout,cfg,out,case,f'{arm}-{g}-{seed}',ocr,learn=False)
                if metric['status']!='complete':raise ValueError('incomplete paired evaluation')
                metric['arm']=arm;rows.append(metric);dump(out/f'{arm}.json',rows)
                print('HUMAN_REPAIR_EVAL',json.dumps({k:metric.get(k) for k in ['arm','game','seed','policy_version','raw_score','started','tools','action_ownership']}),flush=True)
        return rows
    with OCRProcess(sys.executable,bundle,site_dir=site) as ocr:
        status('full-processor-preflight')
        lengths=[]
        for row in native+human+held:
            s=sample(p,row)['sample'];lengths.append(int(s.inputs['input_ids'].shape[-1]));del s
        dump(out/'actual-processor-preflight.json',{'passed':True,'rows':len(lengths),'max_prefix_tokens':max(lengths),'updates_before_check':0})
        status('baseline-validation');losses['baseline']=validation(p,held,out,'baseline')
        status('baseline-evaluation');comparisons['baseline']=evaluate('baseline',ocr)
        for ai,arm in enumerate(['native-control','human-repair']):
            switch_policy(p,source,cfg);p.version=200000+ai*500
            updates=[];exposures=Counter()
            for step in range(cfg['human_repair_steps']):
                if time.time()>cfg['deadline_unix']-3600:raise InterruptedError('training boundary; complete trial not claimed')
                rows=balanced_batch(native,human if ai else [],cfg['minibatch_calls_per_rank'],
                    random.Random(cfg['sampling_seed']+step),focus_games={r['game'] for r in human})
                exposures.update(r['game'] for r in rows)
                batch=[sample(p,row) for row in rows]
                update=stream_update(p,ctx,batch,{**cfg,'learning_rate':cfg['repair_sft_lr']},supervised=True)
                updates.append(update);status('sft',arm=arm,step=step+1,steps=cfg['human_repair_steps'],last_update=update)
                if (step+1)%40==0:save(p,value,cfg,out,f'{arm}-{step+1:04}',{'arm':arm,'step':step+1,'ppo_enabled':False})
            save(p,value,cfg,out,arm+'-final',{'arm':arm,'step':len(updates),'ppo_enabled':False})
            exposure_reports[arm]=dict(exposures)
            dump(out/f'training-{arm}.json',{'updates':updates,'steps':len(updates),'source_policy':1227,'game_exposures':dict(exposures),'ppo_enabled':False})
            status('after-validation',arm=arm);losses[arm]=validation(p,held,out,arm)
            status('after-evaluation',arm=arm);comparisons[arm]=evaluate(arm,ocr)
        if exposure_reports['native-control']!=exposure_reports['human-repair']:raise ValueError('A/B game exposure mismatch')
        dump(out/'comparison.json',{'arms':comparisons,'fixed_loss':losses,'game_exposures':exposure_reports,'per_game_exposure_matched':True,
            'scope':'equal updates and per-game draws, paired model-owned harness; no automatic controller; not official Kaggle score'})
        status('complete',status='complete',arms_completed=2,updates_per_arm=cfg['human_repair_steps'],evaluation_cases=36)
        with zipfile.ZipFile(out/'training-audit.zip','w',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
            for path in out.rglob('*'):
                if path.is_file() and 'checkpoints' not in path.parts and path.suffix in {'.json','.jsonl'}:z.write(path,path.relative_to(out).as_posix())


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--startup-check',action='store_true');a=p.parse_args()
    cfg=json.loads(a.config.read_text());a.out.mkdir(parents=True,exist_ok=False)
    try:
        if a.startup_check:startup(cfg,a.out)
        else:run(cfg,a.out)
    except BaseException as e:
        dump(a.out/'failure.json',{'type':type(e).__name__,'error':str(e),'checkpoints_retained':True});raise
    finally:
        import torch.distributed as dist
        if dist.is_initialized():dist.destroy_process_group()
