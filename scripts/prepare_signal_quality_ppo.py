"""Prepare one fixed-budget fresh round; preserve the running control experiment."""
import copy,hashlib,json,math,shutil,sys,zipfile
from collections import defaultdict
from pathlib import Path
from human_play.paths import ROOT,configure_runtime
configure_runtime()
from scripts.prepare_critic_ppo import dump,sha
from scripts.notebook_source_archive import embedded_sources,pack
from signal_quality import DEFAULT
from noise_allocation import allocate
OUT=ROOT/'.tools/signal-quality-ppo-v1';CONTROL=ROOT/'.tools/full-buffer-ppo-v1';ORIGINAL=ROOT/'.tools/guarded-outcome-ppo-v1'


def focus_cases(cfg,status,policy):
    """Seed replay only: retain known training successes, reserve fresh trials."""
    result={};excluded=set(cfg['eval_seeds'])
    inherited=(status.get('success_progress') or [{}])[0].get('games',{})
    for game in ['general_tower_v2','general_target_v1']:
        known=[]
        if policy!=200420:known.extend(r['seed'] for r in status.get('verified_progress',[]) if r['game']==game and r['verified'])
        known.extend(inherited.get(game,{}).get('successful_seeds',[]))
        seen=set();selected=[]
        for seed in known:
            if seed in excluded:raise ValueError('evaluation seed in training-success hints')
            if seed not in seen:selected.append({'seed':seed});seen.add(seed)
            if len(selected)>=4:break
        result[game]=selected
    return result


def choose(*,allow_pending=False):
    original=json.loads((ORIGINAL/'output/sequential-state.json').read_text())
    selection={'policy':200420,'checkpoint':str(ORIGINAL/'output'/original['checkpoint']),
        'baseline':original['baseline'],'reason':'known original source; control evaluation still pending',
        'initial_cost_multipliers':json.loads((ORIGINAL/'deployment.json').read_text())['config']['initial_cost_multipliers']}
    comparison=CONTROL/'output/comparison.json'
    if not comparison.is_file():
        if allow_pending:return selection
        raise ValueError('wait for completed control paired evaluation')
    data=json.loads(comparison.read_text());state=json.loads((CONTROL/'output/sequential-state.json').read_text())
    if state['status']!='complete' or len(data['before'])!=12 or len(data['after'])!=12:raise ValueError('incomplete source evaluation')
    means=[]
    for game in sorted({r['game'] for r in data['before']}):
        a=[r['normalized_score'] for r in data['before'] if r['game']==game];b=[r['normalized_score'] for r in data['after'] if r['game']==game]
        if len(a)!=3 or len(b)!=3 or not all(isinstance(x,(int,float)) and math.isfinite(x) for x in a+b):raise ValueError('invalid source game comparison')
        means.append({'game':game,'before':sum(a)/3,'after':sum(b)/3})
    # Conservative four-game choice; no official-score claim from three seeds.
    improved=all(r['after']>=r['before']-1e-12 for r in means) and any(r['after']>r['before']+1e-12 for r in means)
    if improved:
        selection.update(policy=state['identity']['policy'],checkpoint=str(CONTROL/'output'/state['checkpoint']),
            baseline=data['after'],initial_cost_multipliers=state['cost_multipliers'],reason='latest control has no four-game mean regression and at least one gain')
    else:selection['reason']='latest control did not dominate all four game means; retain original200420'
    selection['control_comparison']=means
    return selection


def prepare(*,allow_pending=False,verified_credit=False):
    if (OUT/'launch-intent.json').exists():raise ValueError('submitted signal experiment is immutable')
    selection=choose(allow_pending=allow_pending);checkpoint=Path(selection['checkpoint'])
    cert=json.loads((checkpoint/'checkpoint.json').read_text())
    for name,digest in cert['files_sha256'].items():
        if sha(checkpoint/name)!=digest:raise ValueError('selected checkpoint hash mismatch: '+name)
    old=json.loads((CONTROL/'deployment.json').read_text());cfg=copy.deepcopy(old['config'])
    for k in ['continuation_manifest_sha256','sequential_resume_root','sequential_contract']:cfg.pop(k,None)
    cfg.update(selected_policy=selection['policy'],initial_trainable_sha256=json.loads((checkpoint/'policy.json').read_text())['trainable_sha256'],
        training_rounds=1,effective_batches_per_epoch=1,ppo_epochs=1,signal_quality=dict(DEFAULT),
        train_seed=10081000,sampling_seed=10091000,unique_training_seeds_per_round=True,
        max_seconds=14400,output_policy_versions=[220501],reuse_prior_baseline=True,
        restore_initial_critic=True,resume_optimizer=selection['policy']!=200420,
        initial_cost_multipliers=selection['initial_cost_multipliers'])
    if verified_credit:
        from verified_call_credit import DEFAULT as CREDIT
        cfg.update(credit_assignment={**CREDIT,'require_memory_audit':True},output_policy_versions=[230601])
    initial=json.loads((ROOT/'.tools/signal-quality-v1/input/signal-state.json').read_text())
    if not allow_pending:
        # Recover public pre-action features from both finished training rounds.
        # These are historical value-regression data, never next actor samples.
        from scripts.audit_signal_quality import load
        from signal_quality import prepare as signal_prepare,advance
        past=load(CONTROL,rounds=(0,1),policy_by_round={0:200420,1:210421})
        current=[r for r in past if r['policy']==210421]
        local={**cfg,'cost_multipliers':selection['initial_cost_multipliers'],'signal_quality_state':initial}
        local.pop('credit_assignment',None)  # historical calibration retains its original objective
        actor,_=signal_prepare(current,local);initial=advance(actor,local)
    public_rows=json.loads((ROOT/'.tools/signal-quality-v1/cached-public-rows.json').read_text());groups=defaultdict(list)
    for r in public_rows:
        if r['eligible']:groups[r['game']].append(r['mc_return']-r['raw_task_value_old']-selection['initial_cost_multipliers'][r['game']]*(r['cost_return']-r['cost_value_old']))
    old_scales={g:max(.05,math.sqrt(sum((x-sum(a)/len(a))**2 for x in a)/len(a))) for g,a in groups.items()}
    status=json.loads((CONTROL/'latest-status.json').read_text());diagnostic=status['batch_diagnostics'][0]
    allocation=allocate(cfg['train_games'],diagnostic,initial['scales'],old_scales,
        {g:cfg['train_seconds_by_game'].get(g,cfg['train_seconds']) for g in cfg['train_games']})
    cfg['success_collection']['extra_episodes_per_game']=allocation['extra_episodes_per_game']
    cfg['success_collection'].update(seed=10101000,sampling_seed=10111000,cases=focus_cases(cfg,status,selection['policy']))
    cfg['success_collection']['minimum_per_round']={g:0 for g in ['general_tower_v2','general_target_v1']}
    stage=OUT/'input';stage.mkdir(parents=True,exist_ok=True);shutil.copytree(checkpoint,stage/'checkpoint',dirs_exist_ok=True)
    dump(stage/'signal-state.json',initial)
    cfg['signal_state_sha256']=sha(stage/'signal-state.json')
    dump(stage/'baseline-prefix.json',selection['baseline']);cfg['baseline_prefix_sha256']=sha(stage/'baseline-prefix.json')
    dump(stage/'level-replay-initial.json',cfg['level_replay']);dump(stage/'collection-provenance.json',selection)
    dump(stage/'noise-allocation.json',allocation);cfg['noise_allocation_sha256']=sha(stage/'noise-allocation.json')
    manifest={'schema':'gga-critic-ppo-input-v1','policy':selection['policy'],'policy_digest':cfg['initial_trainable_sha256'],
        'files_sha256':{p.relative_to(stage).as_posix():sha(p) for p in stage.rglob('*') if p.is_file() and p.name!='critic-input-manifest.json'}}
    dump(stage/'critic-input-manifest.json',manifest);cfg['critic_input_sha256']=sha(stage/'critic-input-manifest.json')
    upload=OUT/'upload';upload.mkdir(parents=True,exist_ok=True);archive=upload/'critic-ppo-input.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for p in stage.rglob('*'):
            if p.is_file():z.write(p,p.relative_to(stage).as_posix())
    dataset='hyeonsoo15/gga-verified-credit-ppo-v1' if verified_credit else 'hyeonsoo15/gga-signal-quality-ppo-v1'
    kernel='hyeonsoo15/gga-verified-credit-ppo' if verified_credit else 'hyeonsoo15/gga-signal-quality-ppo'
    dump(upload/'dataset-metadata.json',{'id':dataset,'title':'GGA Verified Credit PPO V1' if verified_credit else 'GGA Signal Quality PPO V1','licenses':[{'name':'other'}],
        'description':'Private selected checkpoint, fixed historical signal scales, rejected-baseline evidence and fixed98-case allocation. No new teacher or oracle actions.'})
    original=json.loads((ORIGINAL/'deployment.json').read_text());nb=json.loads((ORIGINAL/'deploy'/original['notebook_name']).read_text())
    sources=embedded_sources(json.loads((CONTROL/'deploy'/old['notebook_name']).read_text()))
    for name in ['guarded_outcome_cycle.py','synchronous_ppo.py','sequential_ppo_cycle.py','clipped_call_ppo.py',
                 'balanced_level_replay.py','batch_stability.py','signal_quality.py','noise_allocation.py']:
        sources[name]=(ROOT/'kaggle'/name).read_text(encoding='utf8')
    if verified_credit:
        for name in ['critic_gameplay.py','verified_call_credit.py','memory_credit_environment.py']:
            sources[name]=(ROOT/'kaggle'/name).read_text(encoding='utf8')
    for c in nb['cells']:
        code=''.join(c.get('source',[]));cid=c.get('id')
        if code.startswith('SOURCES = '):
            tail=code[code.index('for name,content in SOURCES.items():'):];c['source']=('SOURCES = '+repr(sources)+'\n'+tail).splitlines(keepends=True)
        elif cid=='branch-sft-setup-1':
            code=code.replace("INPUT_ROOT = Path('/kaggle/input')","INPUT_ROOT = Path('/kaggle/input/datasets')")
            code=code.replace('MAX_SECONDS = 39600','MAX_SECONDS = '+str(cfg['max_seconds']))
            c['source']=code.splitlines(keepends=True)
        elif cid=='branch-sft-config':
            tail=code[code.index('from multigame_data import unpack'):];tail=tail[:tail.index("print('CALL_PPO_INPUT_READY'")]
            c['source']=('CFG='+repr(cfg)+'\nARCHIVE_SHA='+repr(sha(archive))+'\n'+tail+
                'print("CALL_PPO_INPUT_READY",'+repr({'policy':selection['policy'],'cases':98,'rounds':1,'signal_quality':True,'success_counts_block_updates':False})+',flush=True)\n').splitlines(keepends=True)
        if c['cell_type']=='code':compile(''.join(c['source']),cid or 'cell','exec');c.update(outputs=[],execution_count=None)
    nb['cells'][0]['source']=['# Low-compute signal quality PPO\n',
        'One98-episode fresh round,37games per update. Historical advantage scale with gain cap4; '
        'CPU public-state ridge baseline gated on separate seeds; frozen until next round. '
        'Fixed total collection budget with variance-aware independent seeds. No automatic controllers, success gate, or PPO replay of stale actions.\n']
    if verified_credit:nb['cells'][0]['source']=['# Verified call credit and Memory turns\n',
        'Same policy200420,98 training cases/seeds,37games per full-batch step,one update. '
        'Read calls receive no whole-game future return; only bounded verified coordinate-use credit. '
        'Memory pairs are local turn rewards; first reveal, ignored input, novel and known mismatch are distinct. '
        'Private outcome-only audit contains no hidden symbols and never enters actor observations. No autonomous controller.\n']
    name='verified_credit_ppo.ipynb' if verified_credit else 'signal_quality_ppo.ipynb'
    dump(OUT/'deploy'/name,pack(nb));shutil.copyfile(OUT/'deploy'/name,ROOT/'kaggle'/name)
    meta=json.loads((CONTROL/'deploy/kernel-metadata.json').read_text());meta.update(id=kernel,title='GGA Verified Credit PPO' if verified_credit else 'GGA Signal Quality PPO',code_file=name,
        dataset_sources=['hyeonsoo15/gga-ui-expansion-training-v1','hyeonsoo15/gga-ui-expansion-dependencies-v1',dataset],kernel_sources=[])
    dump(OUT/'deploy/kernel-metadata.json',meta)
    for n,s in sources.items():
        p=OUT/'isolated-controller'/n;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(s,encoding='utf8',newline='\n')
    dump(OUT/'startup-config.json',{**cfg,'runtime':str(ROOT/'.tools/ui-expansion-training-v1/game-runtime'),
        'critic_input':str(stage),'initial_checkpoint':str(stage/'checkpoint'),'retention_data':str(ROOT/'.tools/ui-expansion-training-v1/data')})
    dump(OUT/'deployment.json',dict(kernel=kernel,dataset=dataset,notebook_name=name,config=cfg,profile='hyeonsoo15',
        notebook_sha256=sha(OUT/'deploy'/name),upload_directory=str(upload),human_archive_path=str(archive),human_archive_sha256=sha(archive),
        human_manifest_sha256=cfg['critic_input_sha256'],source_files_sha256={n:hashlib.sha256(s.encode()).hexdigest() for n,s in sources.items()},
        validate_embedded_sources=True,result_prefix='gga-guarded-ppo-results/',ppo_enabled=True,initial_policy=selection['policy'],
        required_datasets=meta['dataset_sources'],prepared_only=True,execution_mode='all_game_rounds',startup_worker='guarded_outcome_cycle.py',
        control_evaluation_pending=allow_pending))
    dump(OUT/'selection.json',selection)
    print('SIGNAL_PPO_PREPARED',json.dumps({'policy':selection['policy'],'archive_bytes':archive.stat().st_size,
        'control_evaluation_pending':allow_pending,'allocation':allocation['extra_episodes_per_game']},ensure_ascii=False))


if __name__=='__main__':prepare(allow_pending='--allow-pending' in sys.argv)
