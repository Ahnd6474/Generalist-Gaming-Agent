"""Continue policy230601 for two rounds, then one round on the other account."""
import argparse,copy,hashlib,json,re,shutil,zipfile
from human_play.paths import ROOT,configure_runtime
configure_runtime()
from scripts.prepare_critic_ppo import dump,sha
from scripts.notebook_source_archive import embedded_sources,pack

SOURCE=ROOT/'.tools/verified-credit-ppo-v1'
FIRST=ROOT/'.tools/credit-long-ppo-v1'
SECOND=ROOT/'.tools/credit-long-ppo-v2'
OLD=[9935001,9935002,9935003]
NEW=[9935101,9935102,9935103]


def prepare(part=1):
    if part not in (1,2):raise ValueError('two explicit continuation parts')
    out,prior,profile,rounds,versions,budget=(FIRST,SOURCE,'hyeonsoo15',2,[230602,230603],25200) if part==1 else (SECOND,FIRST,'flowkite',1,[230604],17100)
    if (out/'launch-intent.json').exists():raise ValueError('submitted package is immutable')
    old=json.loads((prior/'deployment.json').read_text());state=json.loads((prior/'output/sequential-state.json').read_text())
    retrieval=json.loads((prior/'retrieval.json').read_text())
    expected=230601 if part==1 else 230603
    if state['status']!='complete' or state['identity']['policy']!=expected or retrieval['download_errors']:
        raise ValueError('complete verified source checkpoint required')
    checkpoint=prior/'output'/state['checkpoint'];cert=json.loads((checkpoint/'checkpoint.json').read_text())
    for name,want in cert['files_sha256'].items():
        if sha(checkpoint/name)!=want:raise ValueError('source checkpoint hash differs: '+name)
    import torch
    learner=torch.load(checkpoint/'learner.pt',map_location='cpu',weights_only=True)
    critic=torch.load(checkpoint/'critic.pt',map_location='cpu',weights_only=True)
    if learner['version']!=expected or not learner['optimizer']['state']:raise ValueError('missing warm optimizer')
    cfg=copy.deepcopy(old['config'])
    for key in ['continuation_manifest_sha256','sequential_resume_root','sequential_contract','sequential_eval_cases',
                'initial_level_replay_state','signal_quality_state','cost_multipliers','potential_version']:
        cfg.pop(key,None)
    progress=json.loads((checkpoint/'progress.json').read_text())['progress']
    cfg.update(selected_policy=expected,initial_trainable_sha256=state['identity']['weights_sha256'],
        training_rounds=rounds,output_policy_versions=versions,max_seconds=budget,
        resume_optimizer=True,restore_initial_critic=True,reuse_prior_baseline=True,
        allow_partial_baseline_reuse=part==1,sequential_source_actor_steps=progress['actor_optimizer_steps'],
        initial_cost_multipliers=state['cost_multipliers'],train_seed=10281000+(part-1)*100000,
        sampling_seed=10291000+(part-1)*100000,eval_seeds=OLD+NEW,repair_eval_seeds=OLD+NEW,
        evaluation_seed_groups=[{'name':'existing','seeds':OLD,'sampling_seed':9937000},
                                {'name':'new','seeds':NEW,'sampling_seed':9938000}],
        retrieve_round_checkpoints=True)
    cfg['success_collection'].update(seed=10301000+(part-1)*100000,sampling_seed=10311000+(part-1)*100000)
    # Keep the last experiment's98-case allocation and all failures. No success admission gate.
    assert 74+sum(cfg['success_collection']['extra_episodes_per_game'].values())==98
    assert cfg['episodes_per_game']==2 and cfg['require_all_game_gradients'] and len(cfg['train_games'])==37
    bank=copy.deepcopy(state['level_replay_state'])
    for levels in bank['games'].values():
        for seed,row in levels.items():
            if int(seed) in cfg['eval_seeds']:raise ValueError('new holdout was previously trained')
            row['last_round']-=state['round']  # Preserve relative staleness in the new local sequence.
    from level_replay import plan
    from synchronous_ppo import all_game_cases
    from sequential_ppo_cycle import evaluation_cases
    cases=evaluation_cases(cfg)
    for r in range(rounds):
        planned=plan(all_game_cases(cfg,r),cfg,bank,r)
        if len(planned)!=98 or {c['game'] for c in planned}!=set(cfg['train_games']):raise ValueError('incomplete round')
        if any(c['seed'] in cfg['eval_seeds'] for c in planned):raise ValueError('holdout leak')
    baseline=state['evaluation']
    if len(baseline)!=(12 if part==1 else 24):raise ValueError('wrong prior evaluation size')
    if [(r['game'],r['seed']) for r in baseline]!=[(c['game'],c['seed']) for c in cases[:len(baseline)]]:
        raise ValueError('evaluation ordering changed')
    for row,case in zip(baseline,cases):row['eval_group']=case['eval_group']
    stage=out/'input';stage.mkdir(parents=True,exist_ok=True)
    shutil.copytree(checkpoint,stage/'checkpoint',dirs_exist_ok=True)
    dump(stage/'baseline-prefix.json',baseline);cfg['baseline_prefix_sha256']=sha(stage/'baseline-prefix.json')
    dump(stage/'signal-state.json',state['signal_quality_state']);cfg['signal_state_sha256']=sha(stage/'signal-state.json')
    dump(stage/'replay-state.json',bank);cfg['initial_replay_state_sha256']=sha(stage/'replay-state.json')
    dump(stage/'level-replay-initial.json',cfg['level_replay'])
    if cfg.get('noise_allocation_sha256'):
        shutil.copyfile(prior/'input/noise-allocation.json',stage/'noise-allocation.json')
        if sha(stage/'noise-allocation.json')!=cfg['noise_allocation_sha256']:raise ValueError('inherited allocation changed')
    provenance={'source_kernel':json.loads((prior/'run-upload.json').read_text())['kernel'],'source_policy':expected,'source_rounds':state['round'],
        'source_identity':state['identity'],'source_optimizer_steps':progress['actor_optimizer_steps'],
        'optimizer_entries':len(learner['optimizer']['state']),'inherited_critic_version':critic['version'],
        'signal_version':state['signal_quality_state']['version'],'signal_history_rows':len(state['signal_quality_state'].get('history',[])),
        'replay_levels':sum(len(v) for v in bank['games'].values()),'baseline_reused':len(baseline),
        'checkpoint_verified_files':len(cert['files_sha256']),'requested_total_additional_rounds':3,'part':part,
        'original_policy':230601,'account_handoff_preserves_optimizer_critic_duals_replay_signal':True}
    dump(stage/'collection-provenance.json',provenance)
    manifest={'schema':'gga-critic-ppo-input-v1','policy':expected,'policy_digest':state['identity']['weights_sha256'],
        'files_sha256':{p.relative_to(stage).as_posix():sha(p) for p in stage.rglob('*') if p.is_file() and p.name!='critic-input-manifest.json'}}
    dump(stage/'critic-input-manifest.json',manifest);cfg['critic_input_sha256']=sha(stage/'critic-input-manifest.json')
    upload=out/'upload';upload.mkdir(parents=True,exist_ok=True);archive=upload/'critic-ppo-input.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for p in stage.rglob('*'):
            if p.is_file():z.write(p,p.relative_to(stage).as_posix())
    dataset=f'{profile}/gga-credit-long-ppo-v{part}';kernel=f'{profile}/gga-credit-long-ppo-part{part}'
    title=f'GGA Credit Long PPO Part{part}'
    dump(upload/'dataset-metadata.json',{'id':dataset,'title':title,'licenses':[{'name':'other'}],
        'description':'Private exact continuation checkpoint, warm optimizer/critic, replay bank, frozen signal statistics and paired holdout panel.'})
    nb=json.loads((prior/'deploy'/old['notebook_name']).read_text());sources=embedded_sources(nb)
    for name in ['sequential_ppo_cycle.py','synchronous_ppo.py','guarded_outcome_cycle.py']:
        sources[name]=(ROOT/'kaggle'/name).read_text(encoding='utf8')
    for cell in nb['cells']:
        code=''.join(cell.get('source',[]));cid=cell.get('id')
        if code.startswith('SOURCES = '):
            tail=code[code.index('for name,content in SOURCES.items():'):]
            cell['source']=('SOURCES = '+repr(sources)+'\n'+tail).splitlines(keepends=True)
        elif cid=='branch-sft-setup-1':
            cell['source']=re.sub(r'MAX_SECONDS = \d+','MAX_SECONDS = '+str(budget),code).splitlines(keepends=True)
        elif cid=='branch-sft-config':
            tail=code[code.index('from multigame_data import unpack'):];tail=tail[:tail.index('print("CALL_PPO_INPUT_READY"')]
            cell['source']=('CFG='+repr(cfg)+'\nARCHIVE_SHA='+repr(sha(archive))+'\n'+tail+
                'print("CALL_PPO_INPUT_READY",'+repr({'policy':expected,'cases':98,'rounds':rounds,'part':part,
                    'old_plus_new_eval_cases':24,'warm_optimizer':True,'all37_games_per_step':True})+',flush=True)\n').splitlines(keepends=True)
        if cell['cell_type']=='code':compile(''.join(cell['source']),cid or 'cell','exec');cell.update(outputs=[],execution_count=None)
    nb['cells'][0]['source']=[f'# Policy230601 continuation: part{part}\n',
        f'{rounds} synchronous98-episode rounds, all37games per optimizer step. Warm optimizer, quality-gated critic, '
        'cost multipliers, signal history and seed replay preserved. Same4games, existing3 and new3 holdout seeds. '
        'Read/Memory local credit and PPO-Clip retained; no autonomous game controller or reference KL penalty.\n']
    name='credit_long_ppo.ipynb';dump(out/'deploy'/name,pack(nb));shutil.copyfile(out/'deploy'/name,ROOT/'kaggle'/name)
    meta=json.loads((prior/'deploy/kernel-metadata.json').read_text());meta.update(id=kernel,title=title,code_file=name,
        dataset_sources=[f'{profile}/gga-ui-expansion-training-v1',f'{profile}/gga-ui-expansion-dependencies-v1',dataset],kernel_sources=[])
    dump(out/'deploy/kernel-metadata.json',meta)
    for name,source in sources.items():
        p=out/'isolated-controller'/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(source,encoding='utf8',newline='\n')
    dump(out/'startup-config.json',{**cfg,'runtime':str(ROOT/'.tools/ui-expansion-training-v1/game-runtime'),
        'critic_input':str(stage),'initial_checkpoint':str(stage/'checkpoint'),'retention_data':str(ROOT/'.tools/ui-expansion-training-v1/data')})
    dump(out/'deployment.json',dict(kernel=kernel,dataset=dataset,notebook_name='credit_long_ppo.ipynb',config=cfg,profile=profile,
        notebook_sha256=sha(out/'deploy/credit_long_ppo.ipynb'),upload_directory=str(upload),human_archive_path=str(archive),
        human_archive_sha256=sha(archive),human_manifest_sha256=cfg['critic_input_sha256'],
        source_files_sha256={n:hashlib.sha256(s.encode()).hexdigest() for n,s in sources.items()},validate_embedded_sources=True,
        result_prefix='gga-guarded-ppo-results/',ppo_enabled=True,initial_policy=expected,required_datasets=meta['dataset_sources'],
        prepared_only=True,resume_policy=expected,execution_mode='all_game_rounds',startup_worker='guarded_outcome_cycle.py'))
    dump(out/'transfer-audit.json',provenance)
    print('CREDIT_LONG_PREPARED',json.dumps(provenance),flush=True)
    return out


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--part',type=int,default=1);args=parser.parse_args();prepare(args.part)
