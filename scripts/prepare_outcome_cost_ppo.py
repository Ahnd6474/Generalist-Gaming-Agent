"""Freeze policy200420, PBRS and seed replay into an offline all-game PPO run."""
import copy,hashlib,json,shutil,sys,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.prepare_critic_ppo import sha,dump
from scripts.notebook_source_archive import pack
OUT=ROOT/'.tools/outcome-cost-ppo-v1'
REPAIR=False


def prepare():
    if (OUT/'launch-intent.json').exists():raise ValueError('submitted bundle is immutable')
    prior=ROOT/'.tools/chain-replay-repair-v2';d=json.loads((prior/'deployment.json').read_text())
    cfg=copy.deepcopy(d['config']);stage=OUT/'input';stage.mkdir(parents=True,exist_ok=True)
    shutil.copytree(prior/'output/checkpoints/chain-final',stage/'checkpoint',dirs_exist_ok=True)
    source=json.loads((stage/'checkpoint/policy.json').read_text())
    for k in list(cfg):
        if k.startswith(('repair_','chain_','reuse_','sft_','collection_','suffix_')) or k in {'reward_repair','resume_checkpoint','sequential_resume_root','carried_best_checkpoint','branch','dataset','human_manifest_sha256','outcome_input_manifest_sha256'}:cfg.pop(k,None)
    cfg.update(training_stage='ppo',ppo_enabled=True,selected_policy=200420,initial_policy=200420,
        initial_trainable_sha256=source['trainable_sha256'],repair_learning_cycle=False,rehearsal_rows=0,
        train_seed=9911000,sampling_seed=9913001,sequential_eval_seed=9935001,
        sequential_eval_sampling_seed=9937000,repair_eval_seeds=[9935001,9935002,9935003],
        eval_seeds=[9935001,9935002,9935003],eval_sampling_seed=9937000,
        max_seconds=39600,training_rounds=2,episodes_per_game=2,execution_mode='all_game_rounds',
        ppo_epochs=2,effective_batches_per_epoch=4,require_all_game_gradients=True,
        advantage_mode='task-cost-state-value-v1',cost_multiplier=.2,initial_cost_multiplier=.2,potential_version=0,
        outcome_cost_reward=dict(version='task-cost-state-value-v1',repeat_cost=.001,query_cost=.001,
            restart_cost=.005,cost_cap=.03,cost_budget=.01,start_bonus=.005,start_failure=.02,
            repeat_threshold=3,potential_alpha=.1,dual_lr=1.,dual_max=2.),
        level_replay=dict(version='per-game-value-error-staleness-v1',fresh_probability=.2,staleness_mix=.2,initial_levels={g:[] for g in cfg['train_games']}))
    if REPAIR:
        old=ROOT/'.tools/outcome-cost-ppo-v1/output'
        state=json.loads((old/'sequential-state.json').read_text())
        if state['round'] or state['optimizer_steps'] or state['identity']['weights_sha256']!=source['trainable_sha256']:
            raise ValueError('baseline may only be reused for the unchanged policy200420')
        cert=json.loads((old/'checkpoints/initial/checkpoint.json').read_text())
        for name,digest in cert['files_sha256'].items():
            if sha(old/'checkpoints/initial'/name)!=digest:raise ValueError('recovered checkpoint mismatch: '+name)
        baseline=state['baseline'];expected=[('general_target_v1',s) for s in cfg['repair_eval_seeds']]
        if [(r['game'],r['seed']) for r in baseline]!=expected or any(r['policy_version']!=200420 or r['status']!='complete' for r in baseline):
            raise ValueError('Target baseline prefix differs')
        dump(stage/'baseline-prefix.json',baseline)
        cfg.update(allow_partial_baseline_reuse=True,baseline_prefix_sha256=sha(stage/'baseline-prefix.json'))
    rows=[json.loads(s) for s in (ROOT/'.tools/ui-expansion-training-v1/data/train.jsonl').read_text().splitlines()]
    for g in cfg['train_games']:
        cfg['level_replay']['initial_levels'][g]=sorted({r['seed'] for r in rows if r['game']==g and r['split']=='train' and type(r.get('seed')) is int and r['seed'] not in cfg['eval_seeds']})
    dump(stage/'level-replay-initial.json',cfg['level_replay'])
    manifest=dict(schema='gga-critic-ppo-input-v1',policy=200420,policy_digest=source['trainable_sha256'],
        files_sha256={p.relative_to(stage).as_posix():sha(p) for p in stage.rglob('*') if p.is_file() and p.name!='critic-input-manifest.json'})
    dump(stage/'critic-input-manifest.json',manifest);cfg['critic_input_sha256']=sha(stage/'critic-input-manifest.json')
    dataset='hyeonsoo15/gga-outcome-cost-policy200420-'+('v2' if REPAIR else 'v1');kernel='hyeonsoo15/gga-outcome-cost-all-game-ppo'
    upload=OUT/'upload';upload.mkdir(exist_ok=True);archive=upload/'critic-ppo-input.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for p in stage.rglob('*'):
            if p.is_file():z.write(p,p.relative_to(stage).as_posix())
    dump(upload/'dataset-metadata.json',dict(id=dataset,title='GGA Outcome Cost Policy200420 V1',licenses=[dict(name='other')],
        description='Private verified policy200420 and training seed bank. Fresh on-policy PPO; no new game download.'))
    nb=json.loads((prior/'deploy'/d['notebook_name']).read_text())
    sources={p.name:p.read_text(encoding='utf-8') for p in (ROOT/'kaggle').glob('*.py')}
    for cell in nb['cells']:
        code=''.join(cell.get('source',[]));cid=cell.get('id')
        if code.startswith('SOURCES = '):
            tail=code[code.index('for name,content in SOURCES.items():'):]
            cell['source']=('SOURCES = '+repr(sources)+'\n'+tail).splitlines(keepends=True)
        elif cid=='branch-sft-setup-1':
            import re
            code=code.replace('/kaggle/working/gga-chain-repair-results','/kaggle/working/gga-outcome-ppo-results')
            code=re.sub(r'^MAX_SECONDS\s*=.*$', 'MAX_SECONDS = 39600',code,flags=re.M)
            cell['source']=code.splitlines(keepends=True)
        elif cid=='branch-sft-config':
            code='CFG='+repr(cfg)+'\nARCHIVE_SHA='+repr(sha(archive))+'''
from multigame_data import unpack
from pipeline_common import sha,dump
markers=[p for p in INPUT_ROOT.rglob('critic-input-manifest.json') if sha(p)==CFG['critic_input_sha256']]
if not markers:
    archives=[p for p in INPUT_ROOT.rglob('critic-ppo-input.zip') if sha(p)==ARCHIVE_SHA]
    assert len(archives)==1,'Attach pinned outcome PPO Input'
    unpacked=unpack(archives[0],WORK/'outcome-input')
    markers=[p for p in unpacked.rglob('critic-input-manifest.json') if sha(p)==CFG['critic_input_sha256']]
assert len(markers)==1,'Unique pinned Input required'
CRITIC_INPUT=markers[0].parent
CFG.update(model=str(Path(MODEL_DIR).resolve()),runtime=str(RUNTIME),input_root=str(DEPENDENCY_ROOT),
    initial_checkpoint=str(CRITIC_INPUT/'checkpoint'),initialization='checkpoint',
    critic_input=str(CRITIC_INPUT),retention_data=str(BUNDLE_ROOT/'data'),
    deadline_unix=SESSION_START+MAX_SECONDS,session_deadline_unix=SESSION_START+MAX_SECONDS)
assert json.loads((CRITIC_INPUT/'level-replay-initial.json').read_text())==CFG['level_replay']
CONFIG=CONTROL/'outcome-ppo.json';CONFIG.write_text(json.dumps(CFG,indent=2))
RESUME_CHECKPOINT=None
print('CALL_PPO_INPUT_READY',{'policy':200420,'games':37,'episodes_per_round':74,'rounds':2,
    'potential_alpha':.1,'replay':'fresh on-policy seed replay','PPO_control':'clip'},flush=True)
'''
            cell['source']=code.splitlines(keepends=True)
        elif cid=='branch-sft-smoke':
            cell['source']=["subprocess.run([sys.executable,str(CONTROL/'outcome_cost_cycle.py'),'--config',str(CONFIG),'--out',str(WORK/'outcome-startup-check'),'--startup-check'],check=True)\n"]
        elif cid=='branch-sft-run':
            code=code.replace('chain_sft_cycle.py','outcome_cost_cycle.py').replace('NOVEL_SKILL_SFT_START','CALL_PPO_START').replace('new-skill SFT failed','outcome PPO failed')
            cell['source']=code.splitlines(keepends=True)
        elif cell['cell_type']=='markdown':
            cell['source']=['37-game on-policy PPO-Clip / PBRS + seed replay + bounded verified waste costs.\n']
        if cell['cell_type']=='code':
            compile(''.join(cell['source']),cid or 'cell','exec');cell.update(outputs=[],execution_count=None)
    nb['cells'][0]['source']=['# Policy200420: all-game PPO, potential shaping and level replay\n',
        '37×2 fresh rollouts per round; two rounds; 37 games in each optimizer step. First round warms up the potential predictor. '
        'Tower fixed1x; no autonomous game controllers. Four games×three fixed seeds before/after. Internet OFF, RTX PRO6000,11h.\n']
    name='outcome_cost_ppo.ipynb';nb=pack(nb);dump(OUT/'deploy'/name,nb);shutil.copyfile(OUT/'deploy'/name,ROOT/'kaggle'/name)
    metadata=json.loads((prior/'deploy/kernel-metadata.json').read_text());metadata.update(id=kernel,title='GGA Outcome Cost All Game PPO',code_file=name,
        dataset_sources=['hyeonsoo15/gga-ui-expansion-training-v1','hyeonsoo15/gga-ui-expansion-dependencies-v1',dataset])
    dump(OUT/'deploy/kernel-metadata.json',metadata)
    for n,s in sources.items():
        p=OUT/'isolated-controller'/n;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(s,encoding='utf-8',newline='\n')
    local=copy.deepcopy(cfg)
    local.update(runtime=str(ROOT/'.tools/ui-expansion-training-v1/game-runtime'),critic_input=str(stage),
        initial_checkpoint=str(stage/'checkpoint'),retention_data=str(ROOT/'.tools/ui-expansion-training-v1/data'))
    dump(OUT/'startup-config.json',local)
    deploy=dict(kernel=kernel,dataset=dataset,notebook_name=name,config=cfg,profile='hyeonsoo15',
        notebook_sha256=sha(OUT/'deploy'/name),upload_directory=str(upload),human_archive_path=str(archive),
        human_archive_sha256=sha(archive),human_manifest_sha256=cfg['critic_input_sha256'],
        source_files_sha256={n:hashlib.sha256(s.encode()).hexdigest() for n,s in sources.items()},
        validate_embedded_sources=True,result_prefix='gga-outcome-ppo-results/',ppo_enabled=True,initial_policy=200420,
        required_datasets=metadata['dataset_sources'],prepared_only=True,execution_mode='all_game_rounds',startup_worker='outcome_cost_cycle.py')
    if REPAIR:deploy.update(expected_prior_version=1,expected_version=2,reused_baseline_cases=3,
        recovered_initial_checkpoint_files=len(cert['files_sha256']),repair='compose pinned Tower/delta hooks before serving')
    dump(OUT/'deployment.json',deploy)
    print('OUTCOME_PPO_PREPARED',dict(archive_bytes=archive.stat().st_size,notebook_bytes=(OUT/'deploy'/name).stat().st_size,
        modules=len(sources),initial_replay_levels=sum(map(len,cfg['level_replay']['initial_levels'].values()))))


if __name__=='__main__':
    if '--revision2' in sys.argv:OUT=ROOT/'.tools/outcome-cost-ppo-v2';REPAIR=True
    prepare()
