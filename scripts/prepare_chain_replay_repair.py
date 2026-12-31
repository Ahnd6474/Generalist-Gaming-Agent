"""Freeze replay repair + reuse + short SFT, with no PPO and an API-only launch."""
import copy
import hashlib
import json
import shutil
import zipfile
from human_play.paths import ROOT
from scripts.prepare_critic_ppo import dump,sha
from scripts.notebook_source_archive import embedded_sources,pack

PRIOR=ROOT/'.tools/balanced-chain-sft-v1'
OUT=ROOT/'.tools/chain-replay-repair-v2'


def prepare():
    if (OUT/'launch-intent.json').exists():raise ValueError('submitted artifacts are immutable')
    proof=json.loads((OUT/'browser-replay-check.json').read_text())
    if not proof['passed']:raise ValueError('actual full-pixel repeated input replay required')
    old=json.loads((PRIOR/'deployment.json').read_text());cfg=copy.deepcopy(old['config'])
    stage=OUT/'input';stage.mkdir(exist_ok=True)
    shutil.copytree(PRIOR/'input',stage,dirs_exist_ok=True)
    reuse=stage/'reuse';reuse.mkdir(exist_ok=True)
    names=['correction-train.json','correction-validation.json','collection-reports.json','baseline.json','validation-baseline.json','training-clock-parity.json']
    for name in names:shutil.copyfile(PRIOR/'output'/name,reuse/name)
    for p in (PRIOR/'output/collection').glob('*/factual.json'):
        target=reuse/'collection'/p.parent.name/p.name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,target)
    # Only factuals are needed from the source. Keep full original comparisons
    # in the preserved prior output; avoid packaging them twice.
    files={p.relative_to(reuse).as_posix():sha(p) for p in reuse.rglob('*') if p.is_file() and p.name!='reuse-manifest.json'}
    dump(reuse/'reuse-manifest.json',{'schema':'gga-verified-collection-reuse-v2',
        'source_kernel':old['kernel']+'/1','policy_version':old['initial_policy'],
        'weights_sha256':old['config']['initial_trainable_sha256'],'files_sha256':files,
        'old_train_rows':36,'old_validation_rows':20,'old_validation_seeds_remain_held_out':True,
        'baseline_real_time_harness_unchanged':True,'new_raster_applies_only_to_fresh_training_factuals':True})
    cfg.update(max_seconds=5400,chain_sft_steps=120,collection_seconds=2100,sft_eval_reserve_seconds=2700,
        sampling_seed=9843001,reuse_suffix_sampling_seed=9843001,collection_seed=9861000,
        reuse_collection='INPUT/reuse',nodes_per_new_episode=1,repair_sft_lr=1e-6,
        collection_games=['general_tower_v2','general_memory_v1','general_target_v1','asteroid_capitalist'],
        collection_optimization={'training_clock_rate':1,'fast_clock_verified_games':[]},
        ppo_enabled=False)
    cfg['chain_branch'].update(boot_frames=12,lossless_capture=True,deterministic_raster=True,replay_prefix_attempts=4)
    cfg['branch']=copy.deepcopy(cfg['chain_branch'])
    dump(stage/'novel-input-manifest.json',{'schema':'gga-replay-repair-input-v2','source_policy':cfg['initial_policy'],
        'files_sha256':{p.relative_to(stage).as_posix():sha(p) for p in stage.rglob('*') if p.is_file() and p.name!='novel-input-manifest.json'}})
    upload=OUT/'upload';upload.mkdir(exist_ok=True);archive=upload/'novel-skill-input.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for p in stage.rglob('*'):
            if p.is_file():z.write(p,p.relative_to(stage).as_posix())
    dataset='dannyahn/gga-chain-replay-repair-input-v2';kernel='dannyahn/gga-chain-replay-repair-sft'
    dump(upload/'dataset-metadata.json',{'id':dataset,'title':'GGA Chain Replay Repair Input V2',
        'licenses':[{'name':'other'}],'description':'Preserved model-owned progress and held-out data; exact prefix guards and four-paired nonregression confirmation. PPO disabled.'})
    nb=json.loads((PRIOR/'deploy'/old['notebook_name']).read_text());sources=embedded_sources(nb)
    changed=['branch_timing.py','branch_rollout.py','grounded_collection.py','model_candidates.py','chain_sft_cycle.py',
        'replay_rendering.py','replay_verification.py','chain_repair_collection.py','chain_sft_data.py',
        'tower_environment.py','tower_wave_data.py','critic_gameplay.py','failure_sampling.py']
    for n in changed:sources[n]=(ROOT/'kaggle'/n).read_text(encoding='utf8')
    for c in nb['cells']:
        code=''.join(c.get('source',[]))
        if code.startswith('SOURCES = '):
            tail=code[code.index('for name,content in SOURCES.items():'):]
            c['source']=('SOURCES = '+repr(sources)+'\n'+tail).splitlines(keepends=True)
        elif c.get('id')=='branch-sft-config':
            tail=code[code.index('from multigame_data import unpack'):]
            tail=tail.replace('SESSION_START+13500','SESSION_START+5400')
            tail=tail.replace("model_progress=str(NEW_INPUT/'model-progress'),","model_progress=str(NEW_INPUT/'model-progress'),reuse_collection=str(NEW_INPUT/'reuse'),")
            c['source']=('note_startup_phase("replay-repair-config")\nCFG='+repr(cfg)+'\nARCHIVE_SHA='+repr(sha(archive))+'\nMARKER_SHA='+repr(sha(stage/'novel-input-manifest.json'))+'\n'+tail).splitlines(keepends=True)
        elif c.get('id')=='branch-sft-setup-1':
            code=code.replace('MAX_SECONDS = 13500','MAX_SECONDS = 5400').replace('gga-chain-sft-results','gga-chain-repair-results')
            code=code.replace("TRAINING_STAGE = 'ppo' # 전체 게임 순차 MC PPO","TRAINING_STAGE = 'sft' # PPO disabled; verified demonstrations and branch corrections")
            c['source']=code.splitlines(keepends=True)
        if c['cell_type']=='code':compile(''.join(c['source']),c.get('id','cell'),'exec');c.update(outputs=[],execution_count=None)
    nb['cells'][0]['source']=['# Replay repair and verified main-chain SFT\n',
        'PPO OFF. Reuse exact saved progress/validation/baseline; four model candidates with adaptive four-seed confirmation. Positive progress supervision is distinct from comparative correction.\n']
    nb=pack(nb);name='chain_replay_repair_sft.ipynb';dump(OUT/'deploy'/name,nb);shutil.copyfile(OUT/'deploy'/name,ROOT/'kaggle'/name)
    metadata=json.loads((PRIOR/'deploy/kernel-metadata.json').read_text());metadata.update(id=kernel,title='GGA Chain Replay Repair SFT',code_file=name,
        dataset_sources=['dannyahn/gga-ui-expansion-training-v1','dannyahn/gga-sequential-dependencies-v1',dataset]);dump(OUT/'deploy/kernel-metadata.json',metadata)
    for n,s in sources.items():
        p=OUT/'isolated-controller'/n;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(s,encoding='utf8',newline='\n')
    local=json.loads((PRIOR/'startup-config.json').read_text());local.update(cfg)
    local.update(initial_checkpoint=str(stage/'checkpoint'),critic_input=str(stage),novel_data=str(stage/'novel'),
        human_data=str(stage/'human'),retention_holdout=str(stage/'retention-holdout'),model_progress=str(stage/'model-progress'),reuse_collection=str(reuse))
    dump(OUT/'startup-config.json',local)
    dump(OUT/'deployment.json',{'kernel':kernel,'dataset':dataset,'notebook_name':name,'config':cfg,'profile':'dannyahn',
        'initial_policy':cfg['initial_policy'],'notebook_sha256':sha(OUT/'deploy'/name),'human_archive_path':str(archive),
        'human_archive_sha256':sha(archive),'upload_directory':str(upload),'ppo_enabled':False,'output_prefix':'gga-chain-repair-results/',
        'final_checkpoints':['chain-final'],'result_names':old['result_names']+['replay-render-verification.json','baseline-reuse.json'],
        'source_files_sha256':{n:hashlib.sha256(s.encode()).hexdigest() for n,s in sources.items()},
        'required_datasets':metadata['dataset_sources'],'prepared_only':True})
    print('REPLAY_REPAIR_PREPARED',cfg['initial_policy'],archive.stat().st_size,flush=True)


if __name__=='__main__':prepare()
