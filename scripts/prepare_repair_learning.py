"""Freeze the authorized two-round repaired SFT/MSE/PPO Kaggle experiment."""
import copy
import hashlib
import json
from pathlib import Path
import shutil
import sys
import zipfile

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.notebook_source_archive import embedded_sources,pack
from scripts.prepare_critic_ppo import sha,dump
OUT=ROOT/'.tools/repair-learning-v1'

def prepare():
    if (OUT/'launch-intent.json').exists():raise ValueError('submitted experiment is immutable')
    prior=ROOT/'.tools/sequential-ppo-dannyahn-v7'
    d=json.loads((prior/'deployment.json').read_text());cfg=copy.deepcopy(d['config'])
    stage=OUT/'input';stage.mkdir(parents=True,exist_ok=True)
    sources={1215:ROOT/'.tools/sequential-ppo-dannyahn-v4/input/checkpoint',
             1227:prior/'output/checkpoints/final'}
    for number,path in sources.items():
        dest=stage/('checkpoint' if number==1215 else 'policy1227')
        shutil.copytree(path,dest,dirs_exist_ok=True)
    shutil.copytree(ROOT/'.tools/realtime-repair-resume-v2/input/motion-data',stage/'motion-data',dirs_exist_ok=True)
    initial=json.loads((stage/'checkpoint/policy.json').read_text())
    for name in ['sequential_resume_manifest_sha256','resume_checkpoint','sequential_resume_root','carried_best_checkpoint']:
        cfg.pop(name,None)
    cfg.update(repair_learning_cycle=True,learned_pointer_tool=True,selected_policy=1215,
        initial_trainable_sha256=initial['trainable_sha256'],training_rounds=2,episodes_per_game=2,
        sequential_source_actor_steps=0,train_seed=9611001,sampling_seed=9613001,
        sequential_eval_seed=9515001,sequential_eval_sampling_seed=9517000,
        repair_eval_seeds=[9515001,9515002,9515003],eval_seeds=[9515001,9515002,9515003],
        eval_sampling_seed=9517000,sequential_resume_root=None,max_seconds=39600,
        max_update_calls_per_episode=None,main_update_steps=None,ppo_epochs=2,
        rehearsal_rows=111,rehearsal_per_game=3,rehearsal_coefficient=.05,
        retention_sft_per_game=6,retention_validation_per_game=2,repair_sft_lr=2e-6,repair_sft_epochs=2,
        repair_collection_seconds=7200,repair_collection_passes=3,repair_collection_seed=9411001,
        repair_min_rows=48,repair_min_roots=2,repair_min_tool_chains=2,
        repair_collection_games=['general_tower_v2','general_target_v1','general_memory_v1',
            'asteroid_capitalist','diverse_catch_falling_v1','external_2048_v2','diverse_whack_a_mole_v1'],
        validation_demonstration_seconds=60,demonstration_min_gain=.005,
        motion_epochs=60,motion_train_limit=4096,motion_warm_start=True)
    cfg['reward_repair']={'version':'bounded-start-and-stagnation-v1','start_bonus':.005,'failure_penalty':.025,
        'menu_cost_per_second':.0002,'menu_cost_cap':.01,'menu_grace_seconds':8.,
        'stagnation_penalty':.001,'stagnation_cap':.015,'repeat_threshold':4,'visible_change_max':.003}
    cfg['repair_branch']={'candidates':4,'policy_draws':3,'suffix_repeats':2,'nodes_per_episode':1,
        'train_seconds':60,'step_frames':4,'call_frames':24,'horizon_steps':400,'horizon_seconds':20,
        'min_margin':.0001,'cost_cap':0.,'discount_per_second':1.,'cycles':1,
        'failure_sampling':True,'inference_only_suffix':True}
    cfg['repair_collection_optimization']={'training_clock_rate':1,'save_controller_observations':False,
        'continuation':'policy','candidate_mode':'model-diverse','candidates':4,'candidate_plan':'compact-diverse',
        'candidate_retry_budget':6,'candidate_max_tokens':192,'exclude_information_free_queries':True,
        'tool_curriculum':True,'paired_screening':True,'abort_invalid_baseline':True,
        'harvest_positive_suffixes':True,'positive_suffix_gain':.005}
    manifest={'schema':'gga-critic-ppo-input-v1','policy':1215,'policy_digest':initial['trainable_sha256'],
        'files_sha256':{p.relative_to(stage).as_posix():sha(p) for p in stage.rglob('*')
                        if p.is_file() and p.name!='critic-input-manifest.json'}}
    dump(stage/'critic-input-manifest.json',manifest);cfg['critic_input_sha256']=sha(stage/'critic-input-manifest.json')
    dataset='dannyahn/gga-repair-learning-input-v1';kernel='dannyahn/gga-repair-sft-mse-ppo'
    upload=OUT/'upload';upload.mkdir(exist_ok=True);archive=upload/'critic-ppo-input.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for p in stage.rglob('*'):
            if p.is_file():z.write(p,p.relative_to(stage).as_posix())
    dump(upload/'dataset-metadata.json',{'id':dataset,'title':'GGA Repair Learning Input V1',
        'licenses':[{'name':'other'}],'description':'Private verified1215/1227 checkpoints and disjoint native Target coordinate labels. No new game download.'})
    nb=json.loads((prior/'deploy'/d['notebook_name']).read_text());embedded=embedded_sources(nb)
    # Keep proven embedded dependencies; explicitly replace changed modules and
    # add local dependency modules that this new orchestrator needs.
    changed=['repair_rewards.py','learned_pointer_tool.py','repair_learning_data.py','repair_learning_cycle.py',
        'call_advantage.py','critic_gameplay.py','critic_ppo_cycle.py','sequential_ppo_cycle.py',
        'branch_timing.py','branch_rollout.py','model_candidates.py','tool_curriculum.py',
        'model_demonstrations.py','policy_continuation.py','grounded_collection.py','target_motion_mse.py']
    for p in (ROOT/'kaggle').glob('*.py'):
        if p.name not in embedded or p.name in changed:embedded[p.name]=p.read_text(encoding='utf-8')
    cell=next(c for c in nb['cells'] if ''.join(c.get('source',[])).startswith('SOURCES = '))
    tail=''.join(cell['source']);tail=tail[tail.index('for name,content in SOURCES.items():'):]
    cell['source']=('SOURCES = '+repr(embedded)+'\n'+tail).splitlines(keepends=True)
    for cell in nb['cells']:
        if cell.get('id')=='branch-sft-setup-1':
            code=''.join(cell['source']).replace("/kaggle/working/gga-sequential-ppo-results","/kaggle/working/gga-repair-learning-results")
            code=code.replace('TRAINING_ROUNDS = 12','TRAINING_ROUNDS = 2').replace('EPISODES_PER_GAME = 1','EPISODES_PER_GAME = 2')
            cell['source']=code.splitlines(keepends=True)
        if cell.get('id')=='branch-sft-config':
            cell['source']=('note_startup_phase("repair-config")\nCFG='+repr(cfg)+'\nARCHIVE_SHA='+repr(sha(archive))+'''
from multigame_data import unpack
from pipeline_common import sha,dump
markers=[p for p in INPUT_ROOT.rglob('critic-input-manifest.json') if sha(p)==CFG['critic_input_sha256']]
if not markers:
    archives=[p for p in INPUT_ROOT.rglob('critic-ppo-input.zip') if sha(p)==ARCHIVE_SHA]
    assert len(archives)==1,'Attach pinned repair learning Input'
    unpacked=unpack(archives[0],WORK/'repair-input')
    markers=[p for p in unpacked.rglob('critic-input-manifest.json') if sha(p)==CFG['critic_input_sha256']]
assert len(markers)==1,'Unique repaired experiment input required'
CRITIC_INPUT=markers[0].parent
CFG.update(model=str(Path(MODEL_DIR).resolve()),runtime=str(RUNTIME),input_root=str(DEPENDENCY_ROOT),
    initial_checkpoint=str(CRITIC_INPUT/'checkpoint'),initialization='checkpoint',
    model_revision='kaggle:qwen-lm/qwen-3-vl/Transformers/4b-thinking/1',
    critic_input=str(CRITIC_INPUT),retention_data=str(BUNDLE_ROOT/'data'),outcome_input=str(CRITIC_INPUT),
    deadline_unix=SESSION_START+MAX_SECONDS,session_deadline_unix=SESSION_START+MAX_SECONDS)
CONFIG=CONTROL/'critic-ppo.json';CONFIG.write_text(json.dumps(CFG,indent=2))
RESUME_CHECKPOINT=None
print('REPAIR_READY',{'candidate_policies':[1215,1227],'games':37,'episodes_per_game':2,'rounds':2,
    'eval_games':EVALUATION_GAMES,'paired_seeds':CFG['repair_eval_seeds']},flush=True)
note_startup_phase('repair-config:complete')
''').splitlines(keepends=True)
        if cell.get('id')=='branch-sft-smoke':
            cell['source']=["note_startup_phase('repair-startup-check')\n",
                "subprocess.run([sys.executable,str(CONTROL/'critic_ppo_cycle.py'),'--config',str(CONFIG),'--out',str(WORK/'critic-startup-check'),'--startup-check'],check=True)\n",
                "subprocess.run([sys.executable,str(CONTROL/'repair_learning_cycle.py'),'--config',str(CONFIG),'--out',str(WORK/'repair-startup-check'),'--startup-check'],check=True)\n"]
        if cell.get('id')=='branch-sft-run':
            code=''.join(cell['source']).replace('critic_ppo_cycle.py','repair_learning_cycle.py')
            cell['source']=code.splitlines(keepends=True)
        if cell['cell_type']=='code':
            compile(''.join(cell['source']),cell.get('id','cell'),'exec');cell.update(outputs=[],execution_count=None)
    nb['cells'][0]['source']=['# Paired model selection → correction/tool SFT + native-coordinate MSE → two all-game PPO rounds\n',
        'Internet OFF / RTX Pro6000 / 37×2 episodes per round / two rounds / four games×three identical seeds. '
        'All physical action choices remain model-owned; learned point prediction is an explicit read-only tool.\n']
    nb=pack(nb);name='repair_learning_pipeline.ipynb';dump(OUT/'deploy'/name,nb);shutil.copyfile(OUT/'deploy'/name,ROOT/'kaggle'/name)
    metadata=json.loads((prior/'deploy/kernel-metadata.json').read_text());metadata.update(id=kernel,
        title='GGA Repair SFT MSE PPO',code_file=name,dataset_sources=[
            'dannyahn/gga-ui-expansion-training-v1','dannyahn/gga-sequential-dependencies-v1',dataset])
    dump(OUT/'deploy/kernel-metadata.json',metadata)
    for n,s in embedded.items():
        target=OUT/'isolated-controller'/n;target.parent.mkdir(parents=True,exist_ok=True);target.write_text(s,encoding='utf-8',newline='\n')
    local=json.loads((prior/'startup-config.json').read_text());local.update(cfg)
    local.update(runtime=str(ROOT/'.tools/ui-expansion-training-v1/game-runtime'),critic_input=str(stage),
        initial_checkpoint=str(stage/'checkpoint'),retention_data=str(ROOT/'.tools/ui-expansion-training-v1/data'))
    dump(OUT/'startup-config.json',local)
    deploy={'kernel':kernel,'dataset':dataset,'notebook_name':name,'config':cfg,'profile':'dannyahn',
        'notebook_sha256':sha(OUT/'deploy'/name),'upload_directory':str(upload),'human_archive_path':str(archive),
        'human_archive_sha256':sha(archive),'human_manifest_sha256':cfg['critic_input_sha256'],
        'source_files_sha256':{n:hashlib.sha256(s.encode()).hexdigest() for n,s in embedded.items()},
        'validate_embedded_sources':True,'changed_training_files':changed,'result_prefix':'gga-repair-learning-results/',
        'ppo_enabled':True,'initial_policy':1215,'candidate_policies':[1215,1227],
        'required_datasets':metadata['dataset_sources'],'prepared_only':True}
    dump(OUT/'deployment.json',deploy)
    print('REPAIR_EXPERIMENT_PREPARED',archive.stat().st_size,'bytes',len(embedded),'modules')

if __name__=='__main__':prepare()
