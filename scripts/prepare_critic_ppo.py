"""Build one immutable, offline policy1194 PPO-Clip experiment."""
import ast
import copy
import hashlib
import json
from pathlib import Path
import shutil
import sys
import zipfile

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
OUT=ROOT/'.tools/critic-ppo-v1'
KERNEL='flowkite/gga-critic-clip-ppo-policy1194'
DATASET='flowkite/gga-critic-clip-ppo-input-v1'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def dump(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')


def prepare():
    if (OUT/'launch-intent.json').exists():raise ValueError('never mutate a submitted experiment')
    prior=ROOT/'.tools/context-recovery-v3'
    d=json.loads((prior/'deployment.json').read_text());cfg=copy.deepcopy(d['config'])
    cfg.update(training_stage='ppo',ppo_enabled=True,max_seconds=17100,evaluation_reserve_seconds=4500,
        kl_beta=0,target_kl_stop=False,clip_ratio=.1,ppo_epochs=1,learning_rate=5e-7,
        reference_kind='base',reference_checkpoint=None,selected_policy=1194,
        initial_trainable_sha256='1bfb0e5925dc34d3d4d39ca89393034a93a826c6d862ea2afe77d10d4bad3f3e',
        train_seed=4401000,sampling_seed=4403000,sentinel_seed=4405001,sentinel_sampling_seed=4407000,
        sealed_seed=4409001,sealed_sampling_seed=4410000,games_per_buffer=4,
        train_seconds=60,train_seconds_by_game={'general_tower_v2':120,'general_maze_v1':120,'general_pong_v1':120},
        gamma_per_second=1.,critic_learning_rate=1e-4,critic_epochs=5,pilot_update_steps=4,main_update_steps=8,
        max_grad_norm=.5,minibatch_calls_per_rank=8,max_update_calls_per_episode=8,
        rehearsal_rows=4,rehearsal_coefficient=.05,branch_audit_every=5,branch_audit_seconds=240,
        sentinel_every=3,sentinel_games=['general_target_v1','general_memory_v1','general_tower_v2','asteroid_capitalist'])
    for key in ['reference71_sha256','target_kl','recovery_cases','recovery_input_sha256','evaluation_subset',
                'resume_completed_batches','resume_policy_version','resume_trainable_sha256']:
        cfg.pop(key,None)
    cfg['rollout']=copy.deepcopy(cfg['rollout'])
    cfg['rollout'].update(call_cost=0,token_cost=0,time_cost=0,invalid_cost=0)
    cfg['rollout']['startup_reward']={'wait_cost_per_second':0,'success_bonus':0,'failure_penalty':0}
    cfg['collection_optimization']={'training_clock_rate':1,'save_controller_observations':False,
        'continuation':'policy','candidate_mode':'model-diverse','exclude_information_free_queries':True}
    stage=OUT/'input';checkpoint=stage/'checkpoint'
    source=ROOT/'.tools/context-recovery-v1/input/checkpoint'
    for path in source.rglob('*'):
        if path.is_file():
            target=checkpoint/path.relative_to(source);target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,target)
    original=ROOT/'.tools/realtime-repair-resume-v2/output/after.json'
    baseline=json.loads(original.read_text())
    if len(baseline)!=38:raise ValueError('require saved38-game controls')
    dump(stage/'baseline.json',baseline)
    dump(stage/'provenance.json',{'policy':1194,'baseline_sha256':sha(original),
        'source_context_recovery':d['kernel']+'/3','source_sft':'flowkite/gga-realtime-repair-resume/1',
        'KL_instruction':'clipping primary; no fixed-reference penalty or target-KL stop',
        'critic_input':'pre-action public prefix, role, remaining time; native rewards never enter model prompt',
        'separate_seed_evaluation':'sealed-after-only is unpaired; saved38 controls predate context recovery'})
    manifest={'schema':'gga-critic-ppo-input-v1','policy':1194,'policy_digest':cfg['initial_trainable_sha256'],
        'files_sha256':{p.relative_to(stage).as_posix():sha(p) for p in stage.rglob('*') if p.is_file() and p.name!='critic-input-manifest.json'}}
    dump(stage/'critic-input-manifest.json',manifest);cfg['critic_input_sha256']=sha(stage/'critic-input-manifest.json')
    upload=OUT/'upload';upload.mkdir(exist_ok=True);archive=upload/'critic-ppo-input.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for p in stage.rglob('*'):
            if p.is_file():z.write(p,p.relative_to(stage).as_posix())
    with zipfile.ZipFile(archive) as z:
        if z.testzip():raise ValueError('input archive failed CRC')
    dump(upload/'dataset-metadata.json',{'id':DATASET,'title':'GGA Critic Clip PPO Policy1194 Input V1',
        'licenses':[{'name':'other'}],'description':'Private1194 adapter, frozen coordinate heads, saved38-game controls; PPO-Clip initialization.'})
    nb=json.loads((prior/'deploy'/d['notebook_name']).read_text())
    cell=next(c for c in nb['cells'] if ''.join(c.get('source',[])).startswith('SOURCES = '))
    text=''.join(cell['source']);sources=ast.literal_eval(text.splitlines()[0].split(' = ',1)[1])
    changed=['call_value.py','call_advantage.py','clipped_call_ppo.py','critic_gameplay.py','critic_ppo_cycle.py']
    for name in changed:sources[name]=(ROOT/'kaggle'/name).read_text(encoding='utf-8')
    cell['source']=('SOURCES = '+repr(sources)+'\n'+text.split('\n',1)[1]).splitlines(keepends=True)
    cell=next(c for c in nb['cells'] if c.get('id')=='branch-sft-config')
    cell['source']=('CFG='+repr(cfg)+'\nARCHIVE_SHA='+repr(sha(archive))+'''
from multigame_data import unpack
from pipeline_common import sha,dump
markers=[p for p in INPUT_ROOT.rglob('critic-input-manifest.json') if sha(p)==CFG['critic_input_sha256']]
if not markers:
    archives=[p for p in INPUT_ROOT.rglob('critic-ppo-input.zip') if sha(p)==ARCHIVE_SHA]
    assert len(archives)==1,'Attach private policy1194 critic PPO Input'
    unpacked=unpack(archives[0],WORK/'critic-input')
    markers=[p for p in unpacked.rglob('critic-input-manifest.json') if sha(p)==CFG['critic_input_sha256']]
assert len(markers)==1,'Unique pinned PPO Input required'
CRITIC_INPUT=markers[0].parent
CFG.update(model=str(Path(MODEL_DIR).resolve()),runtime=str(RUNTIME),input_root=str(DEPENDENCY_ROOT),
    initial_checkpoint=str(CRITIC_INPUT/'checkpoint'),initialization='checkpoint',
    model_revision='kaggle:qwen-lm/qwen-3-vl/Transformers/4b-thinking/1',
    critic_input=str(CRITIC_INPUT),retention_data=str(BUNDLE_ROOT/'data'),
    deadline_unix=SESSION_START+CFG['max_seconds'],session_deadline_unix=SESSION_START+CFG['max_seconds'],
    perception_manifest_sha256='f90a1d716be4275f5d97f4eda25ebf3bddb802e43ce6ca266f2cba3ba0015007')
CONFIG=CONTROL/'critic-ppo.json';CONFIG.write_text(json.dumps(CFG,indent=2))
print('CRITIC_PPO_READY',{'policy':1194,'train_games':len(CFG['train_games']),
    'clip':CFG['clip_ratio'],'KL_penalty':0,'target_KL_stop':False,'budget_s':CFG['max_seconds']},flush=True)
''').splitlines(keepends=True)
    for c in nb['cells']:
        if c['cell_type']=='code':
            code=''.join(c['source']).replace('/kaggle/working/gga-context-recovery-results','/kaggle/working/gga-critic-ppo-results')
            if c.get('id')=='branch-sft-setup-1':
                code=code.replace("TRAINING_STAGE = 'evaluate'","TRAINING_STAGE = 'ppo'").replace('MAX_SECONDS = 2700','MAX_SECONDS = 17100')
            if c.get('id')=='branch-sft-run':
                code=code.replace('context_recovery_eval.py','critic_ppo_cycle.py').replace('CONTEXT_RECOVERY_START','CRITIC_PPO_START')
                code=code.replace('context recovery evaluation failed','critic PPO failed')
                code=code.replace("print('CRITIC_PPO_START'", "if RESUME_CHECKPOINT:cmd+=['--resume',str(RESUME_CHECKPOINT)]\nprint('CRITIC_PPO_START'")
            if c.get('id')=='branch-sft-smoke':
                code="subprocess.run([sys.executable,str(CONTROL/'critic_ppo_cycle.py'),'--config',str(CONFIG),'--out',str(WORK/'critic-startup-check'),'--startup-check'],check=True)\n"
            compile(code,c.get('id','cell'),'exec');c.update(source=code.splitlines(keepends=True),outputs=[],execution_count=None)
    nb['cells'][0]['source']=['# Policy1194: role/time critic + long PPO-Clip\n',
        'Offline RTX Pro6000.37 training games,38 evaluation games; linear/MLP/MC pilot. Clip0.1, no fixed-reference KL penalty or target-KL stopping. Verified-success CE remains separate from actor importance sampling.\n']
    for c in nb['cells']:
        if c['cell_type']=='markdown' and c is not nb['cells'][0]:
            c['source']=['Offline assets are verified before model loading. Native real-time collection, critic pilot, PPO-Clip, checkpoints and actual gameplay evaluation run below.\n']
    name='critic_clip_ppo_policy1194.ipynb';dump(OUT/'deploy'/name,nb);shutil.copyfile(OUT/'deploy'/name,ROOT/'kaggle'/name)
    km=json.loads((prior/'deploy/kernel-metadata.json').read_text());km.update(id=KERNEL,title='GGA Critic Clip PPO Policy1194',code_file=name,
        dataset_sources=['flowkite/gga-ui-expansion-training-v1','flowkite/gga-ui-expansion-dependencies-v1',DATASET],
        competition_sources=['generalist-gaming-agent'],enable_internet=False)
    dump(OUT/'deploy/kernel-metadata.json',km)
    for n,s in sources.items():
        p=OUT/'isolated-controller'/n;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(s,encoding='utf-8',newline='\n')
    local={**cfg,'runtime':str(ROOT/'.tools/ui-expansion-training-v1/game-runtime'),
        'critic_input':str(stage),'initial_checkpoint':str(checkpoint),'retention_data':str(ROOT/'.tools/ui-expansion-training-v1/data')}
    dump(OUT/'startup-config.json',local)
    dump(OUT/'deployment.json',{'kernel':KERNEL,'dataset':DATASET,'notebook_name':name,'config':cfg,
        'notebook_sha256':sha(OUT/'deploy'/name),'upload_directory':str(upload),'human_archive_path':str(archive),
        'human_archive_sha256':sha(archive),'human_manifest_sha256':cfg['critic_input_sha256'],
        'validate_embedded_sources':True,'source_files_sha256':{n:hashlib.sha256(s.encode()).hexdigest() for n,s in sources.items()},
        'changed_training_files':changed,'result_prefix':'gga-critic-ppo-results/','ppo_enabled':True,'initial_policy':1194})
    print('CRITIC_PPO_PREPARED',archive.stat().st_size,'bytes',len(sources),'modules',flush=True)


if __name__=='__main__':prepare()
