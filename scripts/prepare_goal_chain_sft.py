"""Pin a short1110 correction experiment, keeping the previous run intact."""
import ast
import copy
import hashlib
import json
from pathlib import Path
import shutil
import sys
import zipfile

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from human_play.paths import configure_runtime
configure_runtime()
from human_sft_data import sha,inside
from pipeline_common import dump

OUT=ROOT/'.tools/goal-chain-sft-v1'
COLLECTION=OUT/'collection-v1'
BASE=ROOT/'.tools/game-outcome-sft-v2'
KERNEL='flowkite/gga-goal-chain-correction-sft'
DATASET='flowkite/gga-goal-chain-input-v1'
CHANGED=['game_outcome_cycle.py','goal_chain_cycle.py','goal_chain_data.py','goal_chain_metrics.py']


def prepare():
    if (OUT/'deployment.json').exists():raise FileExistsError('preserve pinned deployment')
    spec=json.loads((COLLECTION/'manifest.json').read_text())
    episodes=spec['episodes']
    expected={('general_tower_v2','train'):16,('general_tower_v2','validation'):6,
        ('general_target_v1','train'):32,('general_target_v1','validation'):8}
    for key,count in expected.items():
        selected=[e for e in episodes if (e['game'],e['split'])==key]
        if len(selected)!=count or not all(e['accepted'] for e in selected):raise ValueError('all planned success episodes must be collected: '+str(key))
    stage=OUT/'input';stage.mkdir()
    correction=stage/'correction';correction.mkdir()
    for name,digest in spec['files_sha256'].items():
        source=inside(COLLECTION,name)
        if sha(source)!=digest:raise ValueError('collected source changed')
        target=correction/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,target)
    shutil.copyfile(COLLECTION/'manifest.json',correction/'manifest.json')
    shutil.copyfile(COLLECTION/'collection-lock.json',stage/'collection-lock.json')
    audit=stage/'collection-audit';audit.mkdir()
    for p in sorted((COLLECTION/'episodes').glob('*/audit.json')):
        target=audit/p.parent.name/'audit.json';target.parent.mkdir();shutil.copyfile(p,target)
    for name in ['selected-checkpoint','loss-validation']:shutil.copytree(BASE/'input'/name,stage/name)
    checkpoint=stage/'selected-checkpoint';cert=json.loads((checkpoint/'checkpoint.json').read_text())
    for name,digest in cert['files_sha256'].items():
        if sha(inside(checkpoint,name))!=digest:raise ValueError('baseline checkpoint changed')
    policy=json.loads((checkpoint/'policy.json').read_text())
    if policy['policy_version']!=1110:raise ValueError('this correction starts at1110')
    selection={'policy_version':1110,'trainable_sha256':policy['trainable_sha256'],'all_checkpoint_files_verified':True,
        'checkpoint_manifest_sha256':sha(checkpoint/'checkpoint.json'),'fresh_optimizer':True,
        'reason':'correct Tower kill-goal chains and exact public UI result following; do not continue1992 repetition regression'}
    dump(stage/'selection.json',selection);dump(OUT/'selection.json',selection)
    sources=['scripts/collect_goal_chains.py','kaggle/goal_chain_teacher.py']
    dump(stage/'collection-provenance.json',{'files_sha256':{n:sha(ROOT/n) for n in sources},
        'tower_native_teacher_sha256':sha(ROOT/'.tools/ui-expansion-training-v1/game-runtime/training/success_demonstrations.py'),
        'source_games':{game:sha(ROOT/'.tools/ui-expansion-training-v1/game-runtime/data/games'/game/'game.json') for game in sorted({key[0] for key in expected})},
        'student_prompt_has_native_teacher_state':False,'evaluation_harness_modified':False})
    members={p.relative_to(stage).as_posix():sha(p) for p in sorted(stage.rglob('*')) if p.is_file()}
    dump(stage/'outcome-input-manifest.json',{'schema':'gga-outcome-sft-input-v1','files_sha256':members,'ppo_enabled':False,
        'initial_policy':1110,'source':'verified goal-complete corrections; injected bad targets excluded'})
    upload=OUT/'upload';upload.mkdir();archive=upload/'goal-chain-input.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for p in sorted(stage.rglob('*')):
            if p.is_file():z.write(p,p.relative_to(stage).as_posix())
    with zipfile.ZipFile(archive) as z:
        if z.testzip():raise ValueError('Input ZIP CRC failure')
        for name,digest in members.items():
            if hashlib.sha256(z.read(name)).hexdigest()!=digest:raise ValueError('Input ZIP member differs')
    dump(upload/'dataset-metadata.json',{'id':DATASET,'title':'GGA Goal Chain Input v1','licenses':[{'name':'other'}],
        'resources':[{'path':archive.name,'description':'Actual failure successors and complete native kill/UI-start success chains, with selected1110 checkpoint.'}]})
    prior=json.loads((BASE/'deployment.json').read_text());cfg=copy.deepcopy(prior['config'])
    cfg.update(human_manifest_sha256=sha(correction/'manifest.json'),outcome_input_manifest_sha256=sha(stage/'outcome-input-manifest.json'),
        retention_per_game=8,human_sft_epochs=1,learning_rate=3e-6,warmup_lr=3e-6,max_seconds=14400,
        evaluation_reserve_seconds=4800,sft_checkpoint_steps=25,sampling_seed=3099000,validation_seed=3094000,
        eval_seeds=[3095101],eval_sampling_seed=3097000,focus_eval_seeds=[3095201,3095202,3095203,3095204,3095205],
        focus_eval_sampling_seed=3098000,comparison_label='처치 성공·UI 결과 행동 연결 교정 SFT 전후',ppo_enabled=False)
    for key in ['expected_teacher_rows','expected_human_rows','human_games']:cfg.pop(key,None)
    nb=json.loads((BASE/'deploy'/prior['notebook_name']).read_text());cell=next(c for c in nb['cells'] if ''.join(c.get('source',[])).startswith('SOURCES = '))
    old=''.join(cell['source']);embedded=ast.literal_eval(old.splitlines()[0].split(' = ',1)[1])
    for name in CHANGED:embedded[name]=(ROOT/'kaggle'/name).read_text(encoding='utf-8')
    cell['source']=('SOURCES = '+repr(embedded)+'\n'+old.split('\n',1)[1]).splitlines(keepends=True)
    config_cell=next(c for c in nb['cells'] if c.get('id')=='branch-sft-config');old=''.join(config_cell['source'])
    suffix=old.split('\n',2)[2].replace("rglob('outcome-sft-input.zip')","rglob('goal-chain-input.zip')")
    suffix=suffix.replace("'expected_training_rows':3525,","'retention_per_game':8,").replace("'epochs':2,","'epochs':1,")
    suffix=suffix.replace("'paired_episodes':168","'paired_episodes':96")
    config_cell['source']=('CFG='+repr(cfg)+'\nARCHIVE_SHA='+repr(sha(archive))+'\n'+suffix).splitlines(keepends=True)
    for c in nb['cells']:
        if c['cell_type']!='code':continue
        text=''.join(c['source']).replace('/kaggle/working/gga-outcome-sft-results','/kaggle/working/gga-goal-chain-results')
        if c.get('id')=='branch-sft-run':text=text.replace("CONTROL/'game_outcome_cycle.py'","CONTROL/'goal_chain_cycle.py'")
        if c.get('id')=='branch-sft-setup-1':text=text.replace('MAX_SECONDS = 11*3600','MAX_SECONDS = 4*3600').replace('SFT_EPOCHS = 2','SFT_EPOCHS = 1')
        compile(text,c.get('id','cell'),'exec');c.update(source=text.splitlines(keepends=True),outputs=[],execution_count=None)
    nb['cells'][0]['source']=['# Tower 실제 처치·Target UI 좌표 연결 교정 SFT\n',
        '정책1110 / 잘못된 주입 행동은 정답에서 제외 / 성공 복구 정답+37게임 소량 복습 / 1epoch / 전체38게임1시드와Tower·Target 각6시드 전후96판 / RTX Pro6000 / Internet OFF / 최대4시간 / PPO 보류.\n']
    deploy=OUT/'deploy';deploy.mkdir();notebook=deploy/'goal-chain-sft.ipynb';dump(notebook,nb)
    shutil.copyfile(notebook,ROOT/'kaggle/goal_chain_sft.ipynb')
    metadata=json.loads((BASE/'deploy/kernel-metadata.json').read_text());metadata.update(id=KERNEL,title='GGA Goal Chain Correction SFT',code_file=notebook.name)
    metadata['dataset_sources']=['flowkite/gga-ui-expansion-training-v1','flowkite/gga-ui-expansion-dependencies-v1',DATASET]
    dump(deploy/'kernel-metadata.json',metadata)
    controller=OUT/'isolated-controller';controller.mkdir()
    for name,text in embedded.items():
        target=controller/name;target.parent.mkdir(parents=True,exist_ok=True);target.write_text(text,encoding='utf-8',newline='\n')
    local={**cfg,'runtime':str(ROOT/'.tools/ui-expansion-training-v1/game-runtime'),
        'retention_data':str(ROOT/'.tools/ui-expansion-training-v1/data'),'outcome_input':str(stage),'initial_checkpoint':str(stage/'selected-checkpoint')}
    dump(OUT/'startup-config.json',local)
    d={**prior,'kernel':KERNEL,'dataset':DATASET,'notebook_name':notebook.name,'config':cfg,
        'notebook_sha256':sha(notebook),'upload_directory':str(upload),'human_archive_path':str(archive),
        'human_archive_sha256':sha(archive),'human_manifest_sha256':cfg['human_manifest_sha256'],
        'input_manifest_sha256':cfg['outcome_input_manifest_sha256'],
        'source_files_sha256':{n:hashlib.sha256(s.encode()).hexdigest() for n,s in embedded.items()},
        'result_prefix':'gga-goal-chain-results/','expected_paired_evaluation_episodes':96,
        'extra_result_files':prior['extra_result_files']+['goal-behavior-analysis.json']}
    dump(OUT/'deployment.json',d);print('GOAL_CORRECTION_PREPARED',KERNEL,'Input_bytes',archive.stat().st_size,flush=True)


if __name__=='__main__':prepare()
