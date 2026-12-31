"""Prepare a separate, pinned Kaggle SFT from new human outcome units."""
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
from human_sft_data import sha,inside,lines
from human_play.tower_bursts import dump

OUT=ROOT/'.tools/game-outcome-sft-v2'
BASE=ROOT/'.tools/curated-followup-bootstrap-fix-v3'
HUMAN=ROOT/'human_play/sft/game-outcomes-v4'
TEACHER=ROOT/'.tools/ui-expansion-training-v1/data'
LOSS=ROOT/'.tools/loss-validation-v1/bundle-v3/validation'
CHECKPOINT=ROOT/'.tools/grounded-resume-source-v1/source/checkpoints/sft-final'
KERNEL='flowkite/gga-outcome-human-sft'
DATASET='flowkite/gga-outcome-human-input-v2'


def prepare():
    OUT.mkdir(exist_ok=True)
    if (OUT/'deployment.json').exists():raise FileExistsError('preserve concrete prepared deployment; choose a new run for changes')
    proof=json.loads((HUMAN/'preflight.json').read_text())
    if not proof['passed'] or proof['actor_manifest_sha256']!=sha(HUMAN/'actor/manifest.json'):raise ValueError('checked human actor required')
    cert=json.loads((CHECKPOINT/'checkpoint.json').read_text())
    for name,digest in cert['files_sha256'].items():
        if sha(inside(CHECKPOINT,name))!=digest:raise ValueError('checkpoint identity changed')
    policy=json.loads((CHECKPOINT/'policy.json').read_text())
    if policy['policy_version']!=1110:raise ValueError('pin selected baseline1110')
    stage=OUT/'input';stage.mkdir(exist_ok=True)
    shutil.copytree(HUMAN/'actor',stage/'actor',dirs_exist_ok=True)
    shutil.copytree(CHECKPOINT,stage/'selected-checkpoint',dirs_exist_ok=True)
    loss_root=stage/'loss-validation';loss_root.mkdir(exist_ok=True)
    shutil.copyfile(LOSS/'native-verification.json',loss_root/'native-verification.json')
    original_loss=lines(LOSS/'validation.jsonl')
    teacher_ids={r['id'] for r in lines(TEACHER/'train.jsonl')}
    native_loss=[r for r in original_loss if r.get('native_event_verified') is True and r['id'] not in teacher_ids]
    (loss_root/'validation.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in native_loss),encoding='utf-8')
    dump(loss_root/'source.json',{'original_validation_sha256':sha(LOSS/'validation.jsonl'),
        'retained_native_rows':len(native_loss),
        'excluded_public_tool_continuations':sum(r.get('native_event_verified') is not True for r in original_loss),
        'excluded_current_training_ids':sum(r.get('native_event_verified') is True and r['id'] in teacher_ids for r in original_loss),
        'reason':'exclude constructed post-query targets and exact IDs already in current training'})
    for row in native_loss:
        if row['split']!='validation':raise ValueError('wrong reused validation split')
        for message in row['messages']:
            if not isinstance(message['content'],list):continue
            for part in message['content']:
                if part['type']=='image':
                    target=loss_root/part['path'];target.parent.mkdir(parents=True,exist_ok=True)
                    if not target.exists():shutil.copyfile(inside(LOSS,part['path']),target)
    for name in ['preflight.json','build-report.json','split-plan.json']:
        target=stage/'human-audit'/name;target.parent.mkdir(exist_ok=True);shutil.copyfile(HUMAN/name,target)
    selection={'policy_version':1110,'trainable_sha256':policy['trainable_sha256'],
        'checkpoint_manifest_sha256':sha(CHECKPOINT/'checkpoint.json'),'all_checkpoint_files_verified':True,
        'reason':'previous complete comparisons retained1110; avoid inheriting1731 Tower repetition regression',
        'checkpoint_reuse_is_optimizer_resume':False,'source_checkpoint':CHECKPOINT.relative_to(ROOT).as_posix()}
    dump(stage/'selection.json',selection);dump(OUT/'selection.json',selection)
    members={p.relative_to(stage).as_posix():sha(p) for p in sorted(stage.rglob('*')) if p.is_file()}
    dump(stage/'outcome-input-manifest.json',{'schema':'gga-outcome-sft-input-v1','files_sha256':members,
        'ppo_enabled':False,'human_actor_replacement':True,'initial_policy':1110})
    upload=OUT/'upload';upload.mkdir();archive=upload/'outcome-sft-input.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for p in sorted(stage.rglob('*')):
            if p.is_file():z.write(p,p.relative_to(stage).as_posix())
    with zipfile.ZipFile(archive) as z:
        if z.testzip():raise ValueError('Input ZIP CRC failed')
        for name,digest in members.items():
            if hashlib.sha256(z.read(name)).hexdigest()!=digest:raise ValueError('Input ZIP member changed')
    dump(upload/'dataset-metadata.json',{'id':DATASET,'title':'GGA Outcome Human Input v1','licenses':[{'name':'other'}],
        'resources':[{'path':archive.name,'description':'Private human outcome action replacement, selected1110 checkpoint and explicit fixed validation panels.'}]})
    deployment=json.loads((BASE/'deployment.json').read_text());cfg=copy.deepcopy(deployment['config'])
    for key in ['curated_data','curated_manifest_sha256','opponent_data','opponent_manifest_sha256','rehearsal_data','rehearsal_manifest_sha256']:
        cfg.pop(key,None)
    cfg.update(selected_policy=1110,initial_trainable_sha256=policy['trainable_sha256'],
        retention_manifest_sha256=sha(TEACHER/'manifest.json'),human_manifest_sha256=sha(HUMAN/'actor/manifest.json'),
        outcome_input_manifest_sha256=sha(stage/'outcome-input-manifest.json'),
        expected_teacher_rows=2940,expected_human_rows=585,human_games=proof['games'],
        human_sft_epochs=2,max_sft_batches=900,warmup_lr=2e-6,learning_rate=2e-6,sft_checkpoint_steps=25,
        validation_per_game=4,validation_seed=2944000,sampling_seed=2949000,
        eval_seeds=[2945101,2945102],eval_sampling_seed=2947000,
        focus_games=['general_tower_v2','general_target_v1'],focus_eval_seeds=[2945201,2945202,2945203,2945204],
        focus_eval_sampling_seed=2948000,ppo_enabled=False,training_stage='sft_eval',
        comparison_label='게임별 조작·결과 사람 자료 교체 + 37게임 시연 SFT 전후',before_label='동일 조건 학습 전 정책1110')
    cfg.pop('sft_loss_weights',None)
    nb=json.loads((BASE/'deploy'/deployment['notebook_name']).read_text())
    cell=next(c for c in nb['cells'] if ''.join(c.get('source',[])).startswith('SOURCES = '))
    code=''.join(cell['source']);sources=ast.literal_eval(code.splitlines()[0].split(' = ',1)[1])
    for name in ['game_outcome_cycle.py','game_unit_data.py','sft_loss.py']:
        sources[name]=(ROOT/'kaggle'/name).read_text(encoding='utf-8')
    # Older sources are retained in the controller for harness compatibility,
    # but only the new entrypoint can load training records in this notebook.
    cell['source']=('SOURCES = '+repr(sources)+'\n'+code.split('\n',1)[1]).splitlines(keepends=True)
    config_cell=next(c for c in nb['cells'] if c.get('id')=='branch-sft-config')
    config_code='''from multigame_data import unpack
from pipeline_common import sha,dump
from game_outcome_cycle import verify_input
markers=[p for p in INPUT_ROOT.rglob('outcome-input-manifest.json') if sha(p)==CFG['outcome_input_manifest_sha256']]
if not markers:
    archives=[p for p in INPUT_ROOT.rglob('outcome-sft-input.zip') if sha(p)==ARCHIVE_SHA]
    assert len(archives)==1,'Attach the private outcome Input'
    unpacked=unpack(archives[0],WORK/'outcome-input')
    markers=[p for p in unpacked.rglob('outcome-input-manifest.json') if sha(p)==CFG['outcome_input_manifest_sha256']]
assert len(markers)==1,'Unique pinned outcome Input required'
OUTCOME_INPUT=markers[0].parent
spec=verify_input(OUTCOME_INPUT,CFG['outcome_input_manifest_sha256'])
print('OUTCOME_INPUT_VERIFIED',len(spec['files_sha256']),flush=True)
SELECTION=json.loads((OUTCOME_INPUT/'selection.json').read_text())
assert SELECTION['all_checkpoint_files_verified'] and SELECTION['policy_version']==1110
CFG.update(model=str(Path(MODEL_DIR).resolve()),runtime=str(RUNTIME),input_root=str(DEPENDENCY_ROOT),
    initial_checkpoint=str(OUTCOME_INPUT/'selected-checkpoint'),initialization='checkpoint',
    model_revision='kaggle:qwen-lm/qwen-3-vl/Transformers/4b-thinking/1',
    retention_data=str(BUNDLE_ROOT/'data'),outcome_input=str(OUTCOME_INPUT),
    deadline_unix=SESSION_START+CFG['max_seconds'],session_deadline_unix=SESSION_START+CFG['max_seconds'],
    perception_manifest_sha256='f90a1d716be4275f5d97f4eda25ebf3bddb802e43ce6ca266f2cba3ba0015007')
CFG['rollout']['save_rollout_tensors']=False
CONFIG=CONTROL/'outcome-sft.json';CONFIG.write_text(json.dumps(CFG,indent=2))
dump(WORK/'selected-model.json',SELECTION)
print('OUTCOME_SFT_READY',{'initial_policy':1110,'ppo_enabled':False,'expected_training_rows':3525,
    'epochs':2,'eval_games':38,'paired_episodes':168,'focus_games':CFG['focus_games']},flush=True)
'''
    config_cell['source']=('CFG='+repr(cfg)+'\nARCHIVE_SHA='+repr(sha(archive))+'\n'+config_code).splitlines(keepends=True)
    for c in nb['cells']:
        if c['cell_type']!='code':continue
        text=''.join(c['source']).replace('/kaggle/working/gga-curated-followup-results','/kaggle/working/gga-outcome-sft-results')
        if c.get('id')=='branch-sft-run':text=text.replace("CONTROL/'curated_followup_cycle.py'","CONTROL/'game_outcome_cycle.py'")
        compile(text,c.get('id','cell'),'exec');c.update(source=text.splitlines(keepends=True),outputs=[],execution_count=None)
    nb['cells'][0]['source']=['# 게임별 조작·결과 사람 자료 + 37게임 SFT\n',
        '정책1110 / 새 사람585개 + 기존 시연2940개 / 2epoch / 게임별 고정 CE와 실제38게임 전후 비교 / Tower·Target 추가4시드 / RTX Pro6000 / Internet OFF / 최대11시간 / PPO 보류.\n']
    deploy=OUT/'deploy';deploy.mkdir();notebook=deploy/'game-outcome-sft.ipynb';dump(notebook,nb)
    shutil.copyfile(notebook,ROOT/'kaggle/game_outcome_sft.ipynb')
    metadata=json.loads((BASE/'deploy/kernel-metadata.json').read_text())
    metadata.update(id=KERNEL,title='GGA Outcome Human SFT',code_file=notebook.name,
        dataset_sources=['flowkite/gga-ui-expansion-training-v1','flowkite/gga-ui-expansion-dependencies-v1',DATASET])
    dump(deploy/'kernel-metadata.json',metadata)
    controller=OUT/'isolated-controller';controller.mkdir()
    for name,source in sources.items():
        path=controller/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_text(source,encoding='utf-8',newline='\n')
    local={**cfg,'runtime':str(ROOT/'.tools/ui-expansion-training-v1/game-runtime'),
        'retention_data':str(TEACHER),'outcome_input':str(stage),'initial_checkpoint':str(stage/'selected-checkpoint')}
    dump(OUT/'startup-config.json',local)
    result={'kernel':KERNEL,'dataset':DATASET,'notebook_name':notebook.name,'config':cfg,
        'notebook_sha256':sha(notebook),'upload_directory':str(upload),'human_archive_path':str(archive),
        'human_archive_sha256':sha(archive),'human_manifest_sha256':cfg['human_manifest_sha256'],
        'input_manifest_sha256':cfg['outcome_input_manifest_sha256'],
        'source_files_sha256':{n:hashlib.sha256(s.encode()).hexdigest() for n,s in sources.items()},
        'validate_embedded_sources':True,'ppo_enabled':False,'result_prefix':'gga-outcome-sft-results/',
        'expected_paired_evaluation_episodes':168,'initial_policy':1110,
        'extra_result_files':['loss-comparison.json','loss-comparison.md','fixed-loss-cases.json','sft-training.json',
            'focused/comparison.json','focused/analysis.md','focus-control-analysis.json','focus-original-observations.zip']}
    dump(OUT/'deployment.json',result)
    print('OUTCOME_SFT_PREPARED',KERNEL,'input_bytes',archive.stat().st_size,flush=True)


if __name__=='__main__':prepare()
