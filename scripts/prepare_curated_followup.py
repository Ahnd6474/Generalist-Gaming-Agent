"""Prepare a private follow-up only after complete model selection."""
import ast
import copy
import hashlib
import json
from pathlib import Path
import shutil
import zipfile

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'.tools/curated-followup-sft-v1'
CURATED=ROOT/'human_play/sft/curated-learning-v3'
REHEARSAL=ROOT/'.tools/human-input-repair-v1/rehearsal'
PRIOR=ROOT/'.tools/human-input-repair-v1'
KERNEL='flowkite/gga-curated-human-opponent-sft'
DATASET='flowkite/gga-curated-followup-input-v1'
CHANGED=['human_input_program.py','human_sft_data.py','human_mined_data.py','human_sft_cycle.py',
         'observed_rehearsal.py','curated_followup_cycle.py']


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def dump(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')


def config(selection):
    base=OUT/'base-deployment.json' if (OUT/'base-deployment.json').is_file() else PRIOR/'deployment.json'
    cfg=copy.deepcopy(json.loads(base.read_text())['config'])
    cfg.update(selected_policy=selection['policy_version'],initial_trainable_sha256=selection['trainable_sha256'],
        eval_seeds=[2925101,2925102],eval_sampling_seed=2927000,sampling_seed=2929000,
        focus_eval_seeds=[2925201,2925202,2925203,2925204],focus_eval_sampling_seed=2928000,
        human_sft_epochs=1,warmup_lr=2e-6,max_tokens=512,evaluation_reserve_seconds=14400,
        ppo_enabled=False,reuse_before_evaluation=False,comparison_label='정제 사람·기존 시연·상대 움직임 SFT 전후',
        before_label='학습 전 정책'+str(selection['policy_version']),
        curated_manifest_sha256={c:sha(CURATED/c/'manifest.json') for c in ['actor','auxiliary']},
        opponent_manifest_sha256=sha(OUT/'opponent/manifest.json'),
        rehearsal_manifest_sha256=sha(REHEARSAL/'manifest.json'))
    cfg['rollout']['runtime']['max_tokens']=512
    for key in ['evaluation_subset','human_data','human_manifest_sha256','rehearsal_repeats','export_control_analysis']:
        cfg.pop(key,None)
    return cfg


def render(cfg,selection,bundle_sha,archive_sha):
    base=OUT/'base-notebook.ipynb' if (OUT/'base-notebook.ipynb').is_file() else PRIOR/'deploy/human-input-repair.ipynb'
    nb=json.loads(base.read_text())
    cell=next(c for c in nb['cells'] if ''.join(c.get('source',[])).startswith('SOURCES = '))
    code=''.join(cell['source']);sources=ast.literal_eval(code.splitlines()[0].split(' = ',1)[1])
    for name in CHANGED:
        pinned=OUT/'pinned-source'/name
        sources[name]=(pinned if pinned.is_file() else ROOT/'kaggle'/name).read_text(encoding='utf-8')
    sources['followup_input.py']=(ROOT/'kaggle/followup_input.py').read_text(encoding='utf-8')
    cell['source']=('SOURCES = '+repr(sources)+'\n'+code.split('\n',1)[1]).splitlines(keepends=True)
    config_cell=next(c for c in nb['cells'] if c.get('id')=='branch-sft-config')
    old=''.join(config_cell['source']);prefix=old[:old.index('CFG=')]
    suffix='''
followup_markers=[p for p in INPUT_ROOT.rglob('followup-input-manifest.json') if sha(p)==__BUNDLE_SHA__]
if not followup_markers:
    archives=[p for p in INPUT_ROOT.rglob('curated-followup-input.zip') if sha(p)==__ARCHIVE_SHA__]
    assert len(archives)==1,'Attach the selected curated followup Input'
    followup=unpack(archives[0],WORK/'curated-followup-input')
    followup_markers=[p for p in followup.rglob('followup-input-manifest.json') if sha(p)==__BUNDLE_SHA__]
assert len(followup_markers)==1
FOLLOWUP_INPUT=followup_markers[0].parent
from followup_input import prepare_input as prepare_followup_input
curated,input_report=prepare_followup_input(FOLLOWUP_INPUT,WORK,CFG['curated_manifest_sha256'])
dump(WORK/'followup-input-verification.json',input_report)
print('CURATED_INPUT_VERIFIED',input_report,flush=True)
SELECTION=json.loads((FOLLOWUP_INPUT/'selection.json').read_text())
assert SELECTION['source_kernel_status']=='COMPLETE' and SELECTION['complete_evaluation_cases']==76
assert SELECTION['all_checkpoint_files_verified']
CFG.update(model=str(Path(MODEL_DIR).resolve()),runtime=str(RUNTIME),input_root=str(DEPENDENCY_ROOT),
    initial_checkpoint=str(FOLLOWUP_INPUT/'selected-checkpoint'),initialization='checkpoint',
    model_revision='kaggle:qwen-lm/qwen-3-vl/Transformers/4b-thinking/1',
    retention_data=str(BUNDLE_ROOT/'data'),curated_data=str(curated),
    opponent_data=str(FOLLOWUP_INPUT/'opponent'),rehearsal_data=str(FOLLOWUP_INPUT/'rehearsal'),
    deadline_unix=SESSION_START+CFG['max_seconds'],session_deadline_unix=SESSION_START+CFG['max_seconds'],
    perception_manifest_sha256='f90a1d716be4275f5d97f4eda25ebf3bddb802e43ce6ca266f2cba3ba0015007')
CFG['rollout']['save_rollout_tensors']=False
CONFIG=CONTROL/'curated-followup.json';CONFIG.write_text(json.dumps(CFG,indent=2))
dump(WORK/'selected-model.json',SELECTION)
print('CURATED_FOLLOWUP_READY',{'initial_policy':CFG['selected_policy'],'ppo_enabled':False,
    'eval_games':38,'main_before_after_episodes':152,'extra_focus_episodes':16,'max_tokens':512},flush=True)
'''.replace('__BUNDLE_SHA__',repr(bundle_sha)).replace('__ARCHIVE_SHA__',repr(archive_sha))
    config_cell['source']=(prefix+'CFG='+repr(cfg)+'\n'+suffix).splitlines(keepends=True)
    for c in nb['cells']:
        if c['cell_type']=='code':
            text=''.join(c['source']).replace('/kaggle/working/gga-input-repair-results','/kaggle/working/gga-curated-followup-results')
            text=text.replace("CONTROL/'human_sft_cycle.py'","CONTROL/'curated_followup_cycle.py'")
            compile(text,c.get('id','cell'),'exec');c.update(source=text.splitlines(keepends=True),outputs=[],execution_count=None)
    nb['cells'][0]['source']=['# 정제 사람·기존 시연·상대 움직임 SFT\n',
        f'완료된 평가로 선택한 정책{selection["policy_version"]}에서 시작합니다. '
        '38게임×2시드 전후 비교와 Pong·Tower 추가4시드 전후 비교. '
        '상대 움직임은 관측 기반 예측 정답이며 실제 키 입력이 아닙니다. RTX Pro6000 / Internet OFF / 최대11시간 / PPO 보류.\n']
    return nb,sources


def pin():
    pinned=OUT/'pinned-source';pinned.mkdir(exist_ok=True)
    for name in CHANGED:
        if (pinned/name).exists():raise FileExistsError('pinned source already exists')
        shutil.copyfile(ROOT/'kaggle'/name,pinned/name)
    shutil.copyfile(PRIOR/'deployment.json',OUT/'base-deployment.json')
    shutil.copyfile(PRIOR/'deploy/human-input-repair.ipynb',OUT/'base-notebook.ipynb')
    dump(OUT/'source-pin.json',{'files_sha256':{n:sha(pinned/n) for n in CHANGED},
        'base_notebook_sha256':sha(OUT/'base-notebook.ipynb'),'base_config_sha256':sha(OUT/'base-deployment.json')})


def prepare():
    selection=json.loads((OUT/'selection.json').read_text())
    if (selection.get('source_kernel_status')!='COMPLETE' or selection.get('complete_evaluation_cases')!=76
            or selection.get('all_checkpoint_files_verified') is not True):
        raise ValueError('complete evaluation and checkpoint selection required')
    pin_proof=json.loads((OUT/'source-pin.json').read_text())
    if (any(sha(OUT/'pinned-source'/n)!=h for n,h in pin_proof['files_sha256'].items())
            or sha(OUT/'base-notebook.ipynb')!=pin_proof['base_notebook_sha256']
            or sha(OUT/'base-deployment.json')!=pin_proof['base_config_sha256']):
        raise ValueError('pinned preparation source changed')
    checkpoint=Path(selection['checkpoint']);cert=json.loads((checkpoint/'checkpoint.json').read_text())
    for relative,digest in cert['files_sha256'].items():
        path=(checkpoint/relative).resolve()
        if not path.is_relative_to(checkpoint.resolve()) or sha(path)!=digest:raise ValueError('selected checkpoint changed')
    stage=OUT/'input';stage.mkdir(parents=True,exist_ok=True)
    for name,folder in [('opponent',OUT/'opponent'),('rehearsal',REHEARSAL),('selected-checkpoint',checkpoint)]:
        if not (stage/name).exists():shutil.copytree(folder,stage/name)
    receipt=json.loads((CURATED/'package-receipt.json').read_text())
    archive_path=CURATED.with_suffix('.zip')
    if sha(archive_path)!=receipt['sha256']:raise ValueError('curated ZIP differs')
    shutil.copyfile(archive_path,stage/'curated-learning-v3.zip')
    dump(stage/'selection.json',selection)
    files={p.relative_to(stage).as_posix():sha(p) for p in sorted(stage.rglob('*'))
        if p.is_file() and p.name!='followup-input-manifest.json'}
    dump(stage/'followup-input-manifest.json',{'schema':'gga-curated-followup-input-v1','files_sha256':files,
        'selected_policy':selection['policy_version'],'ppo_enabled':False})
    upload=OUT/'upload';upload.mkdir(exist_ok=True);archive=upload/'curated-followup-input.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for path in sorted(stage.rglob('*')):
            if path.is_file():z.write(path,path.relative_to(stage).as_posix())
    with zipfile.ZipFile(archive) as z:
        if z.testzip():raise ValueError('followup archive CRC failed')
    dump(upload/'dataset-metadata.json',{'id':DATASET,'title':'GGA Curated Followup Input v1','licenses':[{'name':'other'}],
        'resources':[{'path':archive.name,'description':'Curated human and OCR data, observed opponent trajectories, actual tracking replay and selected checkpoint.'}]})
    cfg=config(selection);nb,sources=render(cfg,selection,sha(stage/'followup-input-manifest.json'),sha(archive))
    deploy=OUT/'deploy';deploy.mkdir(exist_ok=True);target=deploy/'curated-followup.ipynb';dump(target,nb)
    (ROOT/'kaggle/curated_followup_sft.ipynb').write_bytes(target.read_bytes())
    meta=json.loads((PRIOR/'deploy/kernel-metadata.json').read_text());meta.update(id=KERNEL,title='GGA Curated Human Opponent SFT',code_file=target.name)
    meta['dataset_sources']=[s for s in meta['dataset_sources'] if 'human-input-repair' not in s]+[DATASET]
    dump(deploy/'kernel-metadata.json',meta)
    deployment={'kernel':KERNEL,'dataset':DATASET,'notebook_name':target.name,'config':cfg,
        'notebook_sha256':sha(target),'upload_directory':str(upload),'human_archive_path':str(archive),
        'human_archive_sha256':sha(archive),'human_manifest_sha256':sha(CURATED/'actor/manifest.json'),
        'source_files_sha256':{n:hashlib.sha256(t.encode()).hexdigest() for n,t in sources.items()},
        'validate_embedded_sources':True,'ppo_enabled':False,'result_prefix':'gga-curated-followup-results/',
        'expected_paired_evaluation_episodes':168,'initial_policy':selection['policy_version'],
        'extra_result_files':['focused/comparison.json','focused/analysis.md','focus-control-analysis.json','focus-original-observations.zip']}
    dump(OUT/'deployment.json',deployment)
    print('CURATED_FOLLOWUP_PREPARED',KERNEL,selection['policy_version'],flush=True)
    return deployment


if __name__=='__main__':prepare()
