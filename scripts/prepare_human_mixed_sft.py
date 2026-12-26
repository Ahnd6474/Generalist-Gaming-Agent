"""Pin a private human-input bundle and an independent before/SFT/after notebook."""
from __future__ import annotations
import ast
import copy
import hashlib
import json
from pathlib import Path
import zipfile

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'.tools/human-mixed-sft-v1'
HUMAN=ROOT/'human_play/sft/observed-v2'
SOURCE=ROOT/'.tools/model-tool-replay-v1/deploy'
KERNEL='flowkite/gga-human-mixed-sft'
DATASET='flowkite/gga-human-observed-sft-v2'


def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def dump(path,value):
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')


def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    upload=OUT/'upload-v2';upload.mkdir(exist_ok=True)
    archive=upload/'human-observed-sft-v2.zip'
    if not archive.is_file():
        with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
            for p in sorted(HUMAN.rglob('*')):
                if p.is_file():z.write(p,p.relative_to(HUMAN).as_posix())
    human_spec=json.loads((HUMAN/'manifest.json').read_text(encoding='utf-8'))
    with zipfile.ZipFile(archive) as z:
        if z.testzip():raise ValueError('human bundle archive incomplete')
        if hashlib.sha256(z.read('manifest.json')).hexdigest()!=sha(HUMAN/'manifest.json'):raise ValueError('stale human ZIP')
    dump(upload/'dataset-metadata.json',{'title':'GGA Human Observed SFT v2','id':DATASET,'licenses':[{'name':'other'}],
        'resources':[{'path':archive.name,'description':'Explicit human browser inputs; not native-verified teacher events.'}]})
    nb=json.loads((SOURCE/'model-tool-sft.ipynb').read_text(encoding='utf-8'))
    source_cell=next(c for c in nb['cells'] if ''.join(c.get('source',[])).startswith('SOURCES = '))
    source_text=''.join(source_cell['source']);sources=ast.literal_eval(source_text.splitlines()[0].split(' = ',1)[1])
    for name in list(sources):
        if (ROOT/'kaggle'/name).is_file():sources[name]=(ROOT/'kaggle'/name).read_text(encoding='utf-8')
    for name in ['human_sft_cycle.py','human_sft_data.py']:sources[name]=(ROOT/'kaggle'/name).read_text(encoding='utf-8')
    source_cell['source']=('SOURCES = '+repr(sources)+'\n'+source_text.split('\n',1)[1]).splitlines(keepends=True)
    old_config=next(c for c in nb['cells'] if c.get('id')=='branch-sft-config')
    config_text=''.join(old_config['source']);prefix=config_text[:config_text.index('CFG=')]
    cfg=copy.deepcopy(json.loads((ROOT/'.tools/model-tool-replay-v1/deployment.json').read_text(encoding='utf-8'))['config'])
    cfg.update(train_games=cfg['retention_games'],train_seeds=[],human_sft_epochs=1,max_sft_batches=600,
        allow_human_observed_inputs=True,human_manifest_sha256=sha(HUMAN/'manifest.json'),
        eval_seeds=[2895001,2895002],eval_sampling_seed=2897000,sampling_seed=2899000,
        comparison_label='사람 플레이+기존 시연 SFT 전후',before_label='학습 전 정책1110',
        reuse_before_evaluation=False,warmup_lr=2e-6,max_tokens=192,validation_per_game=4)
    for key in ['reuse_certificate','reuse_archive_sha256','reuse_source_identity','reuse_collection','collection_budget','collector_protocol']:
        cfg.pop(key,None)
    code=prefix+'CFG='+repr(cfg)+'''\nCFG.update(model=str(Path(MODEL_DIR).resolve()),runtime=str(RUNTIME),input_root=str(DEPENDENCY_ROOT),
    initial_checkpoint=str(ROUND_INPUT/'selected-checkpoint'),initialization='checkpoint',
    model_revision='kaggle:qwen-lm/qwen-3-vl/Transformers/4b-thinking/1',
    retention_data=str(BUNDLE_ROOT/'data'),deadline_unix=SESSION_START+CFG['max_seconds'],
    session_deadline_unix=SESSION_START+CFG['max_seconds'],
    perception_manifest_sha256='f90a1d716be4275f5d97f4eda25ebf3bddb802e43ce6ca266f2cba3ba0015007')
human_markers=[p for p in INPUT_ROOT.rglob('manifest.json') if sha(p)==CFG['human_manifest_sha256']]
if not human_markers:
    human_archives=[p for p in INPUT_ROOT.rglob('human-observed-sft-v2.zip') if sha(p)==__ARCHIVE_SHA__]
    assert len(human_archives)==1,'Attach private human observed Dataset'
    human_root=unpack(human_archives[0],WORK/'human-input')
    human_markers=[p for p in human_root.rglob('manifest.json') if sha(p)==CFG['human_manifest_sha256']]
assert len(human_markers)==1
CFG['human_data']=str(human_markers[0].parent)
CFG['rollout']['save_rollout_tensors']=False
CONFIG=CONTROL/'human-sft.json';CONFIG.write_text(json.dumps(CFG,indent=2))
dump(WORK/'selected-model.json',SELECTION)
print('HUMAN_MIXED_SFT_READY',{'initial_policy':1110,'human_rows':__HUMAN_ROWS__,'teacher_games':37,
    'eval_games':38,'before_episodes':76,'after_episodes':76,'ppo_enabled':False,'maximum_hours':11},flush=True)
'''.replace('__ARCHIVE_SHA__',repr(sha(archive))).replace('__HUMAN_ROWS__',str(human_spec['rows']))
    old_config['source']=code.splitlines(keepends=True)
    for cell in nb['cells']:
        if cell['cell_type']=='code':
            text=''.join(cell['source'])
            text=text.replace('/kaggle/working/gga-model-tool-results','/kaggle/working/gga-human-mixed-results')
            if cell.get('id')=='branch-sft-run':
                text=text.replace("CONTROL/'branch_sft_cycle.py'","CONTROL/'human_sft_cycle.py'").replace('BRANCH_SFT_START','HUMAN_SFT_START')
            compile(text,cell.get('id','cell'),'exec');cell['source']=text.splitlines(keepends=True);cell.update(outputs=[],execution_count=None)
    nb['cells'][0]['source']=['# 사람 플레이 + 기존37게임 시연 SFT / 실제38게임 전후 평가\n',
        '정책1110에서 시작합니다. 실제 사람 입력은 native 검증 시연과 구분해 명시적으로 수용하며 검증 표식을 바꾸지 않습니다. '
        '같은 episode의 과거 관찰만 사용하고 재시작 경계를 넘지 않습니다. 학습 전후38게임×동일2시드를 새로 평가합니다. '
        'RTX Pro6000 / Internet OFF / 최대11시간 / PPO 보류.\n']
    deploy=OUT/'deploy';deploy.mkdir(exist_ok=True);target=deploy/'human-mixed-sft.ipynb';dump(target,nb)
    (ROOT/'kaggle/human_mixed_sft.ipynb').write_bytes(target.read_bytes())
    meta=json.loads((SOURCE/'kernel-metadata.json').read_text(encoding='utf-8'))
    meta.update(id=KERNEL,title='GGA Human Mixed SFT',code_file=target.name)
    meta['dataset_sources']=[x for x in meta['dataset_sources'] if 'model-tool-replay-records' not in x]+[DATASET]
    dump(deploy/'kernel-metadata.json',meta)
    deployment={'kernel':KERNEL,'dataset':DATASET,'config':cfg,'notebook_sha256':sha(target),
        'upload_directory':str(upload),'human_archive_path':str(archive),
        'human_archive_sha256':sha(archive),'human_manifest_sha256':sha(HUMAN/'manifest.json'),
        'source_files_sha256':{name:hashlib.sha256(text.encode()).hexdigest() for name,text in sources.items()},
        'human_rows':human_spec['rows'],'teacher_rows':2940,'expected_paired_evaluation_episodes':152,
        'ppo_enabled':False,'prior_run_not_modified':True}
    dump(OUT/'deployment.json',deployment)
    print('HUMAN_MIXED_SFT_PREPARED',{'human_rows':human_spec['rows'],'archive_bytes':archive.stat().st_size,'kernel':KERNEL})
    return deployment


if __name__=='__main__':prepare()
