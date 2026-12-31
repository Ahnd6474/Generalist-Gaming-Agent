"""Pin corrected human states + actual tracking rehearsal in a new Kaggle run."""
import ast
import copy
import hashlib
import json
from pathlib import Path
import zipfile

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'.tools/human-input-repair-v1'
HUMAN=ROOT/'human_play/sft/input-repair-v4'
PRIOR=ROOT/'.tools/human-mixed-sft-v1'
KERNEL='flowkite/gga-human-input-repair-sft'
DATASET='flowkite/gga-human-input-repair-v1'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def dump(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')


def prepare():
    upload=OUT/'upload';upload.mkdir(parents=True,exist_ok=True)
    archive=upload/'input-repair-v1.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for name,folder in [('human',HUMAN),('rehearsal',OUT/'rehearsal')]:
            for p in sorted(folder.rglob('*')):
                if p.is_file():z.write(p,name+'/'+p.relative_to(folder).as_posix())
    with zipfile.ZipFile(archive) as z:
        if z.testzip():raise ValueError('correction input archive damaged')
    dump(upload/'dataset-metadata.json',{'id':DATASET,'title':'GGA Human Input Repair v1',
        'licenses':[{'name':'other'}],'resources':[{'path':archive.name,'description':'Observed human input transitions and separately identified actual model tracking decisions.'}]})
    nb=json.loads((PRIOR/'deploy/human-mixed-sft.ipynb').read_text())
    source_cell=next(c for c in nb['cells'] if ''.join(c.get('source',[])).startswith('SOURCES = '))
    source_text=''.join(source_cell['source'])
    sources=ast.literal_eval(source_text.splitlines()[0].split(' = ',1)[1])
    changed=['human_input_program.py','human_sft_data.py','human_sft_cycle.py','observed_rehearsal.py','input_control_analysis.py']
    for name in changed:sources[name]=(ROOT/'kaggle'/name).read_text(encoding='utf-8')
    source_cell['source']=('SOURCES = '+repr(sources)+'\n'+source_text.split('\n',1)[1]).splitlines(keepends=True)
    cfg=copy.deepcopy(json.loads((PRIOR/'deployment.json').read_text())['config'])
    cfg.update(human_manifest_sha256=sha(HUMAN/'manifest.json'),
        rehearsal_manifest_sha256=sha(OUT/'rehearsal/manifest.json'),rehearsal_repeats=2,
        eval_seeds=[2896101,2896102],eval_sampling_seed=2897000,sampling_seed=2899000,
        comparison_label='입력 상태·추적 복습 교정 SFT 전후',before_label='학습 전 정책1110',
        reuse_before_evaluation=False,export_control_analysis=True,max_tokens=384)
    cfg['rollout']['runtime']['max_tokens']=384
    config_cell=next(c for c in nb['cells'] if c.get('id')=='branch-sft-config')
    old=''.join(config_cell['source']);prefix=old[:old.index('CFG=')]
    suffix=old[old.index('\nCFG.update'):]
    begin=suffix.index('human_markers=');end=suffix.index("CFG['rollout']")
    discovery='''repair_roots=[INPUT_ROOT]
human_markers=[p for p in INPUT_ROOT.rglob('manifest.json') if sha(p)==CFG['human_manifest_sha256']]
if not human_markers:
    archives=[p for p in INPUT_ROOT.rglob('input-repair-v1.zip') if sha(p)==__ARCHIVE__]
    assert len(archives)==1,'Attach the private input repair Dataset'
    repair_roots.append(unpack(archives[0],WORK/'repaired-input'))
human_markers=[p for root in repair_roots for p in root.rglob('manifest.json') if sha(p)==CFG['human_manifest_sha256']]
rehearsal_markers=[p for root in repair_roots for p in root.rglob('manifest.json') if sha(p)==CFG['rehearsal_manifest_sha256']]
assert len(human_markers)==1 and len(rehearsal_markers)==1
CFG['human_data']=str(human_markers[0].parent)
CFG['rehearsal_data']=str(rehearsal_markers[0].parent)
'''.replace('__ARCHIVE__',repr(sha(archive)))
    suffix=suffix[:begin]+discovery+suffix[end:]
    suffix=suffix.replace("'human_rows':1087","'human_rows':1175")
    config_cell['source']=(prefix+'CFG='+repr(cfg)+suffix).splitlines(keepends=True)
    for cell in nb['cells']:
        if cell['cell_type']=='code':
            text=''.join(cell['source']).replace('/kaggle/working/gga-human-mixed-results','/kaggle/working/gga-input-repair-results')
            compile(text,cell.get('id','cell'),'exec');cell.update(source=text.splitlines(keepends=True),outputs=[],execution_count=None)
    nb['cells'][0]['source']=['# 관측 입력 상태 교정 + 실제 추적 복습 SFT\n',
        '정책1110에서 기존37게임 시연·사람 상태 전환·실제 모델 추적 결정을 섞어 SFT합니다. '
        '38게임×새2시드의 전후 실제 평가, 같은 자동 제어기, RTX Pro6000 / Internet OFF / 최대11시간 / PPO 보류.\n']
    deploy=OUT/'deploy';target=deploy/'human-input-repair.ipynb';dump(target,nb)
    (ROOT/'kaggle/human_input_repair_sft.ipynb').write_bytes(target.read_bytes())
    meta=json.loads((PRIOR/'deploy/kernel-metadata.json').read_text())
    meta.update(id=KERNEL,title='GGA Human Input Repair SFT',code_file=target.name)
    meta['dataset_sources']=[s for s in meta['dataset_sources'] if 'human-observed-sft' not in s]+[DATASET]
    dump(deploy/'kernel-metadata.json',meta)
    hs=json.loads((HUMAN/'manifest.json').read_text());rs=json.loads((OUT/'rehearsal/manifest.json').read_text())
    d={'kernel':KERNEL,'dataset':DATASET,'config':cfg,'notebook_name':target.name,'result_prefix':'gga-input-repair-results/',
        'notebook_sha256':sha(target),'upload_directory':str(upload),'human_archive_path':str(archive),
        'extra_result_files':['control-analysis.json','control-analysis.md','pong-original-observations.zip'],
        'human_archive_sha256':sha(archive),'human_manifest_sha256':sha(HUMAN/'manifest.json'),
        'source_files_sha256':{n:hashlib.sha256(s.encode()).hexdigest() for n,s in sources.items()},
        'validate_embedded_sources':True,'human_rows':hs['rows'],'teacher_rows':2940,
        'rehearsal_unique_rows':rs['rows'],'rehearsal_effective_rows':rs['rows']*2,
        'expected_paired_evaluation_episodes':152,'ppo_enabled':False,'prior_run_not_modified':True,
        'initial_policy':1110,'rehearsal_seed_not_evaluated':2895001}
    dump(OUT/'deployment.json',d)
    print('INPUT_REPAIR_PREPARED',{'kernel':KERNEL,'human_rows':hs['rows'],'rehearsal_rows':rs['rows'],'expected_optimizer_steps':(2940+hs['rows']+rs['rows']*2+7)//8})
    return d


if __name__=='__main__':prepare()
