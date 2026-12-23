"""Prepare a private offline GPU diagnostic notebook; never trains a model."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from scripts.build_game_pipeline import ROOT,CONTROLLERS


def prepare(refresh=False):
    root=ROOT/'.tools/loss-validation-v1'
    proof=json.loads((root/'preparation.json').read_text())
    old=json.loads((ROOT/'.tools/kaggle-gga-v1/published-v4/gga-v1.ipynb').read_text(encoding='utf-8'))
    cells=[]

    def add(kind,text):
        cell={'cell_type':kind,'metadata':{},'id':f'loss-audit-{len(cells)}','source':text.splitlines(keepends=True)}
        if kind=='code':
            compile(text,cell['id'],'exec');cell.update(execution_count=None,outputs=[])
        cells.append(cell)
    add('markdown','# 정책258·712·713 loss / skip 선택 비교\n\nQwen3-VL-4B-Thinking / RTX Pro 6000 / Internet OFF. 새 시드의 고정 검증 입력에 대해 행동 선택·좌표·memory CE와 실제 샘플링 skip 빈도를 비교합니다. optimizer나 학습을 실행하지 않습니다.\n')
    setup=''.join(old['cells'][1]['source']).replace('gga-v4-longtrain','gga-policy-loss-audit').replace('gga-longtrain-results','gga-policy-loss-results')
    setup=setup.replace("TRAINING_STAGE = 'sft_ppo'","TRAINING_STAGE = 'diagnose'")
    add('code',setup)
    wheel_proof=json.loads((root/'wheels-upload/loss-audit-wheels.json').read_text())
    add('code','FROZEN_WHEELS='+repr(wheel_proof)+'''\nfrom importlib import metadata as package_metadata
import hashlib
torch_version_before=package_metadata.version('torch')
chosen=[]
for item in FROZEN_WHEELS['files']:
    matches=[p for p in INPUT_ROOT.rglob(item['filename']) if hashlib.sha256(p.read_bytes()).hexdigest()==item['sha256']]
    assert matches,'Missing exact original-training wheel: '+item['filename']
    chosen.append(sorted(matches)[0])
if any(package_metadata.version(name)!=expected for name,expected in FROZEN_WHEELS['versions'].items()):
    subprocess.check_call([sys.executable,'-m','pip','install','--no-index','--no-deps',*[str(p) for p in chosen]])
assert all(package_metadata.version(name)==expected for name,expected in FROZEN_WHEELS['versions'].items())
assert package_metadata.version('torch')==torch_version_before,'Torch unexpectedly changed'
print('ORIGINAL_TRAINING_PACKAGES',FROZEN_WHEELS['versions'],'Torch',torch_version_before)
''')
    names=CONTROLLERS+['policy_loss_compare.py']
    sources={name:(ROOT/'kaggle'/name).read_text(encoding='utf-8') for name in names}
    add('code','SOURCES = '+repr(sources)+"\nfor name,content in SOURCES.items():\n    (CONTROL/name).write_text(content,encoding='utf-8')\nsys.path.insert(0,str(CONTROL))\n")
    add('code',''.join(old['cells'][3]['source']))
    add('code',''.join(old['cells'][8]['source']))
    selection='''
from multigame_data import unpack
from pipeline_common import sha
manifests=list(INPUT_ROOT.rglob('policy-loss-audit-input.json'))
if manifests:
    assert len(manifests)==1,manifests
    AUDIT_INPUT=manifests[0].parent
else:
    archives=list(INPUT_ROOT.rglob('loss-audit-input.zip'))
    assert len(archives)==1,archives
    assert sha(archives[0])==EXPECTED['archive_sha256']
    AUDIT_INPUT=unpack(archives[0],WORK/'input-cache')
assert sha(AUDIT_INPUT/'policy-loss-audit-input.json')==EXPECTED['manifest_sha256']
CONFIG={'input':str(AUDIT_INPUT),'model':str(MODEL_DIR),'runtime':str(RUNTIME),'max_seconds':7200}
config_path=CONTROL/'loss-audit.json'
config_path.write_text(json.dumps(CONFIG,indent=2)+'\\n')
print('FROZEN_LOSS_AUDIT',EXPECTED['rows'],'cases',EXPECTED['draws_per_policy'],'draws/policy')
'''
    add('code','EXPECTED='+repr(proof)+'\n'+selection)
    add('code',"""import shlex
command=[sys.executable,'-u',str(CONTROL/'policy_loss_compare.py'),'--config',str(config_path),'--out',str(OUTPUT)]
print(shlex.join(command),flush=True)
with subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1) as child:
    try:
        for line in child.stdout:print(line,end='',flush=True)
        result=child.wait()
    except KeyboardInterrupt:
        child.terminate();raise
if result:raise RuntimeError(f'loss audit failed {result}; partial metrics remain in {OUTPUT}')
""")
    add('code',"""import zipfile
comparison=json.loads((OUTPUT/'comparison.json').read_text())
assert comparison['status']=='complete' and comparison['adapter_tensors_unchanged']
assert not comparison['optimizer_created'] and not comparison['training_performed']
archive=Path('/kaggle/working/gga-policy-loss-comparison.zip')
with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED) as z:
    for path in sorted(OUTPUT.rglob('*.json')):z.write(path,path.relative_to(OUTPUT).as_posix())
print('LOSS_AUDIT_COMPLETE',archive)
""")
    nb={**old,'cells':cells}
    deploy=root/'deploy'
    if deploy.exists() and not refresh:raise FileExistsError('preserve deployment or explicitly refresh before publishing a new version')
    deploy.mkdir(exist_ok=True)
    (deploy/'gga-loss-audit.ipynb').write_text(json.dumps(nb,ensure_ascii=False,indent=1)+'\n',encoding='utf-8')
    meta=json.loads((ROOT/'.tools/kaggle-gga-v1/published-v4/kernel-metadata.json').read_text())
    meta.pop('id_no',None)
    meta.update(id='dannyahn/gga-policy-loss-comparison-v1',title='GGA Policy Loss Comparison V1',code_file='gga-loss-audit.ipynb',
        is_private=True,enable_internet=False,enable_gpu=True,machine_shape='NvidiaRtxPro6000')
    meta['dataset_sources']=[x for x in meta['dataset_sources'] if 'gga-policy258-harness-eval' not in x and 'gga-longtrain-data-v1' not in x]
    meta['dataset_sources'].append('dannyahn/gga-policy-loss-audit-v1/1')
    meta['dataset_sources'].append('dannyahn/gga-loss-audit-wheels-v1/1')
    (deploy/'kernel-metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
    result={'schema':'gga-loss-audit-deployment-v1','kernel':meta['id'],'private':True,'internet':False,
        'optimizer_created':False,'training_performed':False,'max_seconds':7200,'policies':[258,712,713],
        'notebook_sha256':hashlib.sha256((deploy/'gga-loss-audit.ipynb').read_bytes()).hexdigest(),
        'controllers_sha256':{name:hashlib.sha256(text.encode()).hexdigest() for name,text in sources.items()},
        'data_manifest_sha256':proof['manifest_sha256']}
    # The notebook is a public-code artifact even though its run is private.
    if 'KGAT_' in (deploy/'gga-loss-audit.ipynb').read_text(encoding='utf-8'):
        raise ValueError('credential marker in notebook')
    (root/'deployment.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='controllers_sha256'},indent=2))
    return result


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--refresh',action='store_true')
    prepare(parser.parse_args().refresh)
