"""Make the already-tested workflow self-contained under flowkite Inputs."""
import copy
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'.tools/ui-expansion-flowkite-v1'


def code(text):return {'cell_type':'code','execution_count':None,'outputs':[],'metadata':{},'source':text.splitlines(keepends=True)}


def main():
    package=json.loads((OUT/'dependencies-package.json').read_text())
    original=json.loads((ROOT/'.tools/ui-expansion-kaggle-v1/deploy/ui-expansion-policy1110.ipynb').read_text(encoding='utf-8'))
    bootstrap="""
# Verify the isolated account's dependency Input, unfolded or one ZIP.
import hashlib,zipfile
DEPENDENCY_MANIFEST_SHA=__MANIFEST__
DEPENDENCY_ZIP_SHA=__ZIP__
markers=[p for p in INPUT_ROOT.rglob('flowkite-dependencies.json')
         if hashlib.sha256(p.read_bytes()).hexdigest()==DEPENDENCY_MANIFEST_SHA]
if markers:
    assert len(markers)==1,markers
    DEPENDENCY_ROOT=markers[0].parent
else:
    archives=[p for p in INPUT_ROOT.rglob('ui-expansion-dependencies-v1.zip')
              if hashlib.sha256(p.read_bytes()).hexdigest()==DEPENDENCY_ZIP_SHA]
    assert len(archives)==1,'Attach flowkite/gga-ui-expansion-dependencies-v1'
    DEPENDENCY_ROOT=WORK/'verified-dependencies'
    assert not DEPENDENCY_ROOT.exists(),'Use a fresh working directory'
    DEPENDENCY_ROOT.mkdir(parents=True)
    with zipfile.ZipFile(archives[0]) as z:
        assert sum(i.file_size for i in z.infolist())<=4*1024**3
        for item in z.infolist():
            target=(DEPENDENCY_ROOT/item.filename).resolve()
            assert target.is_relative_to(DEPENDENCY_ROOT.resolve()),'Unsafe dependency archive path'
            assert ((item.external_attr>>16)&0o170000)!=0o120000,'Symlink in dependency archive'
        z.extractall(DEPENDENCY_ROOT)
assert hashlib.sha256((DEPENDENCY_ROOT/'flowkite-dependencies.json').read_bytes()).hexdigest()==DEPENDENCY_MANIFEST_SHA
DEPENDENCY_CERT=json.loads((DEPENDENCY_ROOT/'flowkite-dependencies.json').read_text())
for name,expected in DEPENDENCY_CERT['files_sha256'].items():
    path=(DEPENDENCY_ROOT/name).resolve()
    assert path.is_relative_to(DEPENDENCY_ROOT.resolve()) and path.is_file(),name
    assert hashlib.sha256(path.read_bytes()).hexdigest()==expected,name
print('FLOWKITE_OFFLINE_ASSETS_VERIFIED',len(DEPENDENCY_CERT['files_sha256']))
WHEEL_DIRS=[DEPENDENCY_ROOT/'host-wheels']
""".replace('__MANIFEST__',repr(package['manifest_sha256'])).replace('__ZIP__',repr(package['sha256']))
    cells=[]
    for cell in original['cells']:
        c=copy.deepcopy(cell);text=''.join(c['source'])
        if c['cell_type']=='code':c.update(outputs=[],execution_count=None)
        if text.startswith('SOURCES = '):
            import ast
            sources=ast.literal_eval(text.split('\n',1)[0].split(' = ',1)[1])
            sources['game_pipeline.py']=(ROOT/'kaggle/game_pipeline.py').read_text(encoding='utf-8')
            text='SOURCES = '+repr(sources)+'\n'+text.split('\n',1)[1]
            c=code(text)
        if 'SESSION_START=time.time()' in text:
            text=text.replace('INSTALL_MISSING_DEPENDENCIES = False','INSTALL_MISSING_DEPENDENCIES = True')
            c=code(text);cells.extend([c,code("if not CPU_PREFLIGHT_ONLY:\n    import torch\n    assert torch.cuda.is_available(), 'RTX Pro 6000 required'\n    device_name=torch.cuda.get_device_name(0)\n    print('ALLOCATED_GPU',device_name,flush=True)\n    assert 'RTX PRO 6000' in device_name.upper(), 'Requested RTX Pro 6000; allocated '+device_name\n"),code(bootstrap)]);continue
        if text.startswith('FROZEN_WHEELS='):
            text=text.replace('INPUT_ROOT.rglob','DEPENDENCY_ROOT.rglob')
            text=text.replace("if any(package_metadata.version(name)!=expected for name,expected in FROZEN_WHEELS['versions'].items()):",
                              "def installed_version(name):\n    try:return package_metadata.version(name)\n    except package_metadata.PackageNotFoundError:return None\nif any(installed_version(name)!=expected for name,expected in FROZEN_WHEELS['versions'].items()):")
            c=code(text)
        elif '# Resolve this complete bundle' in text:
            prefix,suffix=text.split('# Resolve this complete bundle',1)
            c=code(prefix.replace('INPUT_ROOT','DEPENDENCY_ROOT')+'# Resolve this complete bundle'+suffix)
        elif 'CHECKPOINT_PIN =' in text:
            text=text.replace("INPUT_ROOT.rglob('policy.json')","DEPENDENCY_ROOT.rglob('policy.json')")
            text=text.replace("INPUT_ROOT.rglob('perception-input.json')","DEPENDENCY_ROOT.rglob('perception-input.json')")
            text=text.replace('input_root=str(INPUT_ROOT)','input_root=str(DEPENDENCY_ROOT)')
            c=code(text)
        cells.append(c)
    nb={**original,'cells':cells}
    base=json.loads((ROOT/'.tools/ui-expansion-kaggle-v1/deploy/kernel-metadata.json').read_text())
    base.update(id='flowkite/gga-ui-expansion-policy1110-sft',title='GGA UI Expansion Policy1110 SFT',
                dataset_sources=['flowkite/gga-ui-expansion-training-v1','flowkite/gga-ui-expansion-dependencies-v1'],
                kernel_sources=[],competition_sources=[])
    for variant in ['deploy','cpu-preflight']:
        folder=OUT/variant;folder.mkdir(parents=True,exist_ok=True);value=copy.deepcopy(nb);meta=copy.deepcopy(base)
        if variant=='cpu-preflight':
            meta.update(id='flowkite/gga-ui-expansion-cpu-preflight',title='GGA UI Expansion CPU Preflight',enable_gpu=False)
            meta.pop('machine_shape',None)
            for c in value['cells']:c['source']=[s.replace('CPU_PREFLIGHT_ONLY = False','CPU_PREFLIGHT_ONLY = True') for s in c['source']]
        else:
            # Competition-linked notebooks are eligible for the competition GPU.
            meta['competition_sources']=['generalist-gaming-agent']
        for i,c in enumerate(value['cells']):
            c['id']='flowkite-ui-'+str(i)
            if c['cell_type']=='code':compile(''.join(c['source']),str(i),'exec')
        (folder/'ui-expansion-policy1110.ipynb').write_text(json.dumps(value,ensure_ascii=False,indent=1)+'\n',encoding='utf-8')
        (folder/'kernel-metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
    (ROOT/'kaggle/ui_expansion_flowkite.ipynb').write_text(json.dumps(nb,ensure_ascii=False,indent=1)+'\n',encoding='utf-8')
    print(json.dumps({'kernel':base['id'],'datasets':base['dataset_sources'],'initial_policy':1110,'train_games':37,'eval_games':38,'before_episodes':76,'after_episodes':76,'max_hours':11,'internet':False}))


if __name__=='__main__':main()
