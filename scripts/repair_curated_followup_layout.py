"""Prepare version2 without changing data, model or failed version1 records."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import time

from human_play.paths import ROOT,configure_runtime
configure_runtime()
from scripts.prepare_curated_followup import OUT as SOURCE,CURATED,render,dump,sha
from followup_input import prepare_input

OUT=ROOT/'.tools/curated-followup-layout-fix-v2'


def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    source=json.loads((SOURCE/'deployment.json').read_text())
    selection=json.loads((SOURCE/'selection.json').read_text())
    cfg=source['config']
    nb,sources=render(cfg,selection,sha(SOURCE/'input/followup-input-manifest.json'),source['human_archive_sha256'])
    deploy=OUT/'deploy';deploy.mkdir(exist_ok=True);target=deploy/source['notebook_name'];dump(target,nb)
    shutil.copyfile(SOURCE/'deploy/kernel-metadata.json',deploy/'kernel-metadata.json')
    for name in ['selection.json','dataset-upload.json']:
        shutil.copyfile(SOURCE/name,OUT/name)
    deployment={**source,'notebook_sha256':sha(target),'input_directory':str(SOURCE/'input'),
        'source_files_sha256':{n:hashlib.sha256(text.encode()).hexdigest() for n,text in sources.items()},
        'retry_of':{'kernel':source['kernel'],'version':1,'observed_status':'ERROR','sft_optimizer_steps':0},
        'repair':'Kaggle automatically expands nested ZIP; verify pinned inner manifests/files instead of requiring the ZIP bytes'}
    dump(OUT/'deployment.json',deployment)
    (ROOT/'kaggle/curated_followup_sft.ipynb').write_bytes(target.read_bytes())
    # Recreate the API-observed expanded layout with read-only hardlinks to the
    # preserved local files. Every simulated path stays under this new root.
    simulated=OUT/'kaggle-input-layout';simulated.mkdir(exist_ok=True)
    for folder,destination in [(SOURCE/'input',simulated),(CURATED,simulated/'curated-learning-v3')]:
        for path in folder.rglob('*'):
            if not path.is_file() or path.name=='curated-learning-v3.zip':continue
            dest=destination/path.relative_to(folder);dest.parent.mkdir(parents=True,exist_ok=True)
            if not dest.exists():os.link(path,dest)
    curated,proof=prepare_input(simulated,OUT/'simulation-work',cfg['curated_manifest_sha256'])
    assert proof['representation']=='kaggle-expanded-folder' and not proof['verification_bypassed']
    dump(OUT/'kaggle-layout-check.json',proof)
    cell=next(''.join(c['source']) for c in nb['cells'] if c.get('id')=='branch-sft-config')
    work=OUT/'configuration-cell-test';control=work/'controller';control.mkdir(parents=True,exist_ok=True)
    from multigame_data import unpack
    namespace={'INPUT_ROOT':simulated,'WORK':work,'CONTROL':control,'sha':sha,'dump':dump,'unpack':unpack,
        'json':json,'Path':Path,'MODEL_DIR':ROOT/'.tools/grounded-resume-source-v1/source/checkpoints/sft-final',
        'RUNTIME':ROOT/'.tools/ui-expansion-training-v1/game-runtime','DEPENDENCY_ROOT':simulated,
        'BUNDLE_ROOT':ROOT/'.tools/ui-expansion-training-v1','SESSION_START':time.time()}
    exec(compile(cell[cell.index('CFG='):],'actual-notebook-config','exec'),namespace)
    assert namespace['CFG']['selected_policy']==1110 and Path(namespace['CFG']['curated_data'])==curated
    dump(OUT/'configuration-cell-test.json',{'passed':True,'actual_notebook_config_executed':True,
        'selected_policy':1110,'ppo_enabled':False,'input_representation':proof['representation'],
        'gpu_model_loaded':False,'scope':'exact changed notebook configuration cell, not the offline setup or GPU training'})
    print('REPAIRED_LAYOUT_READY',proof,flush=True)


if __name__=='__main__':prepare()
