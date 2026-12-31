"""Version3 preparation and a clean worker startup/data-loading check."""
import ast
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'.tools/curated-followup-layout-fix-v2'
ORIGINAL=ROOT/'.tools/curated-followup-sft-v1'
OUT=ROOT/'.tools/curated-followup-bootstrap-fix-v3'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def dump(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')


def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    deployment=json.loads((SOURCE/'deployment.json').read_text())
    nb=json.loads((SOURCE/'deploy'/deployment['notebook_name']).read_text())
    cell=next(c for c in nb['cells'] if ''.join(c['source']).startswith('SOURCES = '))
    code=''.join(cell['source']);sources=ast.literal_eval(code.splitlines()[0].split(' = ',1)[1])
    sources['curated_followup_cycle.py']=(ROOT/'kaggle/curated_followup_cycle.py').read_text(encoding='utf-8')
    cell['source']=('SOURCES = '+repr(sources)+'\n'+code.split('\n',1)[1]).splitlines(keepends=True)
    for c in nb['cells']:
        if c['cell_type']=='code':compile(''.join(c['source']),c.get('id','cell'),'exec')
    deploy=OUT/'deploy';deploy.mkdir(exist_ok=True);target=deploy/deployment['notebook_name'];dump(target,nb)
    for name in ['kernel-metadata.json']:shutil.copyfile(SOURCE/'deploy'/name,deploy/name)
    for name in ['selection.json','dataset-upload.json','configuration-cell-test.json','kaggle-layout-check.json']:
        shutil.copyfile(SOURCE/name,OUT/name)
    deployment.update(notebook_sha256=sha(target),source_files_sha256={n:hashlib.sha256(s.encode()).hexdigest() for n,s in sources.items()},
        retry_of={'kernel':deployment['kernel'],'version':2,'observed_status':'ERROR','sft_optimizer_steps':0},
        repair='Initialize the configured runtime before training imports; verify exact script in a clean torchrun child.')
    dump(OUT/'deployment.json',deployment)
    (ROOT/'kaggle/curated_followup_sft.ipynb').write_bytes(target.read_bytes())
    controller=OUT/'isolated-controller';controller.mkdir(exist_ok=True)
    for name,source in sources.items():
        path=controller/name;path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(source,encoding='utf-8',newline='\n')
    cfg=dict(deployment['config']);cfg.update(runtime=str(ROOT/'.tools/ui-expansion-training-v1/game-runtime'),
        retention_data=str(ROOT/'.tools/ui-expansion-training-v1/data'),
        curated_data=str(ROOT/'human_play/sft/curated-learning-v3'),opponent_data=str(ORIGINAL/'opponent'),
        rehearsal_data=str(ROOT/'.tools/human-input-repair-v1/rehearsal'))
    config=OUT/'startup-config.json';dump(config,cfg)
    output=OUT/'startup-check-output'
    attempt=1
    while output.exists():
        attempt+=1;output=OUT/f'startup-check-output-{attempt}'
    env=os.environ.copy()
    for name in ['PYTHONPATH','PYTHONHOME','GGA_HARNESS_ROOT']:env.pop(name,None)
    env['USE_LIBUV']='0'
    command=[sys.executable,'-X','utf8','-m','torch.distributed.run','--standalone','--nproc_per_node=1',
        '--rdzv_conf','use_libuv=0',str(controller/'curated_followup_cycle.py'),
        '--config',str(config),'--out',str(output),'--startup-check']
    with (OUT/'startup-command.log').open('w',encoding='utf-8') as log:
        result=subprocess.run(command,cwd=OUT,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=240)
    launcher='torchrun';worker_command=None
    if result.returncode and os.name=='nt' and 'use_libuv was requested' in (OUT/'startup-command.log').read_text(encoding='utf-8'):
        # This Windows Torch cannot start its rendezvous store. Preserve that
        # failure and exercise the identical worker entrypoint in a fresh
        # interpreter without the local-only launcher. Linux launch is unchanged.
        launcher='fresh direct worker; Windows rendezvous lacks libuv'
        env.update(RANK='0',WORLD_SIZE='1',LOCAL_RANK='0')
        worker_command=[sys.executable,'-X','utf8',str(controller/'curated_followup_cycle.py'),
            '--config',str(config),'--out',str(output),'--startup-check']
        with (OUT/'startup-worker.log').open('w',encoding='utf-8') as log:
            result=subprocess.run(worker_command,cwd=OUT,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=240)
    if result.returncode:raise RuntimeError('clean worker startup failed; no GPU retry submitted; see startup logs')
    proof=json.loads((output/'startup-check.json').read_text())
    if not proof['passed'] or proof['records']!=4961 or proof['validation_rows']!=157:
        raise ValueError('startup/data count verification failed')
    dump(OUT/'startup-command-check.json',{**proof,'returncode':result.returncode,
        'notebook_sha256':sha(target),'entrypoint_sha256':sha(controller/'curated_followup_cycle.py'),
        'fresh_process':True,'workspace_pythonpath_removed':True,'torchrun_command':command,
        'local_launcher':launcher,'direct_worker_command':worker_command,
        'GPU_distributed_launcher_verified_locally':False,'Linux_GPU_command_changed':False})
    print('CLEAN_WORKER_STARTUP_VERIFIED',proof,flush=True)


if __name__=='__main__':prepare()
