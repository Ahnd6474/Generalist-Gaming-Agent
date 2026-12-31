"""Resume at the first SFT update; preserve the completed24-case selection/MSE."""
import copy
import hashlib
import json
from pathlib import Path
import shutil
import sys
import zipfile

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.prepare_critic_ppo import sha,dump
from scripts.notebook_source_archive import embedded_sources,pack
OUT=ROOT/'.tools/repair-learning-v2'

def prepare():
    if (OUT/'launch-intent.json').exists():raise ValueError('submitted recovery is immutable')
    old=ROOT/'.tools/repair-learning-v1';d=copy.deepcopy(json.loads((old/'deployment.json').read_text()))
    cfg=copy.deepcopy(d['config']);cfg['reuse_completed_repair_stages']=True
    stage=OUT/'input';shutil.copytree(old/'input',stage,dirs_exist_ok=True)
    reused=stage/'completed';reused.mkdir(exist_ok=True)
    names=['select-policy1215.json','select-policy1227.json','model-selection.json','target-motion-mse-training.json']
    for name in names:shutil.copyfile(old/'output'/name,reused/name)
    checkpoint=json.loads((old/'output/latest.json').read_text())
    source=json.loads((stage/'policy1227/policy.json').read_text())
    if checkpoint['weights_sha256']!=source['trainable_sha256']:raise ValueError('source actor was updated; cannot reuse bootstrap boundary')
    mse=json.loads((reused/'target-motion-mse-training.json').read_text())
    base=mse['before']['mse']+.0005*mse['before']['safe_bce']
    if min(r['mse']+.0005*r['safe_bce'] for r in mse['history'])<base:raise ValueError('need learned head artifact, not initial head')
    cert={'schema':'gga-repair-completed-stage-reuse-v1','source':'dannyahn/gga-repair-sft-mse-ppo/1',
        'source_session_id':390025955,'source_actor_sha256':source['trainable_sha256'],
        'retained_motion_head_sha256':sha(stage/'policy1227/target_motion_head.safetensors'),
        'selection_cases':24,'SFT_optimizer_steps':0,'PPO_optimizer_steps':0,
        'files_sha256':{name:sha(reused/name) for name in names},
        'change_scope':'file rendezvous and reuse one single-rank SFT context; acting harness/rewards/splits unchanged'}
    dump(reused/'reuse.json',cert);cfg['completed_repair_sha256']=sha(reused/'reuse.json')
    manifest={'schema':'gga-critic-ppo-input-v1','policy':1215,
        'policy_digest':json.loads((stage/'checkpoint/policy.json').read_text())['trainable_sha256'],
        'files_sha256':{p.relative_to(stage).as_posix():sha(p) for p in stage.rglob('*')
                        if p.is_file() and p.name!='critic-input-manifest.json'}}
    dump(stage/'critic-input-manifest.json',manifest);cfg['critic_input_sha256']=sha(stage/'critic-input-manifest.json')
    upload=OUT/'upload';upload.mkdir(exist_ok=True);archive=upload/'critic-ppo-input.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for p in stage.rglob('*'):
            if p.is_file():z.write(p,p.relative_to(stage).as_posix())
    dataset='dannyahn/gga-repair-learning-resume-v2'
    dump(upload/'dataset-metadata.json',{'id':dataset,'title':'GGA Repair Learning Resume V2',
        'licenses':[{'name':'other'}],'description':'Original input plus completed24-case model selection and proven retained MSE head. Resume first SFT; no teacher/PPO data relabeling.'})
    nb=json.loads((old/'deploy'/d['notebook_name']).read_text());sources=embedded_sources(nb)
    sources['repair_learning_cycle.py']=(ROOT/'kaggle/repair_learning_cycle.py').read_text(encoding='utf-8')
    cell=next(c for c in nb['cells'] if ''.join(c.get('source',[])).startswith('SOURCES = '))
    text=''.join(cell['source']);tail=text[text.index('for name,content in SOURCES.items():'):]
    cell['source']=('SOURCES = '+repr(sources)+'\n'+tail).splitlines(keepends=True)
    cell=next(c for c in nb['cells'] if c.get('id')=='branch-sft-config')
    lines=''.join(cell['source']).splitlines()
    lines=[('CFG='+repr(cfg)) if l.startswith('CFG=') else ('ARCHIVE_SHA='+repr(sha(archive))) if l.startswith('ARCHIVE_SHA=') else l for l in lines]
    cell['source']=[l+'\n' for l in lines]
    nb['cells'][0]['source']=['# Repaired SFT initialization; reuse completed policy selection and MSE\n',
        'Policy1227 selected from24 paired cases. Original head retained by validation. Resume first SFT, then branch/tool correction and74-case×2 PPO.\n']
    nb=pack(nb)
    for c in nb['cells']:
        if c['cell_type']=='code':compile(''.join(c['source']),c.get('id','cell'),'exec');c.update(outputs=[],execution_count=None)
    dump(OUT/'deploy'/d['notebook_name'],nb);shutil.copyfile(OUT/'deploy'/d['notebook_name'],ROOT/'kaggle'/d['notebook_name'])
    meta=json.loads((old/'deploy/kernel-metadata.json').read_text())
    meta['dataset_sources']=[dataset if n==d['dataset'] else n for n in meta['dataset_sources']]
    dump(OUT/'deploy/kernel-metadata.json',meta)
    for name,content in sources.items():
        path=OUT/'isolated-controller'/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_text(content,encoding='utf-8',newline='\n')
    local=json.loads((old/'startup-config.json').read_text());local.update(cfg)
    local.update(critic_input=str(stage),initial_checkpoint=str(stage/'checkpoint'),outcome_input=str(stage))
    dump(OUT/'startup-config.json',local)
    d.update(config=cfg,dataset=dataset,upload_directory=str(upload),human_archive_path=str(archive),
        human_archive_sha256=sha(archive),human_manifest_sha256=cfg['critic_input_sha256'],
        notebook_sha256=sha(OUT/'deploy'/d['notebook_name']),
        source_files_sha256={n:hashlib.sha256(s.encode()).hexdigest() for n,s in sources.items()},
        required_datasets=meta['dataset_sources'],expected_prior_version=1,expected_version=2,prepared_only=True,
        model_selection_reused=True,selected_source_policy=1227,MSE_reused=True,SFT_steps_reused=0)
    for k in ['submitted_at','submitted_version','submitted_url','session_id']:d.pop(k,None)
    dump(OUT/'deployment.json',d);dump(OUT/'recovery-proof.json',cert)
    print('REPAIR_SFT_RECOVERY_PREPARED',archive.stat().st_size,'bytes; selected1227; reuse24cases/MSE; zeroSFTupdates')

if __name__=='__main__':prepare()
