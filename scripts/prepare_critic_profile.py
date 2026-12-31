"""Repackage the corrected private PPO run for an authorized account.

Credentials stay in DPAPI outside all upload directories. Local assets are
copied with their original bytes/licenses and checked against pinned digests.
"""
import ast
import hashlib
import json
import shutil
import zipfile
from scripts.prepare_critic_ppo import ROOT,sha,dump


def prepare(profile='hyeonsoo15'):
    if not profile.replace('-','').replace('_','').isalnum():raise ValueError('invalid profile')
    out=ROOT/f'.tools/critic-ppo-{profile}-v1'
    if out.exists():raise FileExistsError('preserve prepared source')
    prior=ROOT/'.tools/critic-ppo-v2';d=json.loads((prior/'deployment.json').read_text());cfg=d['config'].copy()
    stage=out/'input';shutil.copytree(ROOT/'.tools/critic-ppo-v1/input',stage)
    oldbaseline=prior/'output/before-pilot.json'
    baseline=json.loads(oldbaseline.read_text())
    if len(baseline)!=4 or any(r['status']!='complete' or r['policy_version']!=1194 for r in baseline):raise ValueError('failed run baseline not complete')
    shutil.copyfile(oldbaseline,stage/'before-pilot-reused.json')
    provenance=json.loads((stage/'provenance.json').read_text());provenance.update(
        prior_failed_run=d['kernel']+'/2',prior_failure='legacy StartupReward rejects disabled zero coefficients; actor never updated',
        reused_baseline_sha256=sha(oldbaseline),reused_baseline_gpu='RTX Pro6000',
        expected_policy_sha256=cfg['initial_trainable_sha256'],
        continuation_scope='1194 unchanged; reuse four fixed development controls, collect all fresh on-policy training')
    dump(stage/'provenance.json',provenance)
    manifest=json.loads((stage/'critic-input-manifest.json').read_text())
    manifest['files_sha256']={p.relative_to(stage).as_posix():sha(p) for p in stage.rglob('*') if p.is_file() and p.name!='critic-input-manifest.json'}
    dump(stage/'critic-input-manifest.json',manifest);cfg['critic_input_sha256']=sha(stage/'critic-input-manifest.json')
    upload=out/'upload';upload.mkdir();archive=upload/'critic-ppo-input.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for path in stage.rglob('*'):
            if path.is_file():z.write(path,path.relative_to(stage).as_posix())
    with zipfile.ZipFile(archive) as z:
        if z.testzip():raise ValueError('Input CRC failed')
    dataset=profile+'/gga-critic-clip-ppo-input-v1';kernel=profile+'/gga-critic-clip-ppo-policy1194'
    dump(upload/'dataset-metadata.json',{'id':dataset,'title':'GGA Critic Clip PPO Policy1194 Input',
        'licenses':[{'name':'other'}],'description':'Private1194 checkpoint and preserved development controls. No credentials. Retain included licenses.'})
    nb=json.loads((prior/'deploy'/d['notebook_name']).read_text())
    c=next(c for c in nb['cells'] if ''.join(c.get('source',[])).startswith('SOURCES = '));text=''.join(c['source'])
    sources=ast.literal_eval(text.splitlines()[0].split(' = ',1)[1])
    for name in ['critic_gameplay.py','critic_ppo_cycle.py']:sources[name]=(ROOT/'kaggle'/name).read_text(encoding='utf-8')
    c['source']=('SOURCES = '+repr(sources)+'\n'+text.split('\n',1)[1]).splitlines(keepends=True)
    c=next(c for c in nb['cells'] if c.get('id')=='branch-sft-config');lines=''.join(c['source']).splitlines()
    lines[0]='CFG='+repr(cfg);lines[1]='ARCHIVE_SHA='+repr(sha(archive));c['source']=[line+'\n' for line in lines]
    for c in nb['cells']:
        if c['cell_type']=='code':compile(''.join(c['source']),c.get('id','cell'),'exec')
    dump(out/'deploy'/d['notebook_name'],nb);shutil.copyfile(out/'deploy'/d['notebook_name'],ROOT/'kaggle'/d['notebook_name'])
    km=json.loads((prior/'deploy/kernel-metadata.json').read_text());km.update(id=kernel,
        dataset_sources=[profile+'/gga-ui-expansion-training-v1',profile+'/gga-ui-expansion-dependencies-v1',dataset],
        competition_sources=['generalist-gaming-agent'])
    dump(out/'deploy/kernel-metadata.json',km)
    for name,source in sources.items():
        p=out/'isolated-controller'/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(source,encoding='utf-8',newline='\n')
    local=json.loads((prior/'startup-config.json').read_text());local.update(cfg,critic_input=str(stage),initial_checkpoint=str(stage/'checkpoint'))
    dump(out/'startup-config.json',local)
    d.update(profile=profile,kernel=kernel,dataset=dataset,config=cfg,notebook_sha256=sha(out/'deploy'/d['notebook_name']),
        upload_directory=str(upload),human_archive_path=str(archive),human_archive_sha256=sha(archive),
        human_manifest_sha256=cfg['critic_input_sha256'],required_datasets=km['dataset_sources'],
        source_files_sha256={n:hashlib.sha256(s.encode()).hexdigest() for n,s in sources.items()},
        source_failure_preserved=str(prior),reused_development_controls=4,
        fixed_zero_startup_tracker=True,scope='private training only, no official submission')
    for k in ['expected_prior_version','expected_version','reused_input_from','smoke_fix']:d.pop(k,None)
    dump(out/'deployment.json',d)
    assets={
        'data':(ROOT/'.tools/ui-expansion-training-v1.zip','gga-ui-expansion-training-v1','a817cf4e10e179ad14e344bc121fc3c26be690c7a5a42650d88b11aca22bba5e'),
        'dependencies':(ROOT/'.tools/ui-expansion-flowkite-v1/ui-expansion-dependencies-v1.zip','gga-ui-expansion-dependencies-v1','c4f6ba1e7a4384902bde2f0e0d2985537f52fe29bbd676f7d00a543db1b09294')}
    plan=[]
    for kind,(source,slug,expected) in assets.items():
        if sha(source)!=expected:raise ValueError('offline source changed: '+kind)
        folder=out/('upload-'+kind);folder.mkdir();shutil.copyfile(source,folder/source.name)
        dump(folder/'dataset-metadata.json',{'id':profile+'/'+slug,'title':'GGA UI Expansion '+kind.title()+' V1',
            'licenses':[{'name':'other'}],'description':'Private authorized project assets. Preserve source-specific licenses. No credentials. SHA256 '+expected})
        plan.append({'asset':kind,'dataset':profile+'/'+slug,'directory':str(folder),'sha256':expected,'filename':source.name})
    dump(out/'offline-upload-plan.json',plan)
    print('CORRECTED_PROFILE_PPO_PREPARED',kernel,'budget',cfg['max_seconds'],'baseline_reused',len(baseline),flush=True)


if __name__=='__main__':prepare()
