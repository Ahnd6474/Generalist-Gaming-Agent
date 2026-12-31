"""Resume the verified1201 actor/optimizer after an optional-audit failure."""
import ast
import hashlib
import json
import shutil
import zipfile
from scripts.prepare_critic_ppo import ROOT,sha,dump


def prepare():
    from human_play.paths import configure_runtime,RUNTIME
    configure_runtime()
    import sys
    sys.path.insert(0,str(RUNTIME))
    from critic_ppo_cycle import verify_resume_checkpoint
    prior=ROOT/'.tools/critic-ppo-hyeonsoo15-v2';out=ROOT/'.tools/critic-ppo-hyeonsoo15-v3'
    if out.exists():raise FileExistsError('preserve resume deployment')
    current=prior/'output/checkpoints/cycle-4';best=prior/'output/checkpoints/pilot-selected'
    c=verify_resume_checkpoint(current);b=verify_resume_checkpoint(best)
    if c['policy']!=1201 or b['policy']!=1195:raise ValueError('unexpected saved policies')
    d=json.loads((prior/'deployment.json').read_text());cfg=d['config'].copy()
    cfg.update(max_seconds=12600,resume_evaluate_first=True)
    stage=out/'input';shutil.copytree(ROOT/'.tools/critic-ppo-hyeonsoo15-v1/input',stage)
    shutil.copytree(current,stage/'resume');shutil.copytree(best,stage/'carried-best')
    provenance=json.loads((stage/'provenance.json').read_text());provenance.update(
        resume_from='hyeonsoo15/gga-critic-clip-ppo-policy1194/2',resume_policy=1201,
        resume_trainable_sha256=c['digest'],resume_checkpoint_manifest_sha256=sha(current/'checkpoint.json'),
        best_policy=1195,best_trainable_sha256=b['digest'],
        previous_error='KeyError cost_cap in optional controlled-clock branch audit',
        observed_main_optimizer_steps=22,saved_main_optimizer_steps=16,
        unsaved_main_steps_not_recovered=6,
        maximum_prior_session_seconds=4262,new_maximum_seconds=12600,
        recovery='fresh on-policy collection from1201; no reuse of discarded or unsaved policy experience')
    dump(stage/'provenance.json',provenance)
    manifest=json.loads((stage/'critic-input-manifest.json').read_text())
    manifest['files_sha256']={p.relative_to(stage).as_posix():sha(p) for p in stage.rglob('*') if p.is_file() and p.name!='critic-input-manifest.json'}
    manifest['resume_policy']=1201
    dump(stage/'critic-input-manifest.json',manifest);cfg['critic_input_sha256']=sha(stage/'critic-input-manifest.json')
    upload=out/'upload';upload.mkdir();archive=upload/'critic-ppo-input.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for p in stage.rglob('*'):
            if p.is_file():z.write(p,p.relative_to(stage).as_posix())
    with zipfile.ZipFile(archive) as z:
        if z.testzip():raise ValueError('resume Input CRC failed')
    dataset='hyeonsoo15/gga-mc-ppo-resume1201-v1'
    dump(upload/'dataset-metadata.json',{'id':dataset,'title':'GGA MC PPO Resume1201 V1',
        'licenses':[{'name':'other'}],'description':'Private verified1201 actor/optimizer/critic and best1195. Original1194 base retained. No credentials.'})
    nb=json.loads((prior/'deploy'/d['notebook_name']).read_text())
    cell=next(c for c in nb['cells'] if ''.join(c.get('source',[])).startswith('SOURCES = '));text=''.join(cell['source'])
    sources=ast.literal_eval(text.splitlines()[0].split(' = ',1)[1])
    sources['critic_ppo_cycle.py']=(ROOT/'kaggle/critic_ppo_cycle.py').read_text(encoding='utf-8')
    cell['source']=('SOURCES = '+repr(sources)+'\n'+text.split('\n',1)[1]).splitlines(keepends=True)
    for cell in nb['cells']:
        if cell['cell_type']!='code':continue
        text=''.join(cell['source'])
        if cell.get('id')=='branch-sft-config':
            lines=text.splitlines();lines[0]='CFG='+repr(cfg);lines[1]='ARCHIVE_SHA='+repr(sha(archive));text='\n'.join(lines)+'\n'
            text=text.replace("CONFIG=CONTROL/", "RESUME_CHECKPOINT=CRITIC_INPUT/'resume'\nCFG.update(resume_checkpoint=str(RESUME_CHECKPOINT),carried_best_checkpoint=str(CRITIC_INPUT/'carried-best'))\nCONFIG=CONTROL/")
        if cell.get('id')=='branch-sft-setup-1':text=text.replace('MAX_SECONDS = 17100','MAX_SECONDS = 12600')
        compile(text,cell.get('id','cell'),'exec');cell.update(source=text.splitlines(keepends=True),outputs=[],execution_count=None)
    nb['cells'][0]['source']=['# MC PPO-Clip: resume policy1201\n',
        'Resume verified actor/optimizer/RNG/critic; preserve best1195. Fix optional fork config and save actor before audits. Competition-linked RTX Pro6000, Internet OFF.\n']
    dump(out/'deploy'/d['notebook_name'],nb);shutil.copyfile(out/'deploy'/d['notebook_name'],ROOT/'kaggle'/d['notebook_name'])
    metadata=json.loads((prior/'deploy/kernel-metadata.json').read_text())
    metadata['dataset_sources']=[s if s!=d['dataset'] else dataset for s in metadata['dataset_sources']]
    dump(out/'deploy/kernel-metadata.json',metadata)
    for name,source in sources.items():
        p=out/'isolated-controller'/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(source,encoding='utf-8',newline='\n')
    local=json.loads((prior/'startup-config.json').read_text());local.update(cfg,critic_input=str(stage),
        initial_checkpoint=str(stage/'checkpoint'),resume_checkpoint=str(stage/'resume'),carried_best_checkpoint=str(stage/'carried-best'))
    dump(out/'startup-config.json',local)
    d.update(dataset=dataset,config=cfg,upload_directory=str(upload),human_archive_path=str(archive),
        human_archive_sha256=sha(archive),human_manifest_sha256=cfg['critic_input_sha256'],
        notebook_sha256=sha(out/'deploy'/d['notebook_name']),
        source_files_sha256={n:hashlib.sha256(s.encode()).hexdigest() for n,s in sources.items()},
        expected_prior_version=2,expected_version=3,resume_policy=1201,
        required_datasets=metadata['dataset_sources'],source_failure_preserved=str(prior),
        fixed_cost_cap=True,actor_checkpoint_before_optional_audit=True,selected_advantage='mc')
    dump(out/'deployment.json',d)
    print('MC_PPO_RESUME_PREPARED',archive.stat().st_size,'bytes','1201 -> fresh on-policy','max_seconds',cfg['max_seconds'],flush=True)


if __name__=='__main__':prepare()
