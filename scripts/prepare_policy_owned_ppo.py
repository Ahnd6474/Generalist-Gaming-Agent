"""New action-ownership epoch: preserve source1212, use no old solver outcomes."""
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
    prior=ROOT/'.tools/critic-ppo-hyeonsoo15-v3';out=ROOT/'.tools/policy-owned-ppo-v1'
    if out.exists():raise FileExistsError('preserve action-policy experiment')
    latest=json.loads((prior/'output/latest.json').read_text());checkpoint=prior/'output'/latest['checkpoint']
    source=verify_resume_checkpoint(checkpoint)
    if source['policy']!=1212:raise ValueError('expected preserved1212 source')
    d=json.loads((prior/'deployment.json').read_text());cfg=d['config'].copy()
    cfg.update(selected_policy=1212,initial_trainable_sha256=source['digest'],action_policy='model-owned-actions-v1',
        preserve_automatic_controllers=False,max_seconds=7200,evaluation_reserve_seconds=4500,
        rehearsal_rows=0,rehearsal_coefficient=0,branch_audit_enabled=False,
        train_seed=5501000,sampling_seed=5503000,sentinel_seed=5505001,sentinel_sampling_seed=5507000,
        sealed_seed=5509001,sealed_sampling_seed=5510000,resume_evaluate_first=True)
    stage=out/'input';shutil.copytree(checkpoint,stage/'checkpoint')
    dump(stage/'baseline.json',[])
    dump(stage/'provenance.json',{'source_kernel':d['kernel']+'/3','source_policy':source['policy'],
        'source_trainable_sha256':source['digest'],'source_checkpoint_sha256':sha(checkpoint/'checkpoint.json'),
        'historical_controller_assisted_weights':True,'source_actor_steps':latest['actor_optimizer_steps'],
        'source_main_ppo_steps':latest['actor_optimizer_steps']-4,'new_action_policy':cfg['action_policy'],
        'old_scores_comparable':False,'new_baseline':'fresh four-game model-owned development panel before updates',
        'rehearsal':'disabled; old prompts/teacher labels have not been audited for this action policy',
        'automatic_decisions_removed':['card matching','target choice/aim leases','paddle steering','maze solving','coordinate snapping','fire extension']})
    manifest={'schema':'gga-critic-ppo-input-v1','policy':source['policy'],'policy_digest':source['digest'],
        'files_sha256':{p.relative_to(stage).as_posix():sha(p) for p in stage.rglob('*') if p.is_file()}}
    dump(stage/'critic-input-manifest.json',manifest);cfg['critic_input_sha256']=sha(stage/'critic-input-manifest.json')
    upload=out/'upload';upload.mkdir();archive=upload/'critic-ppo-input.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for p in stage.rglob('*'):
            if p.is_file():z.write(p,p.relative_to(stage).as_posix())
    with zipfile.ZipFile(archive) as z:
        if z.testzip():raise ValueError('Input CRC failed')
    dataset='hyeonsoo15/gga-model-owned-policy1212-v1'
    dump(upload/'dataset-metadata.json',{'id':dataset,'title':'GGA Model Owned Policy1212 V1',
        'licenses':[{'name':'other'}],'description':'Private source checkpoint for model-owned action evaluation/PPO. Historical solver-assisted weights are explicitly identified; no credentials.'})
    nb=json.loads((prior/'deploy'/d['notebook_name']).read_text())
    c=next(c for c in nb['cells'] if ''.join(c.get('source',[])).startswith('SOURCES = '));text=''.join(c['source'])
    sources=ast.literal_eval(text.splitlines()[0].split(' = ',1)[1])
    changed=['policy_owned_harness.py','skill_runtime.py','agent_runtime.py','ui_grounding.py','pipeline_common.py','critic_gameplay.py',
        'critic_ppo_cycle.py','branch_rollout.py','official_agent.py']
    for name in changed:sources[name]=(ROOT/'kaggle'/name).read_text(encoding='utf-8')
    c['source']=('SOURCES = '+repr(sources)+'\n'+text.split('\n',1)[1]).splitlines(keepends=True)
    for c in nb['cells']:
        if c['cell_type']!='code':continue
        text=''.join(c['source'])
        if c.get('id')=='branch-sft-config':
            lines=text.splitlines();lines[0]='CFG='+repr(cfg);lines[1]='ARCHIVE_SHA='+repr(sha(archive));text='\n'.join(lines)+'\n'
            text=text.replace("RESUME_CHECKPOINT=CRITIC_INPUT/'resume'","RESUME_CHECKPOINT=CRITIC_INPUT/'checkpoint'")
            text=text.replace("CFG.update(resume_checkpoint=str(RESUME_CHECKPOINT),carried_best_checkpoint=str(CRITIC_INPUT/'carried-best'))",
                "CFG.update(resume_checkpoint=str(RESUME_CHECKPOINT));CFG.pop('carried_best_checkpoint',None)")
        if c.get('id')=='branch-sft-setup-1':text=text.replace('MAX_SECONDS = 12600','MAX_SECONDS = 7200')
        compile(text,c.get('id','cell'),'exec');c.update(source=text.splitlines(keepends=True),outputs=[],execution_count=None)
    nb['cells'][0]['source']=['# Model-owned actions: source policy1212\n',
        'General observation, explicit notes and model-authored programs remain. No hand-coded game-solving controllers, implicit aim/snap, action leases or hold extension. New clean baseline; old solver-assisted scores are not comparable.\n']
    dump(out/'deploy'/d['notebook_name'],nb);shutil.copyfile(out/'deploy'/d['notebook_name'],ROOT/'kaggle'/d['notebook_name'])
    metadata=json.loads((prior/'deploy/kernel-metadata.json').read_text())
    metadata['dataset_sources']=[s if s!=d['dataset'] else dataset for s in metadata['dataset_sources']]
    dump(out/'deploy/kernel-metadata.json',metadata)
    for name,text in sources.items():
        p=out/'isolated-controller'/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(text,encoding='utf-8',newline='\n')
    local=json.loads((prior/'startup-config.json').read_text());local.update(cfg,critic_input=str(stage),
        initial_checkpoint=str(stage/'checkpoint'),resume_checkpoint=str(stage/'checkpoint'))
    local.pop('carried_best_checkpoint',None);dump(out/'startup-config.json',local)
    d.update(config=cfg,dataset=dataset,upload_directory=str(upload),human_archive_path=str(archive),human_archive_sha256=sha(archive),
        human_manifest_sha256=cfg['critic_input_sha256'],notebook_sha256=sha(out/'deploy'/d['notebook_name']),
        source_files_sha256={n:hashlib.sha256(s.encode()).hexdigest() for n,s in sources.items()},
        expected_prior_version=3,expected_version=4,resume_policy=1212,required_datasets=metadata['dataset_sources'],
        action_policy=cfg['action_policy'],source_failure_preserved=str(prior),old_scores_comparable=False)
    dump(out/'deployment.json',d);print('MODEL_OWNED_PPO_PREPARED',source['policy'],archive.stat().st_size,'bytes',flush=True)


if __name__=='__main__':prepare()
