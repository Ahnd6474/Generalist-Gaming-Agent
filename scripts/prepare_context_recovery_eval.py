"""Pin policy1194 and its old controls for a read-only context recovery test."""
import ast
import copy
import hashlib
import json
from pathlib import Path
import shutil
import sys
import zipfile

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
OLD=ROOT/'.tools/realtime-repair-resume-v2';OUT=ROOT/'.tools/context-recovery-v1'
KERNEL='flowkite/gga-context-recovery-policy1194';DATASET='flowkite/gga-context-recovery-policy1194-v1'


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,v):
    p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')


def prepare():
    if (OUT/'deployment.json').exists():raise FileExistsError('preserve pinned context recovery experiment')
    prior=json.loads((OLD/'deployment.json').read_text());oldcfg=json.loads((OLD/'startup-config.json').read_text())
    cfg=copy.deepcopy(prior['config']);cfg.update(training_stage='evaluate',max_seconds=2700,cycles=0,
        warmup_epochs=0,selected_policy=1194,ppo_enabled=False,initial_trainable_sha256=None)
    baseline=json.loads((OLD/'output/after.json').read_text())+json.loads((OLD/'output/focused/comparison.json').read_text())['after']
    cases=[]
    for seed in [3425204,3425205,3425101,3425201,3425202,3425203]:
        cases.append(dict(game='general_target_v1',seed=seed,seconds=60,
            sampling_seed=3427007 if seed==3425101 else 3428005+seed-3425201))
    for game in ['general_memory_v1','asteroid_capitalist','blarglike','cavebots','off_line']:
        cases.append(dict(game=game,seed=3425101,seconds=60,sampling_seed=3427000+cfg['eval_games'].index(game)))
    cfg.update(recovery_cases=cases,evaluation_subset=list(dict.fromkeys(c['game'] for c in cases)))
    selected=[next(r for r in baseline if r['game']==c['game'] and r['seed']==c['seed']) for c in cases]
    stage=OUT/'input';checkpoint=stage/'checkpoint';source=OLD/'output/checkpoints/sft-final'
    cert=json.loads((source/'checkpoint.json').read_text())
    for name,digest in cert['files_sha256'].items():
        if sha(source/name)!=digest:raise ValueError('source1194 changed: '+name)
        if name in {'progress.json','learner.pt'}:continue
        target=checkpoint/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source/name,target)
    dump(checkpoint/'checkpoint.json',{'schema':'gga-eval-checkpoint-subset-v1',
        'original_manifest_sha256':sha(source/'checkpoint.json'),
        'files_sha256':{n:d for n,d in cert['files_sha256'].items() if n not in {'progress.json','learner.pt'}}})
    policy=json.loads((checkpoint/'policy.json').read_text())
    if policy['policy_version']!=1194:raise ValueError('wrong source policy')
    dump(stage/'baseline.json',selected)
    dump(stage/'provenance.json',{'source_kernel':prior['kernel']+'/1','policy':1194,
        'source_checkpoint_manifest':cert,'source_checkpoint_manifest_sha256':sha(source/'checkpoint.json'),
        'baseline_files_sha256':{n:sha(OLD/'output'/n) for n in ['after.json','focused/comparison.json']},
        'old_context_overflow_count':18,'old_failed_target_seeds':[3425204,3425205],
        'optimizer_excluded':True,'training':False,'PPO_enabled':False})
    manifest={'schema':'gga-context-recovery-input-v1','policy':1194,'policy_digest':policy['trainable_sha256'],
        'files_sha256':{p.relative_to(stage).as_posix():sha(p) for p in stage.rglob('*') if p.is_file()}}
    dump(stage/'recovery-input-manifest.json',manifest);cfg['recovery_input_sha256']=sha(stage/'recovery-input-manifest.json')
    upload=OUT/'upload';upload.mkdir();archive=upload/'context-recovery-input.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for p in stage.rglob('*'):
            if p.is_file():z.write(p,p.relative_to(stage).as_posix())
    with zipfile.ZipFile(archive) as z:
        if z.testzip():raise ValueError('input archive CRC failed')
    dump(upload/'dataset-metadata.json',{'id':DATASET,'title':'GGA Context Recovery Policy1194 V1',
        'licenses':[{'name':'other'}],'description':'Private frozen1194 adapter/coordinate heads and saved same-policy controls. No training.'})
    nb=json.loads((OLD/'deploy'/prior['notebook_name']).read_text())
    cell=next(c for c in nb['cells'] if ''.join(c.get('source',[])).startswith('SOURCES = '));text=''.join(cell['source'])
    original=ast.literal_eval(text.splitlines()[0].split(' = ',1)[1]);sources=dict(original)
    changed=['context_budget.py','context_recovery.py','context_recovery_eval.py','agent_runtime.py','eval_inference.py',
        'frozen_checkpoint_audit.py','restored_point_head.py']
    for n in changed:sources[n]=(ROOT/'kaggle'/n).read_text(encoding='utf-8')
    def class_ast(s,name):
        return ast.dump(next(n for n in ast.walk(ast.parse(s)) if isinstance(n,ast.ClassDef) and n.name==name),include_attributes=False)
    if class_ast(original['realtime_repair_cycle.py'],'PointEvaluationView')!=class_ast(sources['context_recovery_eval.py'],'PointEvaluationView'):
        raise ValueError('coordinate evaluation view changed')
    cell['source']=('SOURCES = '+repr(sources)+'\n'+text.split('\n',1)[1]).splitlines(keepends=True)
    cell=next(c for c in nb['cells'] if c.get('id')=='branch-sft-config')
    cell['source']=('CFG='+repr(cfg)+'\nARCHIVE_SHA='+repr(sha(archive))+'''
from multigame_data import unpack
from pipeline_common import sha,dump
markers=[p for p in INPUT_ROOT.rglob('recovery-input-manifest.json') if sha(p)==CFG['recovery_input_sha256']]
if not markers:
    archives=[p for p in INPUT_ROOT.rglob('context-recovery-input.zip') if sha(p)==ARCHIVE_SHA]
    assert len(archives)==1,'Attach the private policy1194 recovery Input'
    unpacked=unpack(archives[0],WORK/'recovery-input')
    markers=[p for p in unpacked.rglob('recovery-input-manifest.json') if sha(p)==CFG['recovery_input_sha256']]
assert len(markers)==1,'Unique pinned recovery Input required'
RECOVERY_INPUT=markers[0].parent
CFG.update(model=str(Path(MODEL_DIR).resolve()),runtime=str(RUNTIME),input_root=str(DEPENDENCY_ROOT),
    initial_checkpoint=str(RECOVERY_INPUT/'checkpoint'),initialization='checkpoint',
    model_revision='kaggle:qwen-lm/qwen-3-vl/Transformers/4b-thinking/1',
    recovery_input=str(RECOVERY_INPUT),retention_data=str(BUNDLE_ROOT/'data'),
    deadline_unix=SESSION_START+CFG['max_seconds'],session_deadline_unix=SESSION_START+CFG['max_seconds'],
    perception_manifest_sha256='f90a1d716be4275f5d97f4eda25ebf3bddb802e43ce6ca266f2cba3ba0015007')
CONFIG=CONTROL/'context-recovery.json';CONFIG.write_text(json.dumps(CFG,indent=2))
print('CONTEXT_RECOVERY_READY',{'policy':1194,'cases':len(CFG['recovery_cases']),'training':False,'PPO':False},flush=True)
''').splitlines(keepends=True)
    for c in nb['cells']:
        if c.get('id')=='branch-sft-run':
            code=''.join(c['source']).replace("sys.executable,'-m','torch.distributed.run','--standalone','--nproc_per_node=1',","sys.executable,")
            code=code.replace('realtime_repair_cycle.py','context_recovery_eval.py').replace('HUMAN_SFT_START','CONTEXT_RECOVERY_START').replace('branch SFT failed','context recovery evaluation failed')
            c['source']=code.splitlines(keepends=True)
        if c['cell_type']=='code':
            code=''.join(c['source']).replace('/kaggle/working/gga-realtime-resume-results','/kaggle/working/gga-context-recovery-results')
            if c.get('id')=='branch-sft-setup-1':
                code=code.replace("TRAINING_STAGE = 'sft_eval'","TRAINING_STAGE = 'evaluate'").replace('MAX_SECONDS = 4*3600','MAX_SECONDS = 2700').replace('CYCLES = 1','CYCLES = 0')
            compile(code,c.get('id','cell'),'exec');c.update(source=code.splitlines(keepends=True),outputs=[],execution_count=None)
    nb['cells'][0]['source']=['# Policy1194: transactional context recovery / read-only gameplay comparison\n',
        'Preserve goals, memories and pending child tasks; resume on a fresh normal observation. Reuse saved1194 controls for11 episodes. No SFT or PPO.\n']
    name='context_recovery_policy1194.ipynb';dump(OUT/'deploy'/name,nb);shutil.copyfile(OUT/'deploy'/name,ROOT/'kaggle'/name)
    km=json.loads((OLD/'deploy/kernel-metadata.json').read_text());km.update(id=KERNEL,title='GGA Context Recovery Policy1194',code_file=name,
        dataset_sources=['flowkite/gga-ui-expansion-training-v1','flowkite/gga-ui-expansion-dependencies-v1',DATASET])
    dump(OUT/'deploy/kernel-metadata.json',km)
    for n,s in sources.items():
        p=OUT/'isolated-controller'/n;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(s,encoding='utf-8',newline='\n')
    dump(OUT/'startup-config.json',{**cfg,'runtime':oldcfg['runtime'],'recovery_input':str(stage),
        'initial_checkpoint':str(checkpoint)})
    dump(OUT/'deployment.json',{'kernel':KERNEL,'dataset':DATASET,'notebook_name':name,'config':cfg,'notebook_sha256':sha(OUT/'deploy'/name),
        'upload_directory':str(upload),'human_archive_path':str(archive),'human_archive_sha256':sha(archive),
        'human_manifest_sha256':cfg['recovery_input_sha256'],'validate_embedded_sources':True,
        'source_files_sha256':{n:hashlib.sha256(s.encode()).hexdigest() for n,s in sources.items()},
        'changed_inference_files':changed,'unchanged_coordinate_view_ast':True,
        'result_prefix':'gga-context-recovery-results/','ppo_enabled':False,'initial_policy':1194})
    print('CONTEXT_RECOVERY_PREPARED',archive.stat().st_size,'bytes',len(cases),'cases',flush=True)


def refresh_sources():
    if (OUT/'launch-intent.json').exists():raise RuntimeError('never mutate a submitted experiment')
    d=json.loads((OUT/'deployment.json').read_text());path=OUT/'deploy'/d['notebook_name'];nb=json.loads(path.read_text())
    cell=next(c for c in nb['cells'] if ''.join(c.get('source',[])).startswith('SOURCES = '));text=''.join(cell['source'])
    sources=ast.literal_eval(text.splitlines()[0].split(' = ',1)[1])
    for n in d['changed_inference_files']:
        sources[n]=(ROOT/'kaggle'/n).read_text(encoding='utf-8')
        (OUT/'isolated-controller'/n).write_text(sources[n],encoding='utf-8',newline='\n')
    cell['source']=('SOURCES = '+repr(sources)+'\n'+text.split('\n',1)[1]).splitlines(keepends=True)
    dump(path,nb);shutil.copyfile(path,ROOT/'kaggle'/d['notebook_name'])
    d.update(notebook_sha256=sha(path),source_files_sha256={n:hashlib.sha256(s.encode()).hexdigest() for n,s in sources.items()})
    dump(OUT/'deployment.json',d)


def revise_frozen_loader(previous=None,version=2):
    global OUT
    previous=previous or OUT;OUT=ROOT/f'.tools/context-recovery-v{version}'
    if OUT.exists():raise FileExistsError('preserve fixed-loader revision')
    d=json.loads((previous/'deployment.json').read_text());nb=json.loads((previous/'deploy'/d['notebook_name']).read_text())
    d['changed_inference_files']=list(dict.fromkeys(d['changed_inference_files']+['frozen_checkpoint_audit.py','restored_point_head.py']))
    cell=next(c for c in nb['cells'] if ''.join(c.get('source',[])).startswith('SOURCES = '));text=''.join(cell['source'])
    sources=ast.literal_eval(text.splitlines()[0].split(' = ',1)[1])
    for n in d['changed_inference_files']:sources[n]=(ROOT/'kaggle'/n).read_text(encoding='utf-8')
    cell['source']=('SOURCES = '+repr(sources)+'\n'+text.split('\n',1)[1]).splitlines(keepends=True)
    dump(OUT/'deploy'/d['notebook_name'],nb);shutil.copyfile(OUT/'deploy'/d['notebook_name'],ROOT/'kaggle'/d['notebook_name'])
    shutil.copyfile(previous/'deploy/kernel-metadata.json',OUT/'deploy/kernel-metadata.json')
    for n,s in sources.items():
        p=OUT/'isolated-controller'/n;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(s,encoding='utf-8',newline='\n')
    for name in ['startup-config.json','dataset-upload.json']:shutil.copyfile(previous/name,OUT/name)
    d.update(notebook_sha256=sha(OUT/'deploy'/d['notebook_name']),source_files_sha256={n:hashlib.sha256(s.encode()).hexdigest() for n,s in sources.items()},
        expected_prior_version=version-1,expected_version=version,reused_input_from=str(previous),
        loader_fix='verify all frozen registered LoRA names/order/FP32 bytes against original training digest; never enable gradients')
    dump(OUT/'deployment.json',d);print('CONTEXT_RECOVERY_REVISION_PREPARED',version,flush=True)


if __name__=='__main__':
    if '--fix-qwen3vl-loader' in sys.argv:revise_frozen_loader(ROOT/'.tools/context-recovery-v2',3)
    elif '--fix-frozen-loader' in sys.argv:revise_frozen_loader()
    elif '--refresh-sources' in sys.argv:refresh_sources()
    else:prepare()
