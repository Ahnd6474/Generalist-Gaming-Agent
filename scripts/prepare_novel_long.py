"""Immutable long continuation of the completed novel-skill SFT experiment."""
import copy
import hashlib
import json
import shutil
import zipfile

from human_play.paths import ROOT
from scripts.notebook_source_archive import embedded_sources,pack
from scripts.prepare_critic_ppo import dump,sha

OUT=ROOT/'.tools/novel-skill-long-v1'
PRIOR=ROOT/'.tools/novel-skill-sft-v1'


def prepare():
    if (OUT/'launch-intent.json').exists():raise ValueError('submitted long-run artifacts are immutable')
    prior=json.loads((PRIOR/'deployment.json').read_text());source=PRIOR/'output/checkpoints/novel-final'
    cert=json.loads((source/'checkpoint.json').read_text())
    for name,digest in cert['files_sha256'].items():
        if sha(source/name)!=digest:raise ValueError('source checkpoint changed: '+name)
    cfg=copy.deepcopy(prior['config']);meta=json.loads((source/'policy.json').read_text())
    if meta['policy_version']!=200300:raise ValueError('continue policy200300')
    cfg.update(training_stage='sft',selected_policy=200300,initial_policy=200300,initial_trainable_sha256=meta['trainable_sha256'],
        max_seconds=19800,novel_sft_steps=2400,sampling_start_step=120,long_eval_steps=[600,1200,1800,2400],
        repair_sft_lr=1e-6,ppo_enabled=False)
    stage=OUT/'input';stage.mkdir(parents=True,exist_ok=True)
    shutil.copytree(source,stage/'checkpoint',dirs_exist_ok=True)
    for folder in ['novel','retention-holdout']:shutil.copytree(PRIOR/'input'/folder,stage/folder,dirs_exist_ok=True)
    nb=json.loads((PRIOR/'deploy'/prior['notebook_name']).read_text());sources=embedded_sources(nb)
    baseline=stage/'baseline'
    for src,dst in [('novel.json','games.json'),('validation-novel.json','validation.json'),('status.json','status.json')]:
        baseline.mkdir(exist_ok=True);shutil.copyfile(PRIOR/'output'/src,baseline/dst)
    dump(baseline/'config.json',prior['config'])
    dump(baseline/'reuse.json',{'policy':200300,'policy_sha256':meta['trainable_sha256'],
        'source_kernel':prior['kernel'],'harness_sha256':{n:hashlib.sha256(s.encode()).hexdigest() for n,s in sources.items()},
        'files_sha256':{p.name:sha(p) for p in baseline.iterdir() if p.is_file() and p.name!='reuse.json'}})
    dump(stage/'novel-input-manifest.json',{'schema':'gga-novel-skill-input-v1','source_policy':200300,
        'files_sha256':{p.relative_to(stage).as_posix():sha(p) for p in stage.rglob('*') if p.is_file() and p.name!='novel-input-manifest.json'}})
    upload=OUT/'upload';upload.mkdir(exist_ok=True);archive=upload/'novel-skill-input.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for path in stage.rglob('*'):
            if path.is_file():z.write(path,path.relative_to(stage).as_posix())
    dataset='dannyahn/gga-novel-skill-long-input-v1';kernel='dannyahn/gga-novel-region-skill-long-sft'
    dump(upload/'dataset-metadata.json',{'id':dataset,'title':'GGA Novel Skill Long Input V1','licenses':[{'name':'other'}],
        'description':'Private verified policy200300, AdamW moments/RNG, unchanged curriculum and completed same-harness baseline. SFT only; model-owned inputs.'})
    sources['novel_long_cycle.py']=(ROOT/'kaggle/novel_long_cycle.py').read_text(encoding='utf-8')
    source_cell=next(c for c in nb['cells'] if ''.join(c.get('source',[])).startswith('SOURCES = '))
    text=''.join(source_cell['source']);tail=text[text.index('for name,content in SOURCES.items():'):]
    source_cell['source']=('SOURCES = '+repr(sources)+'\n'+tail).splitlines(keepends=True)
    nb['cells'][0]['source']=['# Long continuation of new-skill SFT\n',
        'Policy200300 + optimizer/RNG; 2400 additional updates; same five-new/three-retention ratio; four paired-game milestones; PPO OFF.\n']
    for cell in nb['cells']:
        code=''.join(cell.get('source',[]))
        if cell.get('id')=='branch-sft-setup-1':
            cell['source']=code.replace('gga-novel-skill-results','gga-novel-long-results').replace('14400','19800').splitlines(keepends=True)
        elif cell.get('id')=='branch-sft-config':
            # Preserve the verified Input discovery / hash verification cell.
            tail=code[code.index('from multigame_data import unpack'):]
            tail=tail.replace("retention_holdout=str(NEW_INPUT/'retention-holdout'),","retention_holdout=str(NEW_INPUT/'retention-holdout'),baseline_reuse=str(NEW_INPUT/'baseline'),")
            tail=tail.replace('SESSION_START+14400','SESSION_START+19800').replace("CONTROL/'novel-skill.json'","CONTROL/'novel-long.json'")
            cell['source']=('note_startup_phase("novel-long-config")\nCFG='+repr(cfg)+'\nARCHIVE_SHA='+repr(sha(archive))+
                '\nMARKER_SHA='+repr(sha(stage/'novel-input-manifest.json'))+'\n'+tail).splitlines(keepends=True)
        elif cell.get('id')=='branch-sft-smoke':
            cell['source']=code.replace('novel_skill_cycle.py','novel_long_cycle.py').replace("WORK/'novel-startup-check'","WORK/'long-startup-check'").splitlines(keepends=True)
        elif cell.get('id')=='branch-sft-run':
            cell['source']=code.replace('novel_skill_cycle.py','novel_long_cycle.py').splitlines(keepends=True)
        elif cell.get('cell_type')=='markdown' and cell is not nb['cells'][0]:
            cell['source']=['Reuse the verified policy200300 baseline. Continue SFT for 2400 updates with saved optimizer/RNG; evaluate the same four games at each 600-update milestone. PPO is disabled.\n']
        if cell['cell_type']=='code':compile(''.join(cell['source']),cell.get('id','cell'),'exec');cell.update(outputs=[],execution_count=None)
    nb=pack(nb);notebook='novel_skill_long_sft.ipynb';dump(OUT/'deploy'/notebook,nb);shutil.copyfile(OUT/'deploy'/notebook,ROOT/'kaggle'/notebook)
    metadata=json.loads((PRIOR/'deploy/kernel-metadata.json').read_text());metadata.update(id=kernel,title='GGA Novel Region Skill Long SFT',code_file=notebook,
        dataset_sources=['dannyahn/gga-ui-expansion-training-v1','dannyahn/gga-sequential-dependencies-v1',dataset])
    dump(OUT/'deploy/kernel-metadata.json',metadata)
    for name,content in sources.items():
        path=OUT/'isolated-controller'/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_text(content,encoding='utf-8',newline='\n')
    local=json.loads((PRIOR/'startup-config.json').read_text());local.update(cfg)
    local.update(initial_checkpoint=str(stage/'checkpoint'),critic_input=str(stage),novel_data=str(stage/'novel'),
        retention_holdout=str(stage/'retention-holdout'),baseline_reuse=str(baseline),frozen_controller=str(OUT/'isolated-controller'))
    dump(OUT/'startup-config.json',local)
    arms=[f'step{s:04}' for s in cfg['long_eval_steps']]
    dump(OUT/'deployment.json',{'kernel':kernel,'dataset':dataset,'notebook_name':notebook,'config':cfg,'profile':'dannyahn','initial_policy':200300,
        'notebook_sha256':sha(OUT/'deploy'/notebook),'human_archive_path':str(archive),'human_archive_sha256':sha(archive),
        'upload_directory':str(upload),'ppo_enabled':False,'source_files_sha256':{n:hashlib.sha256(s.encode()).hexdigest() for n,s in sources.items()},
        'required_datasets':metadata['dataset_sources'],'output_prefix':'gga-novel-long-results/',
        'result_names':['status.json','startup-check.json','resume-audit.json','actual-processor-preflight.json','baseline.json',
            'validation-baseline.json','training-novel.json','comparison.json','latest.json','training-audit.zip',
            *[a+'.json' for a in arms],*['validation-'+a+'.json' for a in arms]],
        'final_checkpoints':[f'long-{s:04}' for s in cfg['long_eval_steps']],'prepared_only':True})
    print('NOVEL_LONG_PREPARED',archive.stat().st_size,'bytes; source200300+optimizer;2400updates;48freshplays;PPOoff',flush=True)


if __name__=='__main__':prepare()
