"""Freeze a new-skill-first SFT experiment from verified policy200180."""
import copy
import hashlib
import json
import shutil
import zipfile

from human_play.paths import ROOT
from scripts.build_novel_skill_data import OUT,SOURCE
from scripts.notebook_source_archive import embedded_sources,pack
from scripts.prepare_critic_ppo import dump,sha


def prepare():
    if (OUT/'launch-intent.json').exists():raise ValueError('submitted artifacts are immutable')
    oldroot=ROOT/'.tools/human-repair-sft-v2';old=json.loads((oldroot/'deployment.json').read_text())
    cfg=copy.deepcopy(old['config']);meta=json.loads((SOURCE/'policy.json').read_text())
    cfg.update(training_stage='sft',selected_policy=200180,initial_policy=200180,initial_trainable_sha256=meta['trainable_sha256'],
        max_seconds=14400,novel_sft_steps=120,repair_sft_lr=1e-6,sampling_seed=9833001,ppo_enabled=False)
    cfg.pop('human_repair_steps',None)
    stage=OUT/'input';stage.mkdir(exist_ok=True)
    shutil.copytree(SOURCE,stage/'checkpoint',dirs_exist_ok=True)
    shutil.copytree(OUT/'curriculum',stage/'novel',dirs_exist_ok=True)
    # The native validation export covers only sixteen games. Preserve explicit
    # Tower/Memory actor diagnostics rather than hiding their absence in a mean.
    human_root=ROOT/'human_play/sft/repair-curriculum-v5'
    rows=[json.loads(l) for l in (human_root/'validation.jsonl').read_text().splitlines()]
    held=[];holdroot=stage/'retention-holdout'
    for game in ['general_tower_v2','general_memory_v1']:
        chosen=[r for r in rows if r['game']==game and r['origin']=='human-observed-outcome'][:12]
        if len(chosen)<8:raise ValueError('missing focal actor holdout')
        for r in chosen:
            r=copy.deepcopy(r)
            geom=r['proof']['joint_image_and_coordinate_transform'];scale=geom['scale'];dx,dy=geom['padding']
            past=r['state'].get('past_public_observation') or {}
            for item in past.get('texts',[]):
                if isinstance(item.get('box'),list) and len(item['box'])==4:
                    x1,y1,x2,y2=item['box'];item['box']=[x1*scale+dx,y1*scale+dy,x2*scale+dx,y2*scale+dy]
            for name in [r['current_image'],*[f['path'] for f in r['recalled']]]:
                target=holdroot/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(human_root/name,target)
            held.append(r)
    dump(holdroot/'examples.json',held)
    dump(holdroot/'manifest.json',{'scope':'fixed human actor retention diagnostics; Memory prior images are provided, not a test of autonomous recall selection',
        'files_sha256':{p.relative_to(holdroot).as_posix():sha(p) for p in holdroot.rglob('*') if p.is_file() and p.name!='manifest.json'}})
    cert={'schema':'gga-novel-skill-input-v1','source_policy':200180,
        'files_sha256':{p.relative_to(stage).as_posix():sha(p) for p in stage.rglob('*') if p.is_file() and p.name!='novel-input-manifest.json'}}
    dump(stage/'novel-input-manifest.json',cert)
    upload=OUT/'upload';upload.mkdir(exist_ok=True);archive=upload/'novel-skill-input.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for path in stage.rglob('*'):
            if path.is_file():z.write(path,path.relative_to(stage).as_posix())
    dataset='dannyahn/gga-novel-region-skill-input-v1';kernel='dannyahn/gga-novel-region-skill-sft'
    dump(upload/'dataset-metadata.json',{'id':dataset,'title':'GGA Novel Region Skill Input V1','licenses':[{'name':'other'}],
        'description':'Private frozen policy200180 and end-to-end region-choice/actual predictor-output SFT. Native future labels are never actor inputs. Snapshot coordinate labels are not claimed executed successes.'})
    nb=json.loads((oldroot/'deploy'/old['notebook_name']).read_text());sources=embedded_sources(nb)
    for name in ['novel_skill_data.py','novel_skill_cycle.py','sft_loss.py','human_repair_cycle.py']:
        sources[name]=(ROOT/'kaggle'/name).read_text(encoding='utf-8')
    source_cell=next(c for c in nb['cells'] if ''.join(c.get('source',[])).startswith('SOURCES = '))
    text=''.join(source_cell['source']);tail=text[text.index('for name,content in SOURCES.items():'):]
    source_cell['source']=('SOURCES = '+repr(sources)+'\n'+tail).splitlines(keepends=True)
    nb['cells'][0]['source']=['# New region-selection skill SFT + 37-game retention\n',
        'Policy200180; 120 updates, five new lessons/three retention rows per batch; actual frozen predictor outputs; PPO OFF.\n']
    for cell in nb['cells']:
        code=''.join(cell.get('source',[]))
        if cell.get('id')=='branch-sft-setup-1':
            cell['source']=code.replace('gga-human-repair-results','gga-novel-skill-results').splitlines(keepends=True)
        elif cell.get('id')=='branch-sft-config':
            cell['source']=('note_startup_phase("novel-skill-config")\nCFG='+repr(cfg)+'\nARCHIVE_SHA='+repr(sha(archive))+
                '\nMARKER_SHA='+repr(sha(stage/'novel-input-manifest.json'))+'''
from multigame_data import unpack
from pipeline_common import sha,dump
markers=[p for p in INPUT_ROOT.rglob('novel-input-manifest.json') if sha(p)==MARKER_SHA]
if not markers:
    archives=[p for p in INPUT_ROOT.rglob('novel-skill-input.zip') if sha(p)==ARCHIVE_SHA]
    assert len(archives)==1,'Attach pinned new-skill Input'
    unpacked=unpack(archives[0],WORK/'novel-skill-input')
    markers=[p for p in unpacked.rglob('novel-input-manifest.json') if sha(p)==MARKER_SHA]
assert len(markers)==1,'Unique new-skill Input required'
NEW_INPUT=markers[0].parent
certificate=json.loads(markers[0].read_text())
for name,digest in certificate['files_sha256'].items():
    path=(NEW_INPUT/name).resolve()
    assert path.is_relative_to(NEW_INPUT.resolve()) and sha(path)==digest,'New-skill Input changed: '+name
CFG.update(model=str(Path(MODEL_DIR).resolve()),runtime=str(RUNTIME),input_root=str(DEPENDENCY_ROOT),
    initial_checkpoint=str(NEW_INPUT/'checkpoint'),critic_input=str(NEW_INPUT),novel_data=str(NEW_INPUT/'novel'),
    retention_holdout=str(NEW_INPUT/'retention-holdout'),
    retention_data=str(BUNDLE_ROOT/'data'),deadline_unix=SESSION_START+14400,session_deadline_unix=SESSION_START+14400)
CONFIG=CONTROL/'novel-skill.json';CONFIG.write_text(json.dumps(CFG,indent=2))
note_startup_phase('novel-skill-config:complete')
''').splitlines(keepends=True)
        elif cell.get('id')=='branch-sft-smoke':
            cell['source']=["note_startup_phase('novel-skill-startup-check')\n",
                "subprocess.run([sys.executable,str(CONTROL/'novel_skill_cycle.py'),'--config',str(CONFIG),'--out',str(WORK/'novel-startup-check'),'--startup-check'],check=True)\n"]
        elif cell.get('id')=='branch-sft-run':
            code=code.replace('human_repair_cycle.py','novel_skill_cycle.py').replace('CRITIC_PPO_START','NOVEL_SKILL_SFT_START').replace('critic PPO failed','new-skill SFT failed')
            cell['source']=code.splitlines(keepends=True)
        elif cell.get('cell_type')=='markdown' and 'PPO-Clip' in code:
            cell['source']=['Verified offline assets → fixed validation and 4-game baseline → new-skill SFT with 37-game retention → identical 4-game evaluation. PPO is disabled.\n']
        if cell['cell_type']=='code':compile(''.join(cell['source']),cell.get('id','cell'),'exec');cell.update(outputs=[],execution_count=None)
    nb=pack(nb);notebook='novel_skill_sft.ipynb';dump(OUT/'deploy'/notebook,nb);shutil.copyfile(OUT/'deploy'/notebook,ROOT/'kaggle'/notebook)
    metadata=json.loads((oldroot/'deploy/kernel-metadata.json').read_text());metadata.update(id=kernel,title='GGA Novel Region Skill SFT',code_file=notebook,
        dataset_sources=['dannyahn/gga-ui-expansion-training-v1','dannyahn/gga-sequential-dependencies-v1',dataset])
    dump(OUT/'deploy/kernel-metadata.json',metadata)
    for name,content in sources.items():
        path=OUT/'isolated-controller'/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_text(content,encoding='utf-8',newline='\n')
    local=json.loads((oldroot/'startup-config.json').read_text());local.update(cfg)
    local.update(initial_checkpoint=str(stage/'checkpoint'),critic_input=str(stage),novel_data=str(stage/'novel'),retention_holdout=str(stage/'retention-holdout'))
    dump(OUT/'startup-config.json',local)
    dump(OUT/'deployment.json',{'kernel':kernel,'dataset':dataset,'notebook_name':notebook,'config':cfg,'profile':'dannyahn','initial_policy':200180,
        'notebook_sha256':sha(OUT/'deploy'/notebook),'human_archive_path':str(archive),'human_archive_sha256':sha(archive),
        'upload_directory':str(upload),'ppo_enabled':False,'source_files_sha256':{n:hashlib.sha256(s.encode()).hexdigest() for n,s in sources.items()},
        'required_datasets':metadata['dataset_sources'],'output_prefix':'gga-novel-skill-results/',
        'result_names':['status.json','startup-check.json','actual-processor-preflight.json','baseline.json','novel.json',
            'validation-baseline.json','validation-novel.json','training-novel.json','comparison.json','latest.json','training-audit.zip'],
        'final_checkpoints':['novel-final'],'prepared_only':True})
    print('NOVEL_SKILL_PREPARED',archive.stat().st_size,'bytes; source200180;120SFTupdates;24pairedplays;PPOoff',flush=True)


if __name__=='__main__':prepare()
