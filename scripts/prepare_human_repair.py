"""Freeze human-outcome/recall SFT control and treatment on the approved GPU."""
import copy
import hashlib
import json
from pathlib import Path
import shutil
import zipfile

from scripts.notebook_source_archive import embedded_sources,pack
from scripts.prepare_critic_ppo import dump,sha

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'.tools/human-repair-sft-v2'
OLD=ROOT/'.tools/repair-learning-v2'
HUMAN=ROOT/'human_play/sft/repair-curriculum-v5'


def prepare():
    if (OUT/'launch-intent.json').exists():raise ValueError('submitted experiment is immutable')
    old=json.loads((OLD/'deployment.json').read_text());cfg=copy.deepcopy(old['config'])
    stage=OUT/'input';stage.mkdir(parents=True,exist_ok=True)
    shutil.copytree(OLD/'input/policy1227',stage/'checkpoint',dirs_exist_ok=True)
    shutil.copytree(HUMAN,stage/'human',dirs_exist_ok=True)
    meta=json.loads((stage/'checkpoint/policy.json').read_text())
    for k in ['reuse_completed_repair_stages','completed_repair_sha256','repair_baseline_rows','sequential_resume_root','resume_checkpoint']:
        cfg.pop(k,None)
    cfg.update(ppo_enabled=False,initialization='checkpoint',selected_policy=1227,
        initial_trainable_sha256=meta['trainable_sha256'],initial_policy=1227,
        max_seconds=14400,human_repair_steps=180,repair_sft_lr=2e-6,
        sampling_seed=9723001,sequential_eval_sampling_seed=9727000,
        repair_eval_seeds=[9515001,9515002,9515003],eval_seeds=[9515001,9515002,9515003],
        preserve_automatic_controllers=False,learned_pointer_tool=True,
        sft_loss_weights={'action_selection':2.,'coordinates':2.,'memory':2.,'arguments':1.,'communication':.5,'syntax_eos':.1})
    certificate={'schema':'gga-human-repair-input-v1','source_policy':1227,
        'files_sha256':{p.relative_to(stage).as_posix():sha(p) for p in stage.rglob('*') if p.is_file() and p.name!='human-repair-input-manifest.json'}}
    dump(stage/'human-repair-input-manifest.json',certificate)
    upload=OUT/'upload';upload.mkdir(exist_ok=True);archive=upload/'human-repair-input.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for path in stage.rglob('*'):
            if path.is_file():z.write(path,path.relative_to(stage).as_posix())
    dataset='dannyahn/gga-human-repair-input-v2';kernel='dannyahn/gga-human-repair-controlled-sft'
    dump(upload/'dataset-metadata.json',{'id':dataset,'title':'GGA Human Repair Input V2','licenses':[{'name':'other'}],
        'description':'Private policy1227 and jointly transformed human public-outcome units. Derived public recall labels are separately attributed; no synthetic hidden memory or game-solving controller.'})
    nb=json.loads((OLD/'deploy'/old['notebook_name']).read_text());sources=embedded_sources(nb)
    for name in ['human_repair_data.py','human_repair_cycle.py','observation_recall.py','sft_loss.py']:
        sources[name]=(ROOT/'kaggle'/name).read_text(encoding='utf-8')
    cell=next(c for c in nb['cells'] if ''.join(c.get('source',[])).startswith('SOURCES = '))
    text=''.join(cell['source']);tail=text[text.index('for name,content in SOURCES.items():'):]
    cell['source']=('SOURCES = '+repr(sources)+'\n'+tail).splitlines(keepends=True)
    nb['cells'][0]['source']=['# Human outcome repair SFT: equal-update native control vs human treatment\n',
        'Policy1227; model-owned actions; generic public-screen recall; 37-game retention; four games × three paired seeds; PPO OFF.\n']
    for cell in nb['cells']:
        code=''.join(cell.get('source',[]))
        if cell.get('id')=='branch-sft-setup-1':
            code=code.replace('/kaggle/working/gga-repair-learning-results','/kaggle/working/gga-human-repair-results')
            import re
            code=re.sub(r'MAX_SECONDS\s*=\s*39600','MAX_SECONDS = 14400',code)
            cell['source']=code.splitlines(keepends=True)
        elif cell.get('id')=='branch-sft-config':
            cell['source']=('note_startup_phase("human-repair-config")\nCFG='+repr(cfg)+'\nARCHIVE_SHA='+repr(sha(archive))+
                '\nMARKER_SHA='+repr(sha(stage/'human-repair-input-manifest.json'))+'''
from multigame_data import unpack
from pipeline_common import sha,dump
markers=[p for p in INPUT_ROOT.rglob('human-repair-input-manifest.json') if sha(p)==MARKER_SHA]
if not markers:
    archives=[p for p in INPUT_ROOT.rglob('human-repair-input.zip') if sha(p)==ARCHIVE_SHA]
    assert len(archives)==1,'Attach the pinned human repair Input'
    unpacked=unpack(archives[0],WORK/'human-repair-input')
    markers=[p for p in unpacked.rglob('human-repair-input-manifest.json') if sha(p)==MARKER_SHA]
assert len(markers)==1,'Unique human repair Input required'
REPAIR_INPUT=markers[0].parent
certificate=json.loads(markers[0].read_text())
for name,digest in certificate['files_sha256'].items():
    path=(REPAIR_INPUT/name).resolve()
    assert path.is_relative_to(REPAIR_INPUT.resolve()) and sha(path)==digest,'Human repair Input changed: '+name
CFG.update(model=str(Path(MODEL_DIR).resolve()),runtime=str(RUNTIME),input_root=str(DEPENDENCY_ROOT),
    initial_checkpoint=str(REPAIR_INPUT/'checkpoint'),critic_input=str(REPAIR_INPUT),human_data=str(REPAIR_INPUT/'human'),
    retention_data=str(BUNDLE_ROOT/'data'),deadline_unix=SESSION_START+14400,session_deadline_unix=SESSION_START+14400)
CONFIG=CONTROL/'human-repair.json';CONFIG.write_text(json.dumps(CFG,indent=2))
note_startup_phase('human-repair-config:complete')
''').splitlines(keepends=True)
        elif cell.get('id')=='branch-sft-smoke':
            cell['source']=["note_startup_phase('human-repair-startup-check')\n",
                "subprocess.run([sys.executable,str(CONTROL/'human_repair_cycle.py'),'--config',str(CONFIG),'--out',str(WORK/'human-repair-startup-check'),'--startup-check'],check=True)\n"]
        elif cell.get('id')=='branch-sft-run':
            cell['source']=code.replace('repair_learning_cycle.py','human_repair_cycle.py').splitlines(keepends=True)
        if cell['cell_type']=='code':compile(''.join(cell['source']),cell.get('id','cell'),'exec');cell.update(outputs=[],execution_count=None)
    nb=pack(nb);name='human_repair_sft.ipynb';dump(OUT/'deploy'/name,nb);shutil.copyfile(OUT/'deploy'/name,ROOT/'kaggle'/name)
    metadata=json.loads((OLD/'deploy/kernel-metadata.json').read_text());metadata.update(id=kernel,title='GGA Human Repair Controlled SFT',
        code_file=name,dataset_sources=['dannyahn/gga-ui-expansion-training-v1','dannyahn/gga-sequential-dependencies-v1',dataset])
    dump(OUT/'deploy/kernel-metadata.json',metadata)
    for name,content in sources.items():
        path=OUT/'isolated-controller'/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_text(content,encoding='utf-8',newline='\n')
    local=json.loads((OLD/'startup-config.json').read_text());local.update(cfg)
    local.update(initial_checkpoint=str(stage/'checkpoint'),critic_input=str(stage),human_data=str(stage/'human'))
    dump(OUT/'startup-config.json',local)
    deployment={'kernel':kernel,'dataset':dataset,'notebook_name':'human_repair_sft.ipynb','config':cfg,'profile':'dannyahn','initial_policy':1227,
        'notebook_sha256':sha(OUT/'deploy'/'human_repair_sft.ipynb'),'human_archive_path':str(archive),
        'human_archive_sha256':sha(archive),'upload_directory':str(upload),'ppo_enabled':False,
        'source_files_sha256':{n:hashlib.sha256(s.encode()).hexdigest() for n,s in sources.items()},
        'required_datasets':metadata['dataset_sources'],'prepared_only':True}
    dump(OUT/'deployment.json',deployment)
    print('HUMAN_REPAIR_PREPARED',archive.stat().st_size,'bytes; policy1227; equal180SFTsteps;36pairedplays;PPOoff')


if __name__=='__main__':prepare()
