"""Freeze verified hybrid-harness teachers and an offline Pro6000 SFT/PPO trial."""
from __future__ import annotations
import argparse,ast,hashlib,json,shutil,zipfile
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def dump(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')


def pack(folder,archive,names):
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for name in sorted(names):z.write(folder/name,name)


def prepare(out,teachers,refresh=False):
    from scripts.build_game_pipeline import CONTROLLERS
    out=out.resolve();teachers=teachers.resolve()
    if not out.is_relative_to(ROOT) or not teachers.is_relative_to(ROOT):raise ValueError('use project paths')
    if (out/'published.json').exists() or ((out/'deployment.json').exists() and not refresh):
        raise FileExistsError('keep published sources pinned; --refresh is only for an unpublished preparation')
    dataset=out/'dataset';runtime=out/'runtime';deploy=out/'deploy'
    for folder in (dataset,runtime,deploy):folder.mkdir(parents=True,exist_ok=True)
    teacher_manifest=json.loads((teachers/'manifest.json').read_text())
    if teacher_manifest['new_tool_rows']<100:raise ValueError('new demonstrations missing')
    for name,expected in teacher_manifest['files_sha256'].items():
        path=(teachers/name).resolve()
        if not path.is_relative_to(teachers) or sha(path)!=expected:raise ValueError('teacher file differs: '+name)
    base_runtime=ROOT/'.tools/game-pipeline-v1/runtime'
    manifest=json.loads((base_runtime/'runtime-manifest.json').read_text())
    for name,expected in manifest['files_sha256'].items():
        source=(base_runtime/name).resolve()
        if not source.is_relative_to(base_runtime.resolve()) or sha(source)!=expected:raise ValueError('base runtime differs: '+name)
        dest=runtime/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,dest)
    for package in ('training','submission'):
        for source in (ROOT/package).rglob('*.py'):
            if '__pycache__' in source.parts:continue
            dest=runtime/source.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,dest)
    manifest['files_sha256']={p.relative_to(runtime).as_posix():sha(p) for p in sorted(runtime.rglob('*'))
        if p.is_file() and p.name!='runtime-manifest.json' and '__pycache__' not in p.parts}
    manifest['purpose']='hybrid tool SFT and execution-attributed PPO; preserve native controllers'
    dump(runtime/'runtime-manifest.json',manifest)
    pack(runtime,dataset/'tool-runtime.zip',[*manifest['files_sha256'],'runtime-manifest.json'])
    pack(teachers,dataset/'tool-teachers.zip',[*teacher_manifest['files_sha256'],'manifest.json'])
    proof={'schema':'gga-tool-learning-input-v1','runtime_manifest_sha256':sha(runtime/'runtime-manifest.json'),
        'teacher_manifest_sha256':sha(teachers/'manifest.json'),'files_sha256':{n:sha(dataset/n) for n in ('tool-runtime.zip','tool-teachers.zip')},
        'teacher_summary':{k:v for k,v in teacher_manifest.items() if k!='files_sha256'}}
    dump(dataset/'tool-learning-input.json',proof)
    dump(dataset/'dataset-metadata.json',{'id':'dannyahn/gga-tool-learning-v1','title':'GGA verified hybrid tool learning v1',
        'licenses':[{'name':'other'}],'description':'Private fixed-step public UI/tracking/verification instruction examples, verified native retention and licensed game execution runtime. No held-out Cavebots training labels. Models excluded.'})
    parent=ROOT/'.tools/context-ablation-v1/deploy'
    nb=json.loads((parent/'context-ablation.ipynb').read_text(encoding='utf-8'))
    tree=ast.parse(''.join(nb['cells'][6]['source']))
    base=next(ast.literal_eval(x.value)['base_config'] for x in tree.body if isinstance(x,ast.Assign)
        and isinstance(x.targets[0],ast.Name) and x.targets[0].id=='EXPERIMENT')
    cfg={**base,'training_stage':'sft_ppo','interaction_tools':True,'preserve_automatic_controllers':True,
        'evaluate_before_sft':True,'evaluation_inference_only':True,'world_size':1,'cycles':2,
        'warmup_epochs':2,'warmup_lr':3e-6,'learning_rate':5e-7,'sft_replay_target':128,
        'sft_replay_targets':{'off_line':1,'blarglike':1},
        'train_seed':1951000,'sampling_seed':1953000,'eval_seeds':[1955001,1955002],'eval_sampling_seed':1957000,
        'train_seconds':40,'train_seconds_by_game':{'general_maze_v1':60,'general_pong_v1':60,'general_tower_v2':60},
        'evaluation_every_cycles':0,'evaluation_reserve_seconds':3600,'max_seconds':10*3600+45*60}
    # The real available checkpoint reference is258; remove the obsolete71 label.
    cfg.pop('reference71_sha256',None)
    from kaggle.pipeline_common import check_config
    check_config({**cfg,'initial_checkpoint':'actual-policy712','reference_checkpoint':'actual-policy258'})
    sources=ast.literal_eval(ast.parse(''.join(nb['cells'][3]['source'])).body[0].value)
    for name in CONTROLLERS:sources[name]=(ROOT/'kaggle'/name).read_text(encoding='utf-8')
    ocr_manifest=ROOT/'.tools/perception/linux-input/perception-input.json'
    ocr_zip=ROOT/'.tools/perception/perception-offline-linux-py313.zip'
    ocr_sha=sha(ocr_manifest);ocr_zip_sha=sha(ocr_zip)
    cells=nb['cells']
    cells[0]['source']=['# 전체 게임 도구 시연 SFT → 짧은 PPO → 실제 플레이 비교\n\n',
        'RTX Pro6000·Internet OFF·정책712에서 시작. 기존 자동 제어기를 세 조건 모두 유지합니다. ',
        '15게임 공용 SFT 2epoch 후 G4 PPO 2cycle. Cavebots는 평가 전용. ',
        '학습 전·SFT 후·PPO 후 각각 16게임×2새시드, 독립 에이전트·순차 실시간 플레이. ',
        '고정 reference는 실제 정책258이며 KL beta/target=.02, PPO clip=.2. 도구 호출/검증 플래그 자체는 보상이 아닙니다. ',
        '11시간 세션 예산으로 중단 전 저장하며, 시간 부족 시 미완료 단계를 완료로 표시하지 않습니다.\n']
    init=''.join(cells[1]['source']).replace('/gga-context-ablation','/gga-tool-learning').replace('/gga-context-results','/gga-tool-learning-results')
    init=init.replace('USE_GPUS = 2','USE_GPUS = 1')
    init=init.replace("TRAINING_STAGE = 'diagnose'","TRAINING_STAGE = 'sft_ppo'")
    init=init.replace('CYCLES = 12','CYCLES = 2').replace('SFT_EPOCHS = 1','SFT_EPOCHS = 2')
    init+='\nimport hashlib\nmarkers=list(INPUT_ROOT.rglob("tool-learning-input.json"))\nassert len(markers)==1,markers\n'
    init+=f'assert hashlib.sha256(markers[0].read_bytes()).hexdigest()=={sha(dataset/"tool-learning-input.json")!r}\n'
    init+="TOOL_INPUT=markers[0].parent\nTOOL_PROOF=json.loads(markers[0].read_text())\nfor name,expected in TOOL_PROOF['files_sha256'].items():\n    if (TOOL_INPUT/name).is_file():\n        assert hashlib.sha256((TOOL_INPUT/name).read_bytes()).hexdigest()==expected,name\nruntime_manifests=[p for p in TOOL_INPUT.rglob('runtime-manifest.json') if hashlib.sha256(p.read_bytes()).hexdigest()==TOOL_PROOF['runtime_manifest_sha256']]\nassert len(runtime_manifests)<=1,runtime_manifests\nRUNTIME_INPUT=runtime_manifests[0].parent if runtime_manifests else TOOL_INPUT/'tool-runtime.zip'\nassert RUNTIME_INPUT.exists(),RUNTIME_INPUT\n"
    cells[1]['source']=init.splitlines(keepends=True)
    cells[3]['source']=('SOURCES = '+repr(sources)+"\nfor name,content in SOURCES.items():\n    (CONTROL/name).write_text(content,encoding='utf-8')\nsys.path.insert(0,str(CONTROL))\n").splitlines(keepends=True)
    setup=''.join(cells[6]['source']);setup=setup[:setup.index('EXPERIMENT=')]
    setup+="\nteacher_manifests=[p for p in TOOL_INPUT.rglob('manifest.json') if sha(p)==TOOL_PROOF['teacher_manifest_sha256']]\nassert len(teacher_manifests)<=1,teacher_manifests\nTEACHERS=teacher_manifests[0].parent if teacher_manifests else unpack(TOOL_INPUT/'tool-teachers.zip',WORK/'teacher-cache')\nassert sha(TEACHERS/'manifest.json')==TOOL_PROOF['teacher_manifest_sha256']\nassert sha(RUNTIME/'runtime-manifest.json')==TOOL_PROOF['runtime_manifest_sha256']\nPERCEPTION_SEARCH=INPUT_ROOT\nif not list(INPUT_ROOT.rglob('perception-input.json')):\n    archives=list(INPUT_ROOT.rglob('perception-offline-linux-py313.zip'))\n    assert len(archives)==1,archives\n"
    setup+=f"    assert sha(archives[0])=={ocr_zip_sha!r}\n    PERCEPTION_SEARCH=unpack(archives[0],WORK/'perception-input-cache')\n"
    setup+='CONFIG='+repr(cfg)+'\n'
    setup+="CONFIG.update(model=str(MODEL_DIR),sft_data=str(TEACHERS),initial_checkpoint=str(AUDIT_INPUT/'policies/policy712'),reference_checkpoint=str(AUDIT_INPUT/'policies/policy258'),input_root=str(PERCEPTION_SEARCH),session_deadline_unix=SESSION_START+11*3600-300)\n"
    setup+=f"CONFIG['perception_manifest_sha256']={ocr_sha!r}\n"
    setup+="config_path=CONTROL/'tool-learning.json'\nconfig_path.write_text(json.dumps(CONFIG,indent=2)+'\\n')\nprint('TOOL_LEARNING_PLAN',{'teachers':TOOL_PROOF['teacher_summary'],'initial_policy':712,'reference_policy':258,'stages':['pre-sft','sft','post-sft','ppo','post-ppo'],'evaluation_cases_per_stage':32,'ppo_candidates':120,'session_hours':11})\n"
    cells[6]['source']=setup.splitlines(keepends=True)
    launch="""import shlex
command=[sys.executable,'-u','-m','torch.distributed.run','--standalone','--nproc_per_node=1',str(CONTROL/'game_pipeline.py'),'--config',str(config_path),'--runtime',str(RUNTIME),'--out',str(OUTPUT)]
if RESUME_CHECKPOINT:command+=['--resume',str(RESUME_CHECKPOINT)]
print(shlex.join(command),flush=True)
with subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1) as child:
    try:
        for line in child.stdout:print(line,end='',flush=True)
        result=child.wait()
    except KeyboardInterrupt:
        child.terminate();raise
if result:raise RuntimeError(f'tool learning failed {result}; retained results in {OUTPUT}')
"""
    cells[7]['source']=launch.splitlines(keepends=True)
    cells[8]['source']=["state=json.loads((OUTPUT/'status.json').read_text())\nprint('TOOL_LEARNING_STATUS',state)\nassert state.get('status') in {'complete','paused'},state\nprint('Saved checkpoints:',OUTPUT/'checkpoints')\nprint('SFT comparison:',OUTPUT/'sft-comparison')\nprint('PPO comparison:',OUTPUT/'analysis.json')\n"]
    for i,cell in enumerate(cells):
        cell['id']='tool-learning-'+str(i)
        if cell['cell_type']=='code':
            cell['execution_count']=None;cell['outputs']=[];compile(''.join(cell['source']),'tool-learning cell'+str(i),'exec')
    notebook=deploy/'tool-learning.ipynb';dump(notebook,nb)
    meta=json.loads((parent/'kernel-metadata.json').read_text())
    meta.update(id='dannyahn/gga-hybrid-tool-sft-ppo-policy712',title='GGA Hybrid Tool SFT PPO Policy712',code_file=notebook.name)
    meta['dataset_sources']+=['dannyahn/gga-perception-offline-v1/1','dannyahn/gga-tool-learning-v1/1']
    dump(deploy/'kernel-metadata.json',meta)
    dump(out/'deployment.json',{'kernel':meta['id'],'private':meta['is_private'],'internet':meta['enable_internet'],
        'machine_shape':meta['machine_shape'],'notebook_sha256':sha(notebook),'input_sha256':sha(dataset/'tool-learning-input.json'),
        'sources_sha256':{n:hashlib.sha256(s.encode()).hexdigest() for n,s in sources.items()},'base_config':cfg})
    print(json.dumps({'deploy':str(deploy),'dataset':str(dataset),'rows':teacher_manifest['rows'],'new_tool_rows':teacher_manifest['new_tool_rows'],'zip_bytes':sum(p.stat().st_size for p in dataset.glob('*.zip'))},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=ROOT/'.tools/tool-learning-v1')
    p.add_argument('--teachers',type=Path,default=ROOT/'.tools/interaction-teachers-curated-v1')
    p.add_argument('--refresh',action='store_true');a=p.parse_args();prepare(a.out,a.teachers,a.refresh)
