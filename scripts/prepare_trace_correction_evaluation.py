"""Freeze trace-based corrections; evaluate the same944 adapter, without training."""
import ast,hashlib,json,shutil,sys
from scripts.prepare_tool_learning import ROOT,sha,dump,pack
from scripts.build_game_pipeline import CONTROLLERS


def prepare(version=2,games=None):
    if version<2:raise ValueError('trace corrections start at version2')
    out=ROOT/f'.tools/context-budget-v{version}';deploy=out/'deploy';dataset=out/'dataset';bundle=out/'bundle';runtime=out/'runtime'
    if (out/'deployment.json').exists():raise FileExistsError('prepared sources must remain pinned')
    for p in (deploy,dataset,bundle,runtime):p.mkdir(parents=True,exist_ok=True)
    old=ROOT/'.tools/context-budget-v1';prior=old/'output-v1/gga-context-budget-results'
    status=json.loads((prior/'status.json').read_text())
    if status['status']!='complete' or not status['weights_unchanged'] or status['ppo_enabled']:raise ValueError('need completed frozen baseline')
    # Verify the source certificate before copying runtime assets. Overlay only
    # current Python packages, in a new directory; never edit the old runtime.
    pinned=ROOT/'.tools/tool-learning-v1/runtime';cert=json.loads((pinned/'runtime-manifest.json').read_text())
    for name,expected in cert['files_sha256'].items():
        source=(pinned/name).resolve()
        if not source.is_relative_to(pinned.resolve()) or sha(source)!=expected:raise ValueError('pinned runtime differs: '+name)
        dest=runtime/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,dest)
    for package in ('training','submission'):
        for source in (ROOT/package).rglob('*.py'):
            if '__pycache__' in source.parts:continue
            dest=runtime/source.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,dest)
    cert['purpose']='Frozen944 trace correction evaluation; no optimizer or PPO'
    cert['files_sha256']={p.relative_to(runtime).as_posix():sha(p) for p in sorted(runtime.rglob('*'))
        if p.is_file() and p.name!='runtime-manifest.json' and '__pycache__' not in p.parts}
    dump(runtime/'runtime-manifest.json',cert)
    pack(runtime,bundle/'trace-runtime.zip',[*cert['files_sha256'],'runtime-manifest.json'])
    # Reuse the already verified inference export, and independently check its
    # original complete checkpoint certificate.
    sys.path.insert(0,str(ROOT/'kaggle'))
    from game_pipeline import verify_checkpoint
    checkpoint=ROOT/'.tools/tool-learning-v1/output-v1/gga-tool-learning-results/checkpoints/sft-final'
    progress=verify_checkpoint(checkpoint)
    if progress['sft_steps']!=232:raise ValueError('SFT checkpoint differs')
    info=json.loads((checkpoint/'policy.json').read_text())
    if info['policy_version']!=944:raise ValueError('wrong policy')
    for source in [checkpoint/'policy.json',*(checkpoint/'adapter').rglob('*')]:
        if not source.is_file():continue
        dest=bundle/'policy944'/source.relative_to(checkpoint);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,dest)
    shutil.copyfile(checkpoint/'checkpoint.json',bundle/'source-checkpoint-certificate.json')
    dump(bundle/'baseline-status.json',status)
    episodes=json.loads((prior/'live-results.json').read_text())
    dump(bundle/'before.json',{'episodes':episodes,'weights_sha256':info['trainable_sha256'],
        'source':'dannyahn/gga-context-budget-policy944/1','adapter_digest':status['adapter_digest']})
    files={p.relative_to(bundle).as_posix():sha(p) for p in bundle.rglob('*') if p.is_file()}
    proof={'schema':'gga-trace-correction-input-v2','policy_version':944,'inference_export':True,
        'trainable_sha256':info['trainable_sha256'],'runtime_manifest_sha256':sha(runtime/'runtime-manifest.json'),
        'baseline_cases':len(episodes),'files_sha256':files}
    marker=f'trace-correction-input-v{version}.json';archive=f'trace-correction-input-v{version}.zip'
    dump(bundle/marker,proof);pack(bundle,dataset/archive,[*files,marker])
    dataset_id=f'dannyahn/gga-trace-corrections-policy944-v{version}'
    dump(dataset/'dataset-metadata.json',{'id':dataset_id,'title':f'GGA Trace Corrections Policy944 V{version}',
        'licenses':[{'name':'other'}],'description':'Private frozen policy944 adapter, verified game runtime and32 paired baseline measurements. Trace corrections only; no optimizer or training.'})
    nb=json.loads((old/'deploy/context-budget.ipynb').read_text());cells=nb['cells']
    sources=ast.literal_eval(ast.parse(''.join(cells[3]['source'])).body[0].value)
    for name in [*CONTROLLERS,'frozen_policy.py','context_budget_evaluation.py']:
        sources[name]=(ROOT/'kaggle'/name).read_text(encoding='utf-8')
    cells[0]['source']=['# 고정 정책944: Memory·Target trace 교정 비교\n\n',
        'RTX Pro6000·Internet OFF·PPO 보류. 가중치·시드·sampling seed·실시간 예산을 버전1과 동일하게 유지합니다. ',
        '중복 실행 결과 압축, 명시적 키 바인딩, 반복 대기 방지, 공개 프레임 기반 포인터 지연 보정을 비교합니다. ',
        '기존 자동 제어기는 유지하며 게임별 정답이나 native 상태로 행동을 선택하지 않습니다.\n']
    init=''.join(cells[1]['source']);init=init[:init.index('runtime_manifests=')]
    cells[1]['source']=init.splitlines(keepends=True)
    cells[3]['source']=('SOURCES = '+repr(sources)+"\nfor name,content in SOURCES.items():\n    (CONTROL/name).write_text(content,encoding='utf-8')\nsys.path.insert(0,str(CONTROL))\n").splitlines(keepends=True)
    discover=f"""
from pipeline_common import sha
markers=list(INPUT_ROOT.rglob({marker!r}))
if markers:
    assert len(markers)==1,markers
    EVAL_INPUT=markers[0].parent
else:
    archives=list(INPUT_ROOT.rglob({archive!r}))
    assert len(archives)==1,archives
    assert sha(archives[0])=={sha(dataset/archive)!r}
    EVAL_INPUT=unpack(archives[0],WORK/'trace-input-cache')
assert sha(EVAL_INPUT/{marker!r})=={sha(bundle/marker)!r}
runtime_manifests=[p for p in EVAL_INPUT.rglob('runtime-manifest.json') if sha(p)=={proof['runtime_manifest_sha256']!r}]
assert len(runtime_manifests)<=1,runtime_manifests
RUNTIME_INPUT=runtime_manifests[0].parent if runtime_manifests else EVAL_INPUT/'trace-runtime.zip'
if RUNTIME_INPUT.is_file():assert sha(RUNTIME_INPUT)=={files['trace-runtime.zip']!r}
"""
    install=''.join(cells[5]['source']).replace('if RUNTIME_INPUT is None:',discover+'\nif RUNTIME_INPUT is None:',1)
    cells[5]['source']=install.splitlines(keepends=True)
    prior_setup=''.join(cells[6]['source'])
    setup=prior_setup[prior_setup.index('teacher_manifests='):prior_setup.index("markers=list(INPUT_ROOT.rglob('context-eval-input.json'))")]
    setup=setup.replace("assert sha(RUNTIME/'runtime-manifest.json')==TOOL_PROOF['runtime_manifest_sha256']",f"assert sha(RUNTIME/'runtime-manifest.json')=={proof['runtime_manifest_sha256']!r}")
    config=next(ast.literal_eval(x.value) for x in ast.parse(prior_setup).body if isinstance(x,ast.Assign)
        and isinstance(x.targets[0],ast.Name) and x.targets[0].id=='CONFIG')
    config.update(input_manifest=marker,comparison_labels=['문맥 교정 v1','trace 교정 v2'])
    if games:config['evaluation_games']=games
    setup+='CONFIG='+repr(config)+'\n'
    setup+="CONFIG.update(input=str(EVAL_INPUT),model=str(MODEL_DIR),runtime=str(RUNTIME),input_root=str(PERCEPTION_SEARCH),warmup_data=str(TEACHERS),deadline_unix=SESSION_START+3*3600)\nconfig_path=CONTROL/'context-budget-evaluation.json'\nconfig_path.write_text(json.dumps(CONFIG,indent=2)+'\\n')\nprint('FROZEN_EVAL_PLAN',{'policy_version':944,'cases':32,'optimizer_created':False,'ppo_enabled':False,'baseline':'version1','priority':['Memory','Target','2048']})\n"
    if games:
        setup=setup.replace("'cases':32",f"'cases':{2*len(games)}")
        cells[0]['source']+=[f'\n이번 실행은 {games!r}의 기존 두 시드만 비교합니다. 전체 목록의 sampling seed 인덱스는 유지합니다.\n']
    cells[6]['source']=setup.splitlines(keepends=True)
    for i,c in enumerate(cells):
        c['id']=f'trace-correction-v{version}-'+str(i)
        if c['cell_type']=='code':c['execution_count']=None;c['outputs']=[];compile(''.join(c['source']),'trace evaluation'+str(i),'exec')
    dump(deploy/'context-budget.ipynb',nb)
    meta=json.loads((old/'deploy/kernel-metadata.json').read_text())
    meta['dataset_sources']=[s for s in meta['dataset_sources'] if not s.startswith('dannyahn/gga-context-eval-policy944')]
    meta['dataset_sources'].append(dataset_id+'/1');dump(deploy/'kernel-metadata.json',meta)
    dump(out/'deployment.json',{'kernel':meta['id'],'policy_version':944,'cases':2*len(games) if games else 32,'training':False,'ppo_enabled':False,
        'machine_shape':meta['machine_shape'],'internet':meta['enable_internet'],'notebook_sha256':sha(deploy/'context-budget.ipynb'),
        'input_manifest_sha256':sha(bundle/marker),'runtime_manifest_sha256':proof['runtime_manifest_sha256'],
        'sources_sha256':{n:hashlib.sha256(s.encode()).hexdigest() for n,s in sources.items()}})
    print(json.dumps({'deploy':str(deploy),'dataset':str(dataset),'input_bytes':(dataset/archive).stat().st_size,'policy':944,'training':False},indent=2))


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--version',type=int,default=2);p.add_argument('--games',nargs='+')
    a=p.parse_args();prepare(a.version,a.games)
