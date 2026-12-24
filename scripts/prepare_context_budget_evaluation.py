"""Pin the actual SFT944 adapter and an optimizer-free Pro6000 re-evaluation."""
import ast,hashlib,json,shutil,sys
from scripts.prepare_tool_learning import ROOT,sha,dump,pack
from scripts.build_game_pipeline import CONTROLLERS


def prepare():
    out=ROOT/'.tools/context-budget-v1';deploy=out/'deploy';dataset=out/'dataset';bundle=out/'bundle'
    if (out/'deployment.json').exists():raise FileExistsError('keep prepared sources pinned')
    for p in (deploy,dataset,bundle):p.mkdir(parents=True,exist_ok=True)
    previous=ROOT/'.tools/tool-learning-v1';results=previous/'output-v1/gga-tool-learning-results'
    checkpoint=results/'checkpoints/sft-final'
    sys.path.insert(0,str(ROOT/'kaggle'))
    from game_pipeline import verify_checkpoint
    progress=verify_checkpoint(checkpoint)
    if progress.get('sft_steps')!=232:raise ValueError('requires completed SFT232 steps')
    # Inference export only. The complete resumable checkpoint remains locally.
    source_names=['policy.json',*[p.relative_to(checkpoint).as_posix() for p in (checkpoint/'adapter').rglob('*') if p.is_file()]]
    for name in source_names:
        dest=bundle/'policy944'/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(checkpoint/name,dest)
    shutil.copyfile(checkpoint/'checkpoint.json',bundle/'source-checkpoint-certificate.json')
    shutil.copyfile(results/'before.json',bundle/'before.json')
    info=json.loads((bundle/'policy944/policy.json').read_text())
    baseline=json.loads((bundle/'before.json').read_text())
    if info['policy_version']!=944 or baseline['weights_sha256']!=info['trainable_sha256']:raise ValueError('baseline and SFT weights differ')
    files={p.relative_to(bundle).as_posix():sha(p) for p in bundle.rglob('*') if p.is_file()}
    proof={'schema':'gga-context-eval-input-v1','policy_version':944,'sft_steps':232,'inference_export':True,
        'trainable_sha256':info['trainable_sha256'],'source_checkpoint_sha256':sha(checkpoint/'checkpoint.json'),
        'baseline_cases':len(baseline['episodes']),'files_sha256':files}
    dump(bundle/'context-eval-input.json',proof)
    pack(bundle,dataset/'context-eval-input.zip',[*files,'context-eval-input.json'])
    dump(dataset/'dataset-metadata.json',{'id':'dannyahn/gga-context-eval-policy944','title':'GGA Context Eval Policy944',
        'licenses':[{'name':'other'}],'description':'Private verified inference-only SFT944 adapter export and32 fixed baseline measurements. No optimizer or new training data. Complete resumable checkpoint retained separately.'})
    nb=json.loads((previous/'deploy/tool-learning.ipynb').read_text(encoding='utf-8'));cells=nb['cells']
    sources=ast.literal_eval(ast.parse(''.join(cells[3]['source'])).body[0].value)
    for name in [*CONTROLLERS,'frozen_policy.py','context_budget_evaluation.py']:
        sources[name]=(ROOT/'kaggle'/name).read_text(encoding='utf-8')
    cells[0]['source']=['# SFT944 문맥·조회 교정 후 실제 게임 재평가\n\n',
        'RTX Pro6000·Internet OFF. 실제 SFT944 가중치를 고정하며 optimizer/SFT/PPO를 실행하지 않습니다. ',
        '기존 자동 제어기는 유지합니다. 같은16게임×2시드·sampling seed·실시간 예산으로 기존 SFT 결과와 비교합니다. ',
        'Memory·Target·2048을 먼저 평가합니다. CPU 문맥 재현 검사를 실제 게임 성능으로 대신하지 않습니다.\n']
    init=''.join(cells[1]['source']).replace('/gga-tool-learning','/gga-context-budget')
    init=init.replace("TRAINING_STAGE = 'diagnose'","TRAINING_STAGE = 'evaluate'")
    cells[1]['source']=init.splitlines(keepends=True)
    cells[3]['source']=('SOURCES = '+repr(sources)+"\nfor name,content in SOURCES.items():\n    (CONTROL/name).write_text(content,encoding='utf-8')\nsys.path.insert(0,str(CONTROL))\n").splitlines(keepends=True)
    setup=''.join(cells[6]['source']);setup=setup[:setup.index('CONFIG=')]
    setup+="\nmarkers=list(INPUT_ROOT.rglob('context-eval-input.json'))\nif markers:\n    assert len(markers)==1,markers\n    EVAL_INPUT=markers[0].parent\nelse:\n    archives=list(INPUT_ROOT.rglob('context-eval-input.zip'))\n    assert len(archives)==1,archives\n"
    setup+=f"    assert sha(archives[0])=={sha(dataset/'context-eval-input.zip')!r}\n    EVAL_INPUT=unpack(archives[0],WORK/'evaluation-input-cache')\n"
    setup+=f"assert sha(EVAL_INPUT/'context-eval-input.json')=={sha(bundle/'context-eval-input.json')!r}\n"
    base=json.loads((results/'config.json').read_text())
    base.update(training_stage='evaluate',warmup_epochs=0,cycles=0)
    cfg={'base_config':base,'ppo_enabled':False,'perception_manifest_sha256':base['perception_manifest_sha256']}
    setup+='CONFIG='+repr(cfg)+'\n'
    setup+="CONFIG.update(input=str(EVAL_INPUT),model=str(MODEL_DIR),runtime=str(RUNTIME),input_root=str(PERCEPTION_SEARCH),warmup_data=str(TEACHERS),deadline_unix=SESSION_START+3*3600)\nconfig_path=CONTROL/'context-budget-evaluation.json'\nconfig_path.write_text(json.dumps(CONFIG,indent=2)+'\\n')\nprint('FROZEN_EVAL_PLAN',{'policy_version':944,'cases':32,'optimizer_created':False,'ppo_enabled':False,'priority':['Memory','Target','2048']})\n"
    cells[6]['source']=setup.splitlines(keepends=True)
    launch=''.join(cells[7]['source'])
    start=launch.index('command=');end=launch.index('\nprint(',start)
    launch=launch[:start]+"command=[sys.executable,'-u',str(CONTROL/'context_budget_evaluation.py'),'--config',str(config_path),'--out',str(OUTPUT)]"+launch[end:]
    cells[7]['source']=launch.splitlines(keepends=True)
    cells[8]['source']=["state=json.loads((OUTPUT/'status.json').read_text())\nprint('FROZEN_CONTEXT_EVALUATION',state)\nassert state['status']=='complete' and state['weights_unchanged'] and not state['optimizer_created'] and not state['ppo_enabled']\nprint('Actual comparison:',OUTPUT/'analysis.md')\n"]
    for i,cell in enumerate(cells):
        cell['id']='context-budget-'+str(i)
        if cell['cell_type']=='code':cell['execution_count']=None;cell['outputs']=[];compile(''.join(cell['source']),'context evaluation'+str(i),'exec')
    dump(deploy/'context-budget.ipynb',nb)
    meta=json.loads((previous/'published-source/kernel-metadata.json').read_text());meta.pop('id_no',None)
    meta.update(id='dannyahn/gga-context-budget-policy944',title='GGA Context Budget Policy944',code_file='context-budget.ipynb')
    meta['dataset_sources'].append('dannyahn/gga-context-eval-policy944/1')
    dump(deploy/'kernel-metadata.json',meta)
    dump(out/'deployment.json',{'kernel':meta['id'],'policy_version':944,'cases':32,'training':False,'ppo_enabled':False,
        'machine_shape':meta['machine_shape'],'internet':meta['enable_internet'],'notebook_sha256':sha(deploy/'context-budget.ipynb'),
        'input_manifest_sha256':sha(bundle/'context-eval-input.json'),
        'sources_sha256':{n:hashlib.sha256(s.encode()).hexdigest() for n,s in sources.items()}})
    print(json.dumps({'deploy':str(deploy),'dataset':str(dataset),'input_bytes':(dataset/'context-eval-input.zip').stat().st_size,'policy':944,'training':False},indent=2))


if __name__=='__main__':prepare()
