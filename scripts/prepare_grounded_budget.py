"""Prepare a bounded follow-up using the written output of the original run."""
import argparse
import ast
import json
import sys
from pathlib import Path
from scripts.build_game_pipeline import ROOT,CONTROLLERS,sha
from scripts.prepare_grounded_experiment import MODULES
sys.path.insert(0,str(ROOT/'kaggle'))
from pipeline_common import dump


def prepare(out,max_hours,source_dataset,source_manifest=None):
    out=out.resolve()
    if not out.is_relative_to(ROOT) or out.exists():raise ValueError('use a new project output folder')
    if not 1<=max_hours<=3:raise ValueError('budget continuation requires1..3 allocated GPU hours')
    notebook=json.loads((ROOT/'kaggle/grounded_learning_pipeline.ipynb').read_text(encoding='utf-8'))
    cells=notebook['cells']
    sources=ast.literal_eval(ast.parse(''.join(cells[3]['source'])).body[0].value)
    for name in [*CONTROLLERS,*MODULES,'grounded_budget.py']:
        sources[name]=(ROOT/'kaggle'/name).read_text(encoding='utf-8')
    cells[3]['source']=('SOURCES = '+repr(sources)+
        "\nfor name,content in SOURCES.items():\n    (CONTROL/name).write_text(content,encoding='utf-8')\nsys.path.insert(0,str(CONTROL))\n").splitlines(keepends=True)
    setup=''.join(cells[6]['source'])
    cfg=next(ast.literal_eval(n.value) for n in ast.parse(setup).body if isinstance(n,ast.Assign)
        and isinstance(n.targets[0],ast.Name) and n.targets[0].id=='CONFIG')
    cfg.update(max_seconds=round(max_hours*3600),evaluation_reserve_seconds=20*60,
        budget={'collection_seconds':90*60,'max_ppo_rounds':2,'preferred_min_records':16,
            'minimum_records':8,'minimum_games':2,'ppo_temperature':.8,'eval_temperature':.6,
            'horizons':{'general_memory_v1':12,'general_target_v1':12,'general_maze_v1':35}},
        quota_budget_seconds=round(max_hours*3600),
        resume_manifest_sha256=sha(source_manifest) if source_manifest else None)
    cfg['branch'].update(candidates=4,policy_draws=2,nodes_per_episode=3)
    setup=setup[:setup.index('CONFIG=')]+'CONFIG='+repr(cfg)+'\n'+"""
references=[p for p in INPUT_ROOT.rglob('adapter_model.safetensors')
            if p.parent.parent.name=='policy258' and sha(p)==CONFIG['reference_sha256']]
assert references,'actual frozen reference258 required'
source_candidates=[p.parent for p in INPUT_ROOT.rglob('resume-source.json')
    if json.loads(p.read_text()).get('parent_session')==387257053]
if not source_candidates:
    archives=list(INPUT_ROOT.rglob('grounded-resume-source.zip'))
    assert len(archives)==1,archives
    source_candidates=[unpack(archives[0],WORK/'resume-source')]
assert len(source_candidates)==1,source_candidates
SOURCE=source_candidates[0]
source_proof=json.loads((SOURCE/'resume-source.json').read_text())
assert source_proof['schema']=='gga-grounded-resume-source-v1' and source_proof['parent_session']==387257053
if CONFIG['resume_manifest_sha256']:
    assert sha(SOURCE/'resume-source.json')==CONFIG['resume_manifest_sha256'],'resume manifest changed'
for name,expected in source_proof['files_sha256'].items():
    path=(SOURCE/name).resolve()
    assert path.is_relative_to(SOURCE.resolve()) and sha(path)==expected,'resume input changed: '+name
CONFIG.update(input=str(EVAL_INPUT),model=str(MODEL_DIR),runtime=str(RUNTIME),
    input_root=str(PERCEPTION_SEARCH),warmup_data=str(TEACHERS),
    initial_checkpoint=str(EVAL_INPUT/'policy944'),reference_checkpoint=str(references[0].parent.parent),
    deadline_unix=SESSION_START+CONFIG['quota_budget_seconds'])
assert CONFIG['deadline_unix']-time.time()>1800,'not enough quota-safe time; do not load the model'
config_path=CONTROL/'grounded-budget.json'
config_path.write_text(json.dumps(CONFIG,indent=2)+'\\n')
print('GROUNDED_BUDGET_PLAN',{'source':str(SOURCE),'reuse_control':True,
 'reuse_sft_checkpoint':(SOURCE/'checkpoints/sft-final').is_dir(),'budget':CONFIG['budget'],
 'deadline_unix':CONFIG['deadline_unix'],'reference':258,'official_kaggle_score':False})
"""
    cells[6]['source']=setup.splitlines(keepends=True)
    cells[1]['source']=''.join(cells[1]['source']).replace('gga-grounded','gga-grounded-budget').splitlines(keepends=True)
    cells[7]['source']="""import shlex
command=[sys.executable,'-u','-m','torch.distributed.run','--standalone','--nproc_per_node=1',
    str(CONTROL/'grounded_budget.py'),'--config',str(config_path),'--source',str(SOURCE),'--out',str(OUTPUT)]
print(shlex.join(command),flush=True)
with subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1) as child:
    try:
        for line in child.stdout:print(line,end='',flush=True)
        code=child.wait()
    except KeyboardInterrupt:child.terminate();raise
if code:raise RuntimeError(f'budget continuation failed {code}; partial outputs retained')
""".splitlines(keepends=True)
    cells[8]['source']=["print((OUTPUT/'status.json').read_text())\n","print(OUTPUT/'versus-group/analysis.md')\n"]
    cells[0]['source']=['# 주간 GPU 잔여량에 맞춘 SFT + 짧은 PPO\n',
        '기존 실행의 자료·비교군·저장된 SFT 모델을 재사용합니다. SFT는 완료하지 않은 경우에만 이어서 실행합니다. ',
        'PPO는 새 정책 확률로 다시 수집하며90분 수집 예산·후속12/12/35초·후보4개·노드3개를 사용합니다. ',
        '목표16응답/3게임, 예산 종료시 최소8응답/2게임의 실제 native 신호가 있을 때만 PPO합니다. ',
        '학습 표집 temperature .8, 실제 비교 .6입니다. reference258·KL .02·clip .2 유지, ',
        '대기열 시간을 제외하고 VM 실행 시작부터 모든 출력/평가를 포함해 지정한 GPU 시간 이내에 마칩니다.\n']
    for i,cell in enumerate(cells):
        cell['id']='grounded-budget-'+str(i)
        if cell['cell_type']=='code':
            cell['outputs'],cell['execution_count']=[],None
            compile(''.join(cell['source']),f'budget cell{i}','exec')
    deploy=out/'deploy';dump(deploy/'grounded-budget.ipynb',notebook)
    dump(ROOT/'kaggle/grounded_budget_pipeline.ipynb',notebook)
    meta=json.loads((ROOT/'config/branch_kaggle.json').read_text())
    meta.update(id='dannyahn/gga-grounded-budget-continuation',title='GGA Grounded Budget Continuation',code_file='grounded-budget.ipynb')
    meta['dataset_sources'].append(source_dataset)
    dump(deploy/'kernel-metadata.json',meta)
    dump(out/'deployment.json',{'kernel':meta['id'],'parent_kernel':'dannyahn/gga-grounded-correction-sft-ppo',
        'parent_session':387257053,'reuse_controls':True,'allocated_gpu_budget_seconds':round(max_hours*3600),
        'config':cfg,'notebook_sha256':sha(deploy/'grounded-budget.ipynb'),
        'sources_sha256':{n:__import__('hashlib').sha256(s.encode()).hexdigest() for n,s in sources.items()}})
    print('GROUNDED_BUDGET_PREPARED',deploy)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True)
    p.add_argument('--max-hours',type=float,default=3)
    p.add_argument('--source-dataset',default='dannyahn/gga-grounded-resume-387257053')
    p.add_argument('--source-manifest',type=Path);args=p.parse_args()
    prepare(args.out,args.max_hours,args.source_dataset,args.source_manifest)
