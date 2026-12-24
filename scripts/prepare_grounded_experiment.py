"""Build portable grounded correction -> gated SFT -> fresh PPO experiment."""
import argparse
import ast
import json
import sys
from pathlib import Path

from scripts.build_game_pipeline import ROOT, CONTROLLERS, sha
sys.path.insert(0, str(ROOT/'kaggle'))
from pipeline_common import dump

MODULES = ['frozen_policy.py','context_budget_evaluation.py','context_experiment.py',
    'branch_credit.py','branch_rollout.py','branch_experiment.py','branch_timing.py',
    'grounded_candidates.py','failure_sampling.py','grounded_teacher.py','correction_data.py',
    'grounded_collection.py','grounded_experiment.py']


def prepare(out):
    out = out.resolve()
    if not out.is_relative_to(ROOT) or out.exists():
        raise ValueError('use a new project output folder')
    notebook = json.loads((ROOT/'kaggle/branch_learning_pipeline.ipynb').read_text(encoding='utf-8'))
    cells = notebook['cells']
    sources = ast.literal_eval(ast.parse(''.join(cells[3]['source'])).body[0].value)
    sources.update({name: (ROOT/'kaggle'/name).read_text(encoding='utf-8') for name in [*CONTROLLERS,*MODULES]})
    cells[3]['source'] = ('SOURCES = '+repr(sources)+
        "\nfor name,content in SOURCES.items():\n    (CONTROL/name).write_text(content,encoding='utf-8')\nsys.path.insert(0,str(CONTROL))\n").splitlines(keepends=True)
    setup = ''.join(cells[6]['source'])
    tree = ast.parse(setup)
    cfg = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
        and isinstance(n.targets[0], ast.Name) and n.targets[0].id == 'CONFIG')
    cfg.update(train_seeds=list(range(1971001,1971013)), eval_seeds=[1975001,1975002],
        sampling_seed=1973000, eval_sampling_seed=1977000, ppo_train_seed=1972001,
        learning_rate=5e-7, warmup_lr=2e-6, minibatch_calls_per_rank=8,
        max_seconds=11*3600, evaluation_reserve_seconds=1800,
        dataset={'max_seed_rounds':12,'retention_rows':96,'correction_replay':2,'sft_epochs':2,
            'train_gate':{'min_rows':64,'min_root_corrections':8,'min_rows_per_game':16,
                'min_seeds_per_game':2,'min_subagent_rows':8},
            'validation_gate':{'min_rows':16,'min_root_corrections':1,'min_rows_per_game':4,
                'min_seeds_per_game':1,'min_subagent_rows':2}},
        branch={'candidates':6,'policy_draws':4,'suffix_repeats':2,'nodes_per_episode':2,
            'horizon_steps':400,'horizon_seconds':40,'step_frames':4,'train_seconds':75,
            'call_frames':20,'discount_per_second':.99,'cost_cap':.001,'min_margin':1e-4,
            'cycles':1,'failure_sampling':True,'inference_only_suffix':True,
            'train_sampled_roots':True,'ppo_seed_rounds':6,'min_ppo_records':16,
            'ppo_horizon_seconds':25,'ppo_nodes_per_episode':4})
    setup = setup[:setup.index('CONFIG=')]+'CONFIG='+repr(cfg)+'\n'+"""
references=[p for p in INPUT_ROOT.rglob('adapter_model.safetensors')
            if p.parent.parent.name=='policy258' and sha(p)==CONFIG['reference_sha256']]
assert references,'actual frozen reference258 weights are required'
CONFIG.update(input=str(EVAL_INPUT),model=str(MODEL_DIR),runtime=str(RUNTIME),
    input_root=str(PERCEPTION_SEARCH),warmup_data=str(TEACHERS),
    initial_checkpoint=str(EVAL_INPUT/'policy944'),reference_checkpoint=str(references[0].parent.parent),
    deadline_unix=SESSION_START+11*3600)
config_path=CONTROL/'grounded-experiment.json'
config_path.write_text(json.dumps(CONFIG,indent=2)+'\\n')
print('GROUNDED_PLAN',{'initial_policy':944,'reference':258,'candidates':6,
 'arms':['frozen','group-ppo','sft','sft-ppo'],'data_gates':CONFIG['dataset'],
 'real_time_evaluation_games':CONFIG['eval_games'],'eval_seeds':CONFIG['eval_seeds'],
 'training_call_latency_seconds':1,'compute_matched':False,'official_kaggle_score':False})
"""
    cells[6]['source'] = setup.splitlines(keepends=True)
    cells[1]['source'] = ''.join(cells[1]['source']).replace('gga-branch-pilot','gga-grounded').splitlines(keepends=True)
    cells[7]['source'] = ''.join(cells[7]['source']).replace('branch_experiment.py','grounded_experiment.py').replace('branch pilot','grounded experiment').splitlines(keepends=True)
    cells[8]['source'] = ["print((OUTPUT/'status.json').read_text())\n","print('Real games:',OUTPUT/'versus-group/analysis.md')\n"]
    cells[0]['source'] = ['# 공개 객체·조작 설명 기반 실패 교정 SFT + PPO\n',
        '정책944에서 시작합니다. 기존 그룹 PPO와 새 교정 SFT, SFT 이후 새 궤적 PPO를 비교합니다. ',
        '실제 정책 궤적의 실패 지점에서 후보4~6개를 비교하며 강제 후보·공개 화면 교사 후속 행동은 SFT에만 사용합니다. ',
        'PPO는 실제로 표집하고 실행한 정책 root와 원래 행동만 학습하며 LOO 기준선을 씁니다. ',
        'reference258·KL .02·clip .2 유지. 데이터 품질 문턱 미달이면 학습하지 않습니다. ',
        '11시간 제한, RTX Pro6000, Internet OFF, 공식 대회 점수가 아닙니다.\n']
    for i, cell in enumerate(cells):
        cell['id'] = 'grounded-'+str(i)
        if cell['cell_type']=='code':
            cell['outputs'],cell['execution_count']=[],None
            compile(''.join(cell['source']), 'grounded cell '+str(i), 'exec')
    deploy=out/'deploy'
    dump(deploy/'grounded-learning.ipynb',notebook)
    dump(ROOT/'kaggle/grounded_learning_pipeline.ipynb',notebook)
    meta=json.loads((ROOT/'config/branch_kaggle.json').read_text())
    meta.update(id='dannyahn/gga-grounded-correction-sft-ppo',title='GGA Grounded Correction SFT PPO',code_file='grounded-learning.ipynb')
    dump(deploy/'kernel-metadata.json',meta)
    dump(out/'deployment.json',{'kernel':meta['id'],'internet':False,'machine_shape':meta['machine_shape'],
        'config':cfg,'notebook_sha256':sha(deploy/'grounded-learning.ipynb'),
        'sources_sha256':{n:__import__('hashlib').sha256(s.encode()).hexdigest() for n,s in sources.items()}})
    print('GROUNDED_PREPARED',deploy)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=ROOT/'.tools/grounded-learning-v1')
    prepare(p.parse_args().out)
