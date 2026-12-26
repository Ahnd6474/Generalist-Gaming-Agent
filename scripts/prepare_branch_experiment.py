"""Prepare a private Internet-OFF RTX Pro6000 branch-learning pilot notebook.

Reuses already uploaded, SHA-pinned policy944/runtime/reference258 inputs. It
creates a new notebook; previous frozen experiments and their outputs survive.
"""
from __future__ import annotations

import argparse
import ast
import json
import sys
from pathlib import Path

from scripts.build_game_pipeline import CONTROLLERS, ROOT, sha
sys.path.insert(0, str(ROOT/'kaggle'))
from pipeline_common import dump


def prepare(out):
    out = out.resolve()
    if not out.is_relative_to(ROOT) or out.exists():
        raise ValueError('use a new project output directory')
    # The checked-in notebook is the portable template. Regeneration must not
    # require an ignored historical handoff or an old local experiment folder.
    notebook = json.loads((ROOT/'kaggle/branch_learning_pipeline.ipynb').read_text(encoding='utf-8'))
    cells = notebook['cells']
    sources = ast.literal_eval(ast.parse(''.join(cells[3]['source'])).body[0].value)
    for name in [*CONTROLLERS, 'frozen_policy.py', 'context_budget_evaluation.py', 'context_experiment.py',
                 'branch_credit.py', 'branch_rollout.py', 'branch_experiment.py',
                 'branch_timing.py', 'training_clock.py', 'policy_continuation.py', 'grounded_candidates.py', 'grounded_teacher.py',
                 'failure_sampling.py']:
        sources[name] = (ROOT/'kaggle'/name).read_text(encoding='utf-8')
    cells[3]['source'] = ('SOURCES = '+repr(sources)+
        "\nfor name,content in SOURCES.items():\n    (CONTROL/name).write_text(content,encoding='utf-8')\nsys.path.insert(0,str(CONTROL))\n").splitlines(keepends=True)
    setup = ''.join(cells[6]['source'])
    tree = ast.parse(setup)
    previous = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                    and isinstance(n.targets[0], ast.Name) and n.targets[0].id == 'CONFIG')
    cfg = {**previous.get('base_config', previous), 'input_manifest': previous['input_manifest'],
           'training_stage': 'ppo', 'require_all_games': False, 'cycles': 0,
           'train_games': ['general_memory_v1', 'general_target_v1', 'general_maze_v1'],
           'eval_games': ['general_memory_v1', 'general_target_v1', 'general_maze_v1', 'external_2048_v2'],
           'train_seeds': [1961001, 1961002], 'eval_seeds': [1965001, 1965002],
           'sampling_seed': 1963000, 'eval_sampling_seed': 1967000,
           'learning_rate': 5e-7, 'warmup_lr': 1e-6, 'ppo_epochs': 2,
           'eval_seconds': 60, 'eval_seconds_by_game': {}, 'max_seconds': 3*3600,
           'branch': {'candidates': 4, 'policy_draws': 2, 'suffix_repeats': 2,
                      'nodes_per_episode': 2, 'horizon_steps': 12, 'step_frames': 10,
                      'train_seconds': 12, 'cycles': 1, 'cost_cap': .001, 'min_margin': 1e-4}}
    setup = setup[:setup.index('CONFIG=')]
    setup += 'CONFIG='+repr(cfg)+'\n'
    setup += """
references=[p for p in INPUT_ROOT.rglob('adapter_model.safetensors')
            if p.parent.parent.name=='policy258' and sha(p)==CONFIG['reference_sha256']]
assert references,'actual frozen reference258 weights are required'
CONFIG.update(input=str(EVAL_INPUT),model=str(MODEL_DIR),runtime=str(RUNTIME),
    input_root=str(PERCEPTION_SEARCH),warmup_data=str(TEACHERS),
    initial_checkpoint=str(EVAL_INPUT/'policy944'),reference_checkpoint=str(references[0].parent.parent),
    deadline_unix=SESSION_START+3*3600)
config_path=CONTROL/'branch-experiment.json'
config_path.write_text(json.dumps(CONFIG,indent=2)+'\\n')
print('BRANCH_PILOT_PLAN',{'initial_policy':944,'reference':258,'candidates':CONFIG['branch']['candidates'],
 'arms':['frozen','group-ppo','branch-vine-sft'],'real_time_evaluation_games':CONFIG['eval_games'],
 'seeds':CONFIG['eval_seeds'],'training_environment':'fixed-step verified replay',
 'compute_matched':False,'official_kaggle_score':False})
"""
    cells[6]['source'] = setup.splitlines(keepends=True)
    init = ''.join(cells[1]['source']).replace('gga-context-budget-results', 'gga-branch-pilot-results')
    init = init.replace('gga-context-budget', 'gga-branch-pilot')
    unused = {'DATA_INPUTS', 'RESUME_CHECKPOINT', 'INITIAL_CHECKPOINT', 'REFERENCE_CHECKPOINT',
              'REFERENCE_KIND', 'USE_GPUS', 'CYCLES', 'MAX_SECONDS', 'TRAINING_STAGE',
              'SFT_EPOCHS', 'RUN_ENVIRONMENT_SMOKE', 'EVALUATION_SUBSET'}
    init = '\n'.join(line for line in init.splitlines() if line.split('=', 1)[0].strip() not in unused)+'\n'
    cells[1]['source'] = init.splitlines(keepends=True)
    cells[0]['source'] = [
        '# 실제 궤적 분기 학습: LOLS/Vine 방식 짧은 대조 실험\n\n',
        '동일 정책944에서 고정 모델·전체 궤적 그룹 PPO·분기 PPO+교정 SFT를 비교합니다. ',
        '후보4개, 실제 결정 지점2개/게임, 정책 root draw2개, 후속 실행2회. 재귀 분기는 없습니다. ',
        'Memory·Target·Maze로 학습하고 2048을 포함해 조건별8판을 독립 실시간 평가합니다. ',
        '강제 후보는 교정 SFT로만 학습합니다. reference258·KL .02·clip .2를 유지합니다. ',
        '두 학습군의 계산량은 일치시키지 않은 탐색 실험이며 공식 대회 점수가 아닙니다.\n']
    cells[7]['source'] = """import shlex
command=[sys.executable,'-u','-m','torch.distributed.run','--standalone','--nproc_per_node=1',
         str(CONTROL/'branch_experiment.py'),'--config',str(config_path),'--out',str(OUTPUT)]
print(shlex.join(command),flush=True)
with subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1) as child:
    try:
        for line in child.stdout:print(line,end='',flush=True)
        code=child.wait()
    except KeyboardInterrupt:
        child.terminate();raise
if code:raise RuntimeError(f'branch pilot failed {code}; retained partial outputs in {OUTPUT}')
""".splitlines(keepends=True)
    cells[8]['source'] = ["print((OUTPUT/'status.json').read_text())\n",
                          "print('Real-game comparison:',OUTPUT/'branch-vs-group/analysis.md')\n"]
    for i, cell in enumerate(cells):
        cell['id'] = 'branch-pilot-'+str(i)
        if cell['cell_type'] == 'code':
            cell['outputs'], cell['execution_count'] = [], None
            compile(''.join(cell['source']), 'branch pilot cell '+str(i), 'exec')
    deploy = out/'deploy'
    dump(deploy/'branch-pilot.ipynb', notebook)
    dump(ROOT/'kaggle/branch_learning_pipeline.ipynb', notebook)
    meta = json.loads((ROOT/'config/branch_kaggle.json').read_text())
    meta.update(id='dannyahn/gga-lols-vine-branch-pilot', title='GGA LOLS Vine Branch Pilot',
                code_file='branch-pilot.ipynb')
    dump(deploy/'kernel-metadata.json', meta)
    dump(out/'deployment.json', {'kernel': meta['id'], 'machine_shape': meta['machine_shape'],
        'internet': False, 'initial_policy': 944, 'reference_policy': 258, 'config': cfg,
        'notebook_sha256': sha(deploy/'branch-pilot.ipynb'),
        'sources_sha256': {n: __import__('hashlib').sha256(s.encode()).hexdigest() for n, s in sources.items()}})
    print('BRANCH_PILOT_PREPARED', deploy)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--out', type=Path, default=ROOT/'.tools/branch-pilot-v1')
    prepare(p.parse_args().out)
