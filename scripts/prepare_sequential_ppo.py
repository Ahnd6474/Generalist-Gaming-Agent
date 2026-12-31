"""Prepare (never launch) the all-game round notebook using existing offline Input."""
import copy
import hashlib
import json
import shutil

from scripts.prepare_critic_ppo import ROOT, sha, dump
from scripts.notebook_source_archive import embedded_sources, pack


def prepare():
    source = ROOT / '.tools/policy-owned-ppo-v1'
    out = ROOT / '.tools/sequential-ppo-v1'
    if (out / 'launch-intent.json').exists() or (out / 'run-upload.json').exists():
        raise ValueError('never change a submitted sequential experiment')
    old = json.loads((source / 'deployment.json').read_text())
    cfg = copy.deepcopy(old['config'])
    cfg.update(execution_mode='all_game_rounds', require_all_games=True,
        training_rounds=3, episodes_per_game=1, max_update_calls_per_episode=None,
        main_update_steps=None, ppo_epochs=2, max_seconds=39600,
        evaluation_reserve_seconds=0, checkpoint_margin_seconds=120,
        train_seed=7501000, sampling_seed=7503000, critic_epochs=0,
        sequential_eval_games=['general_target_v1','general_tower_v2','general_memory_v1','asteroid_capitalist'],
        sequential_eval_seed=8505001, sequential_eval_sampling_seed=8507000,
        sequential_resume_root=None, sequential_source_actor_steps=48,
        rehearsal_rows=0, branch_audit_enabled=False, resume_evaluate_first=False)
    cfg.pop('carried_best_checkpoint', None)
    cfg.pop('sequential_contract', None)
    nb = json.loads((source / 'deploy' / old['notebook_name']).read_text())
    sources = embedded_sources(nb)
    changed = ['critic_ppo_cycle.py','clipped_call_ppo.py','call_value.py',
               'sequential_ppo_cycle.py','synchronous_ppo.py']
    for name in changed:
        sources[name] = (ROOT / 'kaggle' / name).read_text(encoding='utf-8')
    cell = next(c for c in nb['cells'] if ''.join(c.get('source',[])).startswith('SOURCES = '))
    tail = ''.join(cell['source']); tail = tail[tail.index('for name,content in SOURCES.items():'):]
    cell['source'] = ('SOURCES = ' + repr(sources) + '\n' + tail).splitlines(keepends=True)
    for cell in nb['cells']:
        if cell['cell_type'] != 'code':
            continue
        text = ''.join(cell['source'])
        if cell.get('id') == 'branch-sft-setup-1':
            text = text.replace('MAX_SECONDS = 7200', 'MAX_SECONDS = 39600')
            text = text.replace("OUTPUT = Path('/kaggle/working/gga-critic-ppo-results')",
                                "OUTPUT = Path('/kaggle/working/gga-sequential-ppo-results')")
            text += '''
# 시간 대신 완료할 라운드/판수로 학습량을 지정한다.
TRAINING_ROUNDS = 3
EPISODES_PER_GAME = 1
PPO_EPOCHS = 2
EVALUATION_GAMES = ['general_target_v1','general_tower_v2','general_memory_v1','asteroid_capitalist']
SEQUENTIAL_RESUME_ROOT = None # 연결한 이전 Output의 결과 폴더; 새 실행은 None
'''
            text = text.replace("# 기본 SFT→평가. 선택: 'sft_ppo', 'ppo'", '# 전체 게임 순차 MC PPO')
        if cell.get('id') == 'branch-sft-config':
            text = 'CFG=' + repr(cfg) + '\n' + text.split('\n', 1)[1]
            marker = "CONFIG=CONTROL/'critic-ppo.json'"
            resume = '''
if SEQUENTIAL_RESUME_ROOT:
    resume_root=Path(SEQUENTIAL_RESUME_ROOT).resolve()
    sequence=json.loads((resume_root/'sequential-state.json').read_text())
    RESUME_CHECKPOINT=(resume_root/sequence['checkpoint']).resolve()
    assert RESUME_CHECKPOINT.is_relative_to(resume_root), 'Invalid resume checkpoint path'
    CFG.update(sequential_resume_root=str(resume_root),resume_checkpoint=str(RESUME_CHECKPOINT))
'''
            text = text.replace(marker, '''
CFG.update(training_rounds=TRAINING_ROUNDS,episodes_per_game=EPISODES_PER_GAME,
           ppo_epochs=PPO_EPOCHS,max_seconds=MAX_SECONDS,sequential_eval_games=EVALUATION_GAMES)
CFG.update(deadline_unix=SESSION_START+MAX_SECONDS,session_deadline_unix=SESSION_START+MAX_SECONDS)
''' + resume + '\n' + marker)
        compile(text, cell.get('id','cell'), 'exec')
        cell.update(source=text.splitlines(keepends=True), outputs=[], execution_count=None)
    nb['cells'][0]['source'] = ['# 전체 게임 순차 수집 · MC PPO\n',
        '정책1212에서 시작. 37게임 모두 1판씩 수집한 후 유효 호출 전체로 PPO 2epoch, 총 3라운드. '
        '평가는 Target·Tower·Memory·Asteroid 고정 4게임만 전후에 수행. '
        '11시간은 세션 저장 경계이며 미완료 작업은 paused로 보존한다. 자동 제어기 없음.\n']
    # Losslessly packed sources stay below Kaggle's 1 MB notebook source limit.
    pack(nb)
    name = 'sequential_mc_ppo.ipynb'
    dump(out / 'deploy' / name, nb)
    shutil.copyfile(out / 'deploy' / name, ROOT / 'kaggle' / name)
    metadata = json.loads((source / 'deploy/kernel-metadata.json').read_text())
    metadata.update(id='hyeonsoo15/gga-sequential-all-game-mc-ppo',
                    title='GGA Sequential All Game MC PPO', code_file=name)
    dump(out / 'deploy/kernel-metadata.json', metadata)
    reused = json.loads((source / 'dataset-upload.json').read_text())
    dump(out / 'dataset-upload.json', {**reused, 'reused_from':str(source),
                                      'archive_sha256':old['human_archive_sha256']})
    for filename, text in sources.items():
        path = out / 'isolated-controller' / filename
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(text,encoding='utf-8',newline='\n')
    local = json.loads((source / 'startup-config.json').read_text())
    local.update(cfg)
    local.update(critic_input=str(source / 'input'), initial_checkpoint=str(source / 'input/checkpoint'),
                 resume_checkpoint=str(source / 'input/checkpoint'))
    dump(out / 'startup-config.json', local)
    deployment = {**old, 'profile':'hyeonsoo15', 'kernel':metadata['id'], 'notebook_name':name, 'config':cfg,
        'notebook_sha256':sha(out / 'deploy' / name),
        'source_files_sha256':{n:hashlib.sha256(s.encode()).hexdigest() for n,s in sources.items()},
        'changed_training_files':changed, 'execution_mode':'all_game_rounds',
        'result_prefix':'gga-sequential-ppo-results/', 'prepared_only':True,
        'source_checkpoint_reused_from':str(source / 'input/checkpoint'),
        'fixed_evaluation_games':cfg['sequential_eval_games']}
    deployment.pop('expected_prior_version',None)
    deployment.pop('expected_version',None)
    dump(out / 'deployment.json', deployment)
    print('SEQUENTIAL_PPO_PREPARED', name, '37 games / 3 rounds; not submitted')


if __name__ == '__main__':
    prepare()
