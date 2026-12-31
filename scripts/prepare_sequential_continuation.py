"""Continue the completed1215 policy for twelve fresh all-game PPO rounds."""
import copy
import json
import re
import shutil
import sys
import zipfile

from scripts.prepare_critic_ppo import ROOT, dump, sha
from scripts.notebook_source_archive import embedded_sources


def prepare():
    from human_play.paths import configure_runtime, RUNTIME
    configure_runtime(); sys.path.insert(0, str(RUNTIME))
    from critic_ppo_cycle import verify_resume_checkpoint
    from synchronous_ppo import all_game_cases, retry_case

    prior = ROOT / '.tools/sequential-ppo-dannyahn-v3'
    out = ROOT / '.tools/sequential-ppo-dannyahn-v4'
    if out.exists(): raise FileExistsError('preserve the prepared continuation')
    d = json.loads((prior / 'deployment.json').read_text())
    old_state = json.loads((prior / 'output/sequential-state.json').read_text())
    if old_state['status'] != 'complete' or old_state['round'] != 3:
        raise ValueError('a completed three-round source is required')
    original = prior / 'output' / old_state['checkpoint']
    verified = verify_resume_checkpoint(original)
    if verified['policy'] != 1215 or verified['digest'] != old_state['identity']['weights_sha256']:
        raise ValueError('wrong continuation policy')
    nb = json.loads((prior / 'deploy' / d['notebook_name']).read_text())
    sources = embedded_sources(nb)
    cfg = copy.deepcopy(d['config'])
    source_progress = json.loads((original / 'progress.json').read_text())['progress']
    seed_offset = old_state['round'] * cfg['episodes_per_game'] * len(cfg['train_games'])
    changes = {'training_rounds': 12, 'train_seed': cfg['train_seed'] + seed_offset,
        'sampling_seed': cfg['sampling_seed'] + seed_offset,
        'selected_policy': 1215, 'initial_trainable_sha256': verified['digest'],
        'sequential_source_actor_steps': source_progress['actor_optimizer_steps']}
    cfg.update(changes)
    # Keep the optimizer/RNG and exact checkpoint bytes, but never reuse1212-14
    # on-policy tensors as samples of1215. All444 episode slots are fresh.
    before_seeds = {retry_case(c, a)['seed'] for r in range(3)
        for c in all_game_cases(d['config'], r) for a in range(3)}
    after_seeds = {retry_case(c, a)['seed'] for r in range(12)
        for c in all_game_cases(cfg, r) for a in range(3)}
    if before_seeds & after_seeds or cfg['sequential_eval_seed'] in after_seeds:
        raise ValueError('continuation training seeds overlap old rounds or fixed evaluation')
    baseline = copy.deepcopy(old_state['evaluation'])
    expected = {(g, cfg['sequential_eval_seed']) for g in cfg['sequential_eval_games']}
    if {(m['game'], m['seed']) for m in baseline} != expected or any(
            m['policy_version'] != 1215 or m['status'] != 'complete' or not m['reward_valid'] for m in baseline):
        raise ValueError('previous final panel cannot serve as the1215 baseline')
    for metric in baseline:
        metric.update(arm='before-ppo', reused_from='dannyahn/gga-sequential-all-game-mc-ppo/3:after-ppo')

    stage = out / 'input'
    shutil.copytree(original, stage / 'checkpoint')
    dump(stage / 'baseline.json', baseline)
    provenance = {'source_kernel': d['kernel'], 'source_version': 3, 'source_policy': 1215,
        'source_checkpoint_sha256': verified['digest'], 'new_rounds': 12, 'new_episode_slots': 444,
        'source_actor_optimizer_steps': source_progress['actor_optimizer_steps'],
        'baseline_cases_reused': 4, 'old_on_policy_tensors_reused': 0,
        'fresh_seed_offset': seed_offset, 'policy_harness_reward_and_optimizer_settings_unchanged': True}
    dump(stage / 'provenance.json', provenance)
    # Preserve the reused evaluation's original traces as plain files, avoiding
    # nested ZIP behavior that previously interrupted offline Kaggle startup.
    with zipfile.ZipFile(prior / 'output/training-audit.zip') as archive:
        for member in archive.namelist():
            if not member.startswith('evaluation-') or not member.endswith(('.json', '.jsonl')):
                continue
            target = (stage / 'baseline-audit' / member).resolve()
            if not target.is_relative_to((stage / 'baseline-audit').resolve()):
                raise ValueError('unsafe audit member')
            target.parent.mkdir(parents=True, exist_ok=True); target.write_bytes(archive.read(member))
    spec = {'schema': 'gga-critic-ppo-input-v1', 'policy': 1215, 'policy_digest': verified['digest'],
        'files_sha256': {p.relative_to(stage).as_posix(): sha(p) for p in stage.rglob('*') if p.is_file()}}
    dump(stage / 'critic-input-manifest.json', spec)
    changes['critic_input_sha256'] = sha(stage / 'critic-input-manifest.json')
    cfg['critic_input_sha256'] = changes['critic_input_sha256']
    contract = copy.deepcopy(old_state['contract']); contract['config'].update(changes)
    state = {'schema': 'gga-sequential-ppo-v1', 'contract': contract,
        'identity': {'policy': 1215, 'weights_sha256': verified['digest']}, 'round': 0,
        'stage': 'collect', 'baseline': baseline, 'evaluation': [], 'round_reports': [],
        'optimizer_steps': 0, 'status': 'prepared', 'checkpoint': 'checkpoint'}
    dump(stage / 'sequential-state.json', state)
    cert = {'schema': 'gga-sequential-resume-v1', 'policy': 1215,
        'files_sha256': {p.relative_to(stage).as_posix(): sha(p) for p in stage.rglob('*') if p.is_file()}}
    dump(stage / 'resume-manifest.json', cert)
    upload = out / 'upload'; upload.mkdir()
    bundle = upload / 'critic-ppo-input.zip'
    with zipfile.ZipFile(bundle, 'w', zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
        for path in stage.rglob('*'):
            if path.is_file(): archive.write(path, path.relative_to(stage).as_posix())
    with zipfile.ZipFile(bundle) as archive:
        if archive.testzip(): raise ValueError('continuation archive CRC failed')
    dataset = 'dannyahn/gga-sequential-policy1215-rounds12-v1'
    dump(upload / 'dataset-metadata.json', {'id': dataset, 'title': 'GGA Policy1215 Twelve Round PPO',
        'licenses': [{'name': 'other'}],
        'description': 'Private authorized policy1215, optimizer, RNG and four fixed evaluation traces. Twelve fresh all-game PPO rounds; no credentials.'})
    resume_setup = '''
SEQUENTIAL_RESUME_ROOT=CRITIC_INPUT.resolve()
resume_manifest=SEQUENTIAL_RESUME_ROOT/'resume-manifest.json'
assert sha(resume_manifest)==__MANIFEST__, 'Wrong1215 continuation manifest'
resume_cert=json.loads(resume_manifest.read_text())
for member,expected in resume_cert['files_sha256'].items():
    path=(SEQUENTIAL_RESUME_ROOT/member).resolve()
    assert path.is_relative_to(SEQUENTIAL_RESUME_ROOT) and path.is_file() and sha(path)==expected, 'Continuation Input changed: '+member
'''.replace('__MANIFEST__', repr(sha(stage / 'resume-manifest.json')))
    for cell in nb['cells']:
        if cell['cell_type'] != 'code': continue
        text = ''.join(cell['source'])
        if cell.get('id') == 'branch-sft-setup-1':
            text, count = re.subn(r'^TRAINING_ROUNDS = .*$', 'TRAINING_ROUNDS = 12', text, flags=re.MULTILINE)
            if count != 1: raise ValueError('ambiguous round configuration')
        if cell.get('id') == 'branch-sft-config':
            text, count = re.subn(r'^CFG=.*$', lambda match: 'CFG=' + repr(cfg), text, flags=re.MULTILINE)
            if count != 1: raise ValueError('ambiguous config')
            text, count = re.subn(r'^ARCHIVE_SHA=.*$', 'ARCHIVE_SHA=' + repr(sha(bundle)), text, flags=re.MULTILINE)
            if count != 1: raise ValueError('ambiguous input archive')
            a = text.index('RESUME_MANIFEST_SHA=')
            b = text.index('if SEQUENTIAL_RESUME_ROOT:', a)
            text = text[:a] + resume_setup + '\n' + text[b:]
            text = text.replace("'policy':1194", "'policy':CFG['selected_policy']")
        compile(text, cell.get('id', 'cell'), 'exec')
        cell.update(source=text.splitlines(keepends=True), outputs=[], execution_count=None)
    if embedded_sources(nb) != sources:
        raise ValueError('continuation must not change the proven policy/harness code')
    nb['cells'][0]['source'] = ['# 정책1215에서 추가12라운드 MC PPO\n',
        '기존 최종4게임 평가를 기준선으로 재사용하고 새로운37게임 시드를12회 수집한다. '
        '전체 유효 호출2epoch PPO·새 시드 재시도·Pixel Hop 판독 교정 유지. 세션 상한11시간, 중단 시 저장 후 재개.\n']
    dump(out / 'deploy' / d['notebook_name'], nb)
    shutil.copyfile(out / 'deploy' / d['notebook_name'], ROOT / 'kaggle' / d['notebook_name'])
    metadata = json.loads((prior / 'deploy/kernel-metadata.json').read_text())
    metadata['dataset_sources'] = [n for n in metadata['dataset_sources'] if n not in {
        'dannyahn/gga-sequential-policy1212-v1', d['dataset']}]
    metadata['dataset_sources'].append(dataset)
    dump(out / 'deploy/kernel-metadata.json', metadata)
    shutil.copytree(prior / 'isolated-controller', out / 'isolated-controller')
    local = json.loads((prior / 'startup-config.json').read_text()); local.update(changes)
    local.update(critic_input=str(stage), initial_checkpoint=str(stage/'checkpoint'),
        resume_checkpoint=str(stage/'checkpoint'), sequential_resume_root=str(stage))
    dump(out / 'startup-config.json', local)
    d.update(config=cfg, dataset=dataset, upload_directory=str(upload), human_archive_path=str(bundle),
        human_archive_sha256=sha(bundle), human_manifest_sha256=cfg['critic_input_sha256'],
        notebook_sha256=sha(out / 'deploy' / d['notebook_name']),
        required_datasets=metadata['dataset_sources'], expected_prior_version=3, expected_version=4,
        prepared_only=True, resume_policy=1215, initial_policy=1215,
        source_checkpoint_reused_from=str(original), source_failure_preserved=None,
        sequential_resume_manifest_sha256=sha(stage/'resume-manifest.json'),
        cached_cases_reused=0, baseline_cases_reused=4, training_rounds=12,
        fresh_seed_offset=seed_offset, policy_and_harness_sources_unchanged=True,
        old_on_policy_buffers_reused=False, source_total_actor_steps=source_progress['actor_optimizer_steps'])
    for key in ['submitted_at', 'submitted_url', 'submitted_version']:
        d.pop(key, None)
    dump(out/'deployment.json', d); dump(out/'continuation-proof.json', provenance)
    print('TWELVE_ROUND_CONTINUATION_PREPARED', bundle.stat().st_size, 'bytes; policy1215; fresh444cases; reused4controls')


if __name__ == '__main__':
    prepare()
