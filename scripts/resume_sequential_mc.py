"""Audit and reuse the paused round after repairing the legacy delta validity gate."""
import copy
import hashlib
import json
from pathlib import Path
import shutil
import sys
import zipfile

from scripts.prepare_critic_ppo import ROOT, sha, dump
from scripts.notebook_source_archive import embedded_sources, pack


def prepare():
    from human_play.paths import configure_runtime, RUNTIME
    configure_runtime()
    sys.path.insert(0, str(RUNTIME))
    from critic_ppo_cycle import verify_resume_checkpoint
    from synchronous_ppo import RoundBuffer, digest
    from critic_gameplay import mc_reward_validity
    from call_advantage import records_for_episode
    from training.registry import get_game

    prior = ROOT / '.tools/sequential-ppo-v1'
    out = ROOT / '.tools/sequential-ppo-v2'
    if out.exists():
        raise FileExistsError('preserve the prepared recovery')
    original = prior / 'output'
    state = json.loads((original / 'sequential-state.json').read_text())
    receipt = json.loads((prior / 'run-upload.json').read_text())
    if state['status'] != 'paused' or state['stage'] != 'collect' or state['optimizer_steps'] != 0:
        raise ValueError('unexpected source stage')
    if state.get('collection_error') != 'invalid episode cannot complete collection coverage':
        raise ValueError('unexpected pause cause')
    checkpoint = original / state['checkpoint']
    verified = verify_resume_checkpoint(checkpoint)
    if verified['policy'] != 1212 or verified['digest'] != state['identity']['weights_sha256']:
        raise ValueError('wrong preserved source weights')
    d = json.loads((prior / 'deployment.json').read_text())
    cfg = copy.deepcopy(d['config'])
    cfg.update(state['contract']['config'])
    nb = json.loads((prior / 'deploy' / d['notebook_name']).read_text())
    sources = embedded_sources(nb)
    before_sources = sources.copy()
    changed = ['critic_gameplay.py', 'pipeline_common.py', 'call_advantage.py']
    for name in changed:
        sources[name] = (ROOT / 'kaggle' / name).read_text(encoding='utf-8')
    if {n for n in sources if sources[n] != before_sources[n]} != set(changed):
        raise ValueError('recovery must change only native MC validity/reporting')

    def code_digest(values):
        return digest({n: hashlib.sha256(s.encode()).hexdigest() for n, s in values.items()
                       if Path(n).parent == Path('.') and n.endswith('.py')})
    if code_digest(before_sources) != state['contract']['harness_sha256']:
        raise ValueError('old source does not match the collected behavior contract')
    new_contract = copy.deepcopy(state['contract'])
    new_contract['harness_sha256'] = code_digest(sources)
    buffer_root = original / 'round-buffers/round-0000'
    old_manifest = json.loads((buffer_root / 'manifest.json').read_text())
    cache = RoundBuffer(buffer_root, state['identity'], state['contract'], old_manifest['header']['cases'])
    records, metrics = cache.load()
    audited = []
    with zipfile.ZipFile(original / 'training-audit.zip') as archive:
        for metric in metrics:
            folder = Path(metric['folder']).name
            points = json.loads(archive.read(folder + '/native-points.json'))
            rows = [json.loads(line) for line in archive.read(folder + '/transitions.jsonl').splitlines()]
            game = get_game(metric['game'], store=RUNTIME / 'data/games')
            proof = mc_reward_validity(points, metric['game'], game.spec.scoring, cfg)
            if not proof['valid']:
                raise ValueError('cached native rewards are invalid: ' + folder)
            old = [r for r in records if r['episode'] == folder]
            rebuilt, _ = records_for_episode([r['sample'] for r in old], copy.deepcopy(points), rows,
                                             metric['game'], game.spec.scoring, cfg, folder)
            if len(old) != len(rebuilt):
                raise ValueError('cached call count differs')
            for a, b in zip(old, rebuilt):
                for key in ['mc_return', 'immediate_reward', 'duration_s', 'eligible', 'native_progress', 'game', 'episode']:
                    if a[key] != b[key]:
                        raise ValueError('cached reward/call changed: ' + key)
            audited.append({'game': metric['game'], 'calls': len(old), 'native_validity': proof,
                            'input_tokens_old_logps_and_schema': 'original tensor files unchanged',
                            'recomputed_returns_equal': True})
        mines = 'round-0-2-general_mines_v1-7501011'
        points = json.loads(archive.read(mines + '/native-points.json'))
        game = get_game('general_mines_v1', store=RUNTIME / 'data/games')
        failed_proof = mc_reward_validity(points, 'general_mines_v1', game.spec.scoring, cfg)
        if not failed_proof['valid']:
            raise ValueError('the reported legacy rejection is not repaired')
    if len(audited) != 2:
        raise ValueError('expected exactly two preserved episodes')

    stage = out / 'resume-input'
    shutil.copytree(checkpoint, stage / state['checkpoint'])
    shutil.copytree(original / 'round-buffers', stage / 'round-buffers')
    shutil.copyfile(original / 'training-audit.zip', stage / 'source-training-audit.zip')
    migrated = copy.deepcopy(state)
    migrated['contract'] = new_contract
    dump(stage / 'sequential-state.json', migrated)
    manifest_path = stage / 'round-buffers/round-0000/manifest.json'
    manifest = json.loads(manifest_path.read_text())
    manifest['header']['contract'] = new_contract
    dump(manifest_path, manifest)
    audit = {'source_kernel': receipt['kernel'], 'source_version': receipt['version'],
             'source_policy': 1212, 'source_weights_sha256': verified['digest'],
             'source_status': 'paused; no PPO update', 'changed_sources': changed,
             'source_contract_sha256': digest(state['contract']), 'target_contract_sha256': digest(new_contract),
             'migration_scope': 'native MC validity/reporting only; no changes to prompts, generation, actions or reward values',
             'cached_episodes': audited, 'rejected_mines_native_validity': failed_proof,
             'rejected_mines_replayed': True, 'cached_cases': len(cache.entries),
             'baseline_cases_reused': len(state['baseline'])}
    dump(stage / 'cache-migration.json', audit)
    cert = {'schema': 'gga-sequential-resume-v1', 'policy': 1212,
            'files_sha256': {p.relative_to(stage).as_posix(): sha(p) for p in stage.rglob('*') if p.is_file()}}
    dump(stage / 'resume-manifest.json', cert)
    upload = out / 'upload'
    upload.mkdir()
    bundle = upload / 'sequential-resume.zip'
    with zipfile.ZipFile(bundle, 'w', zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
        for path in stage.rglob('*'):
            if path.is_file():
                archive.write(path, path.relative_to(stage).as_posix())
    with zipfile.ZipFile(bundle) as archive:
        if archive.testzip():
            raise ValueError('resume ZIP CRC failed')
    dataset = 'hyeonsoo15/gga-sequential-resume1212-v1'
    dump(upload / 'dataset-metadata.json', {'id': dataset, 'title': 'GGA Sequential Resume1212 V1',
        'licenses': [{'name': 'other'}], 'description': 'Private audited1212 state, optimizer and two lossless on-policy episodes. Native MC validity repair; no credentials.'})

    cell = next(c for c in nb['cells'] if ''.join(c.get('source', [])).startswith('SOURCES = '))
    text = ''.join(cell['source'])
    cell['source'] = ('SOURCES = ' + repr(sources) + '\n' + text[text.index('for name,content in SOURCES.items():'):]).splitlines(keepends=True)
    for cell in nb['cells']:
        if cell['cell_type'] != 'code':
            continue
        text = ''.join(cell['source'])
        if cell.get('id') == 'branch-sft-config':
            text = 'CFG=' + repr(cfg) + '\n' + text.split('\n', 1)[1]
            setup = '''
RESUME_MANIFEST_SHA=__MANIFEST__
RESUME_ARCHIVE_SHA=__ARCHIVE__
resume_markers=[p for p in INPUT_ROOT.rglob('resume-manifest.json') if sha(p)==RESUME_MANIFEST_SHA]
if not resume_markers:
    resume_archives=[p for p in INPUT_ROOT.rglob('sequential-resume.zip') if sha(p)==RESUME_ARCHIVE_SHA]
    assert len(resume_archives)==1, 'Attach verified sequential resume Input'
    resume_unpacked=unpack(resume_archives[0],WORK/'sequential-resume')
    resume_markers=[p for p in resume_unpacked.rglob('resume-manifest.json') if sha(p)==RESUME_MANIFEST_SHA]
assert len(resume_markers)==1, 'Unique sequential resume manifest required'
SEQUENTIAL_RESUME_ROOT=resume_markers[0].parent.resolve()
resume_cert=json.loads(resume_markers[0].read_text())
for member, expected in resume_cert['files_sha256'].items():
    path=(SEQUENTIAL_RESUME_ROOT/member).resolve()
    assert path.is_relative_to(SEQUENTIAL_RESUME_ROOT) and sha(path)==expected, 'Resume Input changed: '+member
'''.replace('__MANIFEST__', repr(sha(stage / 'resume-manifest.json'))).replace('__ARCHIVE__', repr(sha(bundle)))
            text = text.replace('if SEQUENTIAL_RESUME_ROOT:', setup + '\nif SEQUENTIAL_RESUME_ROOT:')
        compile(text, cell.get('id', 'cell'), 'exec')
        cell.update(source=text.splitlines(keepends=True), outputs=[], execution_count=None)
    nb['cells'][0]['source'] = ['# 전체 게임 MC PPO: 중단된 수집 재개\n',
        '정책1212·기준4판·수집2판을 보존하고 지뢰찾기부터 이어간다. 이전 delta 검증과 native MC 원장을 분리하며 재시작 중복 보상은 차단한다.\n']
    pack(nb)
    dump(out / 'deploy' / d['notebook_name'], nb)
    shutil.copyfile(out / 'deploy' / d['notebook_name'], ROOT / 'kaggle' / d['notebook_name'])
    metadata = json.loads((prior / 'deploy/kernel-metadata.json').read_text())
    metadata['dataset_sources'].append(dataset)
    dump(out / 'deploy/kernel-metadata.json', metadata)
    for name, text in sources.items():
        path = out / 'isolated-controller' / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding='utf-8', newline='\n')
    local = json.loads((prior / 'startup-config.json').read_text())
    local.update(cfg, initial_checkpoint=str(ROOT/'.tools/policy-owned-ppo-v1/input/checkpoint'),
                 sequential_resume_root=str(stage), resume_checkpoint=str(stage / state['checkpoint']))
    dump(out / 'startup-config.json', local)
    d.update(config=cfg, dataset=dataset, upload_directory=str(upload), human_archive_path=str(bundle),
        human_archive_sha256=sha(bundle), notebook_sha256=sha(out / 'deploy' / d['notebook_name']),
        source_files_sha256={n: hashlib.sha256(s.encode()).hexdigest() for n, s in sources.items()},
        changed_training_files=changed, required_datasets=metadata['dataset_sources'],
        expected_prior_version=1, expected_version=2, prepared_only=True,
        source_failure_preserved=str(prior), sequential_resume_manifest_sha256=sha(stage / 'resume-manifest.json'),
        cached_cases_reused=2, baseline_cases_reused=4)
    for key in ['submitted_at', 'submitted_url', 'submitted_version']:
        d.pop(key, None)
    dump(out / 'deployment.json', d)
    dump(out / 'cache-migration.json', audit)
    print('SEQUENTIAL_MC_RESUME_PREPARED', bundle.stat().st_size, 'bytes; two cases and four controls reused', flush=True)


if __name__ == '__main__':
    prepare()
