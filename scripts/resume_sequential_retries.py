"""Preserve the on-policy buffer and retry unexecuted episodes on fresh seeds."""
import copy
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys
import zipfile

from scripts.prepare_critic_ppo import ROOT, dump, sha
from scripts.notebook_source_archive import embedded_sources, pack


def prepare(*, version=2, repair_lifecycle=False):
    from human_play.paths import configure_runtime, RUNTIME
    configure_runtime(); sys.path.insert(0, str(RUNTIME))
    from critic_ppo_cycle import verify_resume_checkpoint
    from synchronous_ppo import RoundBuffer, digest

    prior = ROOT / '.tools/sequential-ppo-dannyahn-v1'
    out = ROOT / f'.tools/sequential-ppo-dannyahn-v{version}'
    if out.exists():
        raise FileExistsError('preserve the prepared retry deployment')
    original = prior / 'output'
    state = json.loads((original / 'sequential-state.json').read_text())
    if (state['status'], state['stage'], state['optimizer_steps'], state.get('collection_error')) != (
            'paused', 'collect', 0, 'episode has no eligible model calls'):
        raise ValueError('unexpected source pause')
    verified = verify_resume_checkpoint(original / state['checkpoint'])
    if verified['policy'] != 1212 or verified['digest'] != state['identity']['weights_sha256']:
        raise ValueError('source actor changed')
    d = json.loads((prior / 'deployment.json').read_text())
    cfg = copy.deepcopy(d['config']); cfg['collection_max_attempts'] = 3
    nb = json.loads((prior / 'deploy' / d['notebook_name']).read_text())
    sources = embedded_sources(nb); before = dict(sources)
    changed = ['synchronous_ppo.py', 'sequential_ppo_cycle.py']
    if repair_lifecycle:
        changed.append('critic_gameplay.py')
    for name in changed:
        sources[name] = (ROOT / 'kaggle' / name).read_text(encoding='utf-8')
    if {n for n in sources if sources[n] != before[n]} != set(changed):
        raise ValueError('unexpected deployment changes')
    source_digest = lambda values: digest({n: hashlib.sha256(s.encode()).hexdigest()
        for n, s in values.items() if Path(n).parent == Path('.') and n.endswith('.py')})
    if source_digest(before) != state['contract']['harness_sha256']:
        raise ValueError('collected behavior source differs')
    contract = copy.deepcopy(state['contract'])
    contract['harness_sha256'] = source_digest(sources)
    contract['config']['collection_max_attempts'] = 3
    old_root = original / 'round-buffers/round-0000'
    manifest = json.loads((old_root / 'manifest.json').read_text())
    buffer = RoundBuffer(old_root, state['identity'], state['contract'], manifest['header']['cases'])
    records, metrics = buffer.load()
    if len(metrics) != 17:
        raise ValueError('expected seventeen preserved cases')

    stage = out / 'resume-input'
    shutil.copytree(original / state['checkpoint'], stage / state['checkpoint'])
    shutil.copytree(original / 'round-buffers', stage / 'round-buffers')
    shutil.copyfile(original / 'training-audit.zip', stage / 'source-training-audit.zip')
    migrated = copy.deepcopy(state); migrated['contract'] = contract
    dump(stage / 'sequential-state.json', migrated)
    manifest['header']['contract'] = contract
    dump(stage / 'round-buffers/round-0000/manifest.json', manifest)
    target = RoundBuffer(stage / 'round-buffers/round-0000', state['identity'], contract, manifest['header']['cases'])
    # The rejected first attempt has no saved tensors. Its raw response, trace,
    # reward ledger and ineligibility proof are preserved in the source audit.
    # Persist the attempted case without fabricating a trainable sample.
    case = manifest['header']['cases'][17]
    if case['game'] != 'independent_pixel_hop_v1':
        raise ValueError('unexpected failed game')
    folder = f'round-0-17-{case["game"]}-{case["seed"]}'
    with zipfile.ZipFile(stage / 'source-training-audit.zip') as archive:
        credit = json.loads(archive.read(folder + '/call-value-credit.json'))
        episode = json.loads(archive.read(folder + '/episode.json'))
        if not credit['calls'] or any(c['eligible'] for c in credit['calls']):
            raise ValueError('failed attempt contains potentially learnable calls')
        if not episode['mc_reward_validity']['valid']:
            raise ValueError('failed attempt has invalid rewards')
        metric = dict(episode, reward_valid=True, raw_score=episode['raw_best'], folder=folder,
            audit_only_calls=len(credit['calls']), raw_calls_source='source-training-audit/' + folder,
            tensor_status='not saved by the old rejection; all calls proven ineligible')
        target.commit(17, [], metric, attempt=0, max_attempts=3)
        members = {i.filename: hashlib.sha256(archive.read(i)).hexdigest()
                   for i in archive.infolist() if not i.is_dir()}
    if target.contains(17) or target.next_attempt(17) != 1:
        raise ValueError('Pixel Hop must resume on a fresh seed, not be silently skipped')
    retained, _ = target.load()
    if len(retained) != len(records):
        raise ValueError('preserved calls lost')
    for item in manifest['entries'].values():
        if sha(target.root / item['file']) != item['sha256']:
            raise ValueError('preserved tensor payload changed')
    audit = {'source_kernel': d['kernel'], 'source_version': 1, 'policy': 1212,
        'weights_sha256': verified['digest'], 'cached_cases': 17, 'cached_calls': len(records),
        'eligible_cached_calls': sum(r['eligible'] for r in records), 'baseline_cases_reused': len(state['baseline']),
        'changed_sources': changed, 'changed_behavior': False,
        'scope': 'fresh-seed retries and pinned Pixel Hop reader lifecycle repair; preserved17-game tensors, generated tokens, old probabilities and rewards unchanged',
        'lifecycle_reader_repaired': repair_lifecycle,
        'reader_repair_cached_game_calls': 0,
        'old_contract_sha256': digest(state['contract']), 'new_contract_sha256': digest(contract),
        'first_pixel_hop_attempt': 'audit only; no executed action; retry on next deterministic fresh seed',
        'max_attempts_per_game': 3, 'exhaustion': 'audit absence of learnable calls; continue other games; retry with new seeds next round'}
    dump(stage / 'cache-migration.json', audit)
    cert = {'schema': 'gga-sequential-resume-v1', 'policy': 1212,
        'files_sha256': {p.relative_to(stage).as_posix(): sha(p) for p in stage.rglob('*') if p.is_file()}}
    dump(stage / 'resume-manifest.json', cert)
    upload = out / 'upload'; upload.mkdir()
    bundle = upload / 'sequential-resume.zip'
    with zipfile.ZipFile(bundle, 'w', zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
        for path in stage.rglob('*'):
            if path.is_file(): archive.write(path, path.relative_to(stage).as_posix())
    with zipfile.ZipFile(bundle) as archive:
        if archive.testzip(): raise ValueError('resume archive CRC failed')
    dataset = f'dannyahn/gga-sequential-resume1212-v{version}'
    dump(upload / 'dataset-metadata.json', {'id': dataset, 'title': f'GGA Sequential Resume1212 V{version}',
        'licenses': [{'name': 'other'}],
        'description': 'Private authorized on-policy checkpoint, seventeen retained cases, failed-attempt audit and fresh-seed retries. No credentials.'})
    cell = next(c for c in nb['cells'] if ''.join(c.get('source', [])).startswith('SOURCES = '))
    text = ''.join(cell['source'])
    cell['source'] = ('SOURCES = ' + repr(sources) + '\n' + text[text.index('for name,content in SOURCES.items():'):]).splitlines(keepends=True)
    for c in nb['cells']:
        if c['cell_type'] != 'code': continue
        text = ''.join(c['source'])
        if c.get('id') == 'branch-sft-config':
            for pattern, replacement in [
                (r'^CFG=.*$', 'CFG=' + repr(cfg)),
                (r'^RESUME_MANIFEST_SHA=.*$', 'RESUME_MANIFEST_SHA=' + repr(sha(stage / 'resume-manifest.json'))),
                (r'^RESUME_ARCHIVE_SHA=.*$', 'RESUME_ARCHIVE_SHA=' + repr(sha(bundle))),
                (r'^EXPANDED_AUDIT_FILES=.*$', 'EXPANDED_AUDIT_FILES=' + repr(members))]:
                text, count = re.subn(pattern, lambda match: replacement, text, flags=re.MULTILINE)
                if count != 1: raise ValueError('notebook configuration replacement ambiguous: ' + pattern)
        compile(text, c.get('id', 'cell'), 'exec')
        c.update(source=text.splitlines(keepends=True), outputs=[], execution_count=None)
    nb['cells'][0]['source'] = ['# 전체 게임 MC PPO · 실패 판의 새 시드 재수집\n',
        '정책1212·수집17판·기준4판 유지. Pixel Hop 첫 실패를 보존하고 새 시드로 재시도한다. 게임당 최대3회, 모든 게임 시도 후 실제 유효 호출 전체로 PPO.\n']
    pack(nb); dump(out / 'deploy' / d['notebook_name'], nb)
    shutil.copyfile(out / 'deploy' / d['notebook_name'], ROOT / 'kaggle' / d['notebook_name'])
    metadata = json.loads((prior / 'deploy/kernel-metadata.json').read_text())
    metadata['dataset_sources'] = [dataset if n == d['dataset'] else n for n in metadata['dataset_sources']]
    dump(out / 'deploy/kernel-metadata.json', metadata)
    for name, text in sources.items():
        path = out / 'isolated-controller' / name; path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding='utf-8', newline='\n')
    local = json.loads((prior / 'startup-config.json').read_text())
    local.update(collection_max_attempts=3, sequential_resume_root=str(stage),
                 resume_checkpoint=str(stage / state['checkpoint']))
    dump(out / 'startup-config.json', local)
    d.update(config=cfg, dataset=dataset, upload_directory=str(upload), human_archive_path=str(bundle),
        human_archive_sha256=sha(bundle), notebook_sha256=sha(out / 'deploy' / d['notebook_name']),
        source_files_sha256={n: hashlib.sha256(s.encode()).hexdigest() for n, s in sources.items()},
        changed_training_files=changed, required_datasets=metadata['dataset_sources'],
        expected_prior_version=version-1, expected_version=version, prepared_only=True,
        source_failure_preserved=str(prior), sequential_resume_manifest_sha256=sha(stage / 'resume-manifest.json'),
        cached_cases_reused=17, baseline_cases_reused=4, account_changed_only=False,
        policy_and_cache_unchanged=True, collection_max_attempts=3)
    for key in ['submitted_at', 'submitted_url', 'submitted_version']:
        d.pop(key, None)
    dump(out / 'deployment.json', d); dump(out / 'cache-migration.json', audit)
    print('FRESH_SEED_RETRY_PREPARED', bundle.stat().st_size, 'bytes; retained17cases;', len(records), 'calls')


if __name__ == '__main__':
    lifecycle = '--repair-lifecycle' in sys.argv
    prepare(version=3 if lifecycle else 2, repair_lifecycle=lifecycle)
