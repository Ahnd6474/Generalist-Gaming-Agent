"""Reproduce a strict probability failure using the intact1216 on-policy buffer."""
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


def prepare(*, corrected=False, storage=False):
    from human_play.paths import configure_runtime, RUNTIME
    configure_runtime(); sys.path.insert(0, str(RUNTIME))
    from critic_ppo_cycle import verify_resume_checkpoint
    from synchronous_ppo import RoundBuffer, digest

    prior = ROOT/('.tools/sequential-ppo-dannyahn-v6' if storage else '.tools/sequential-ppo-dannyahn-v4')
    version=7 if storage else 6 if corrected else 5
    out = ROOT/f'.tools/sequential-ppo-dannyahn-v{version}'
    if out.exists(): raise FileExistsError('preserve this recovery deployment')
    original = prior/'output'
    state = json.loads((original/'sequential-state.json').read_text())
    failure = json.loads((original/'status.json').read_text())
    expected_cursor=(9,'collect',2687) if storage else (1,'update',289)
    expected_policy=1224 if storage else 1216
    expected_cases,expected_calls=(29,955) if storage else (37,1216)
    if (state['round'], state['stage'], state['optimizer_steps']) != expected_cursor:
        raise ValueError('unexpected recovery cursor')
    if ('unexpected pos' if storage else 'on-policy masked probability parity failed') not in failure.get('error',''):
        raise ValueError('wrong failure')
    checkpoint = original/state['checkpoint']
    verified = verify_resume_checkpoint(checkpoint)
    if verified['policy'] != expected_policy or verified['digest'] != state['identity']['weights_sha256']:
        raise ValueError('wrong recovered actor')
    d = json.loads((prior/'deployment.json').read_text())
    cfg=copy.deepcopy(d['config'])
    if corrected:cfg.update(rollout_correction='decoupled_token_is',rollout_correction_max_weight=2.)
    if storage:cfg.update(compress_completed_buffers=True,buffer_min_free_bytes=1024**3)
    nb = json.loads((prior/'deploy'/d['notebook_name']).read_text())
    sources = embedded_sources(nb); before = dict(sources)
    changed = (['synchronous_ppo.py','sequential_ppo_cycle.py'] if storage else ['clipped_call_ppo.py', 'synchronous_ppo.py'])
    if corrected:changed.append('sequential_ppo_cycle.py')
    for name in changed: sources[name] = (ROOT/'kaggle'/name).read_text(encoding='utf-8')
    if {n for n in sources if sources[n] != before[n]} != set(changed):
        raise ValueError('unexpected recovery code changes')
    source_digest = lambda values: digest({n: hashlib.sha256(v.encode()).hexdigest()
        for n,v in values.items() if Path(n).parent == Path('.') and n.endswith('.py')})
    if source_digest(before) != state['contract']['harness_sha256']:
        raise ValueError('original behavior source does not match collected contract')
    contract = copy.deepcopy(state['contract']); contract['harness_sha256'] = source_digest(sources)
    if corrected:contract['config'].update(rollout_correction='decoupled_token_is',rollout_correction_max_weight=2.)
    if storage:contract['config'].update(compress_completed_buffers=True,buffer_min_free_bytes=1024**3)
    round_path=f'round-buffers/round-{state["round"]:04d}'
    old_root = original/round_path
    manifest = json.loads((old_root/'manifest.json').read_text())
    buffer = RoundBuffer(old_root, state['identity'], state['contract'], manifest['header']['cases'])
    records, metrics = buffer.load()
    if len(metrics) != expected_cases or sum(r['eligible'] for r in records) != expected_calls:
        raise ValueError('incomplete recovered round')
    if any(r['sample'].version != expected_policy for r in records):
        raise ValueError('mixed behavior versions')
    stage = out/'resume-input'
    shutil.copytree(checkpoint, stage/state['checkpoint'])
    shutil.copytree(old_root, stage/round_path,ignore=shutil.ignore_patterns('*.partial'))
    manifest['header']['contract'] = contract
    dump(stage/round_path/'manifest.json', manifest)
    migrated = copy.deepcopy(state); migrated.update(contract=contract, status='prepared')
    dump(stage/'sequential-state.json', migrated)
    proof = {'source_kernel':d['kernel'], 'source_version':6 if storage else 4, 'source_policy':expected_policy,
        'weights_sha256':verified['digest'], 'completed_rounds':state['round'], 'target_rounds':12,
        'optimizer_steps_already_completed':state['optimizer_steps'], 'completed_pending_cases':expected_cases,
        'pending_eligible_calls':expected_calls, 'raw_recorded_probabilities_unchanged':True,
        'source_tensors_original_sha256_verified':True,
        'changed_sources':changed, 'generation_prompts_actions_rewards_unchanged':True,
        'legacy_strict_parity_limits':{'mean':.05,'max':.5},
        'recovery_scope':('storage only: lossless completed-buffer gzip after checkpoint and pre-write reserve; PPO objective unchanged' if storage else
            'decoupled PPO with separate frozen trainer old logps and bounded token IS; raw sampler probabilities preserved' if corrected else
            'diagnose exact failing call and default/anchor discrepancy; pause safely on mismatch; no probability replacement or relaxed gate'),
        'rollout_correction':cfg.get('rollout_correction','strict_parity'),
        'root_cause':('No space left on device while saving the30th case of round10; completed raw round buffers accumulated' if storage else
            'same recorded token/schema/logps and identical default/anchor weights; sampler versus trainer selected-logp gap0.502955 on sample1400' if corrected else
            'not yet confirmed; original run did not record the offending sample/error magnitude'),
        'method_source':'https://verl.readthedocs.io/en/latest/algo/rollout_corr_math.html' if corrected else None,
        'baseline_reused':len(state['baseline'])}
    dump(stage/'recovery-proof.json', proof)
    cert={'schema':'gga-sequential-resume-v1','policy':expected_policy,
        'files_sha256':{p.relative_to(stage).as_posix():sha(p) for p in stage.rglob('*') if p.is_file()}}
    dump(stage/'resume-manifest.json',cert)
    upload=out/'upload';upload.mkdir()
    bundle=upload/'sequential-resume.zip'
    with zipfile.ZipFile(bundle,'w',zipfile.ZIP_DEFLATED,compresslevel=1) as archive:
        for p in stage.rglob('*'):
            if p.is_file():archive.write(p,p.relative_to(stage).as_posix())
    with zipfile.ZipFile(bundle) as archive:
        if archive.testzip():raise ValueError('recovery archive CRC failed')
    dataset=('dannyahn/gga-sequential-storage-resume1224-v1' if storage else
             'dannyahn/gga-sequential-corrected-resume1216-v1' if corrected else 'dannyahn/gga-sequential-parity-resume1216-v1')
    dump(upload/'dataset-metadata.json',{'id':dataset,'title':('GGA Storage Resume1224' if storage else 'GGA Corrected PPO Resume1216' if corrected else 'GGA Strict Parity Resume1216'),
        'licenses':[{'name':'other'}],
        'description':('Private authorized1224 checkpoint and29 intact pending cases; lossless storage compression and reserve; PPO unchanged.' if storage else
            'Private authorized1216 checkpoint and37 lossless pending cases. Original sampler probabilities preserved; separate proximal PPO and token IS.' if corrected else
            'Private authorized1216 checkpoint and37 lossless pending on-policy cases. Strict probability checks retained.')+' No credentials.'})
    cell=next(c for c in nb['cells'] if ''.join(c.get('source',[])).startswith('SOURCES = '))
    text=''.join(cell['source']);tail=text[text.index('for name,content in SOURCES.items():'):]
    cell['source']=('SOURCES = '+repr(sources)+'\n'+tail).splitlines(keepends=True)
    setup='''
RESUME_MANIFEST_SHA=__MANIFEST__
RESUME_ARCHIVE_SHA=__ARCHIVE__
resume_markers=[p for p in INPUT_ROOT.rglob('resume-manifest.json') if sha(p)==RESUME_MANIFEST_SHA]
if not resume_markers:
    archives=[p for p in INPUT_ROOT.rglob('sequential-resume.zip') if sha(p)==RESUME_ARCHIVE_SHA]
    assert len(archives)==1, 'Attach verified1216 recovery Input'
    recovered=unpack(archives[0],WORK/'sequential-parity-resume')
    resume_markers=[p for p in recovered.rglob('resume-manifest.json') if sha(p)==RESUME_MANIFEST_SHA]
assert len(resume_markers)==1, 'Unique1216 recovery manifest required'
SEQUENTIAL_RESUME_ROOT=resume_markers[0].parent.resolve()
resume_cert=json.loads(resume_markers[0].read_text())
for member,expected in resume_cert['files_sha256'].items():
    path=(SEQUENTIAL_RESUME_ROOT/member).resolve()
    assert path.is_relative_to(SEQUENTIAL_RESUME_ROOT) and path.is_file() and sha(path)==expected, 'Recovery Input changed: '+member
'''.replace('__MANIFEST__',repr(sha(stage/'resume-manifest.json'))).replace('__ARCHIVE__',repr(sha(bundle)))
    for c in nb['cells']:
        if c['cell_type']!='code':continue
        code=''.join(c['source'])
        if c.get('id')=='branch-sft-config':
            if corrected or storage:
                code,count=re.subn(r'^CFG=.*$',lambda match:'CFG='+repr(cfg),code,flags=re.MULTILINE)
                if count!=1:raise ValueError('ambiguous corrected PPO config')
            a=code.index('RESUME_MANIFEST_SHA=') if storage else code.index('SEQUENTIAL_RESUME_ROOT=CRITIC_INPUT.resolve()')
            b=code.index('if SEQUENTIAL_RESUME_ROOT:',a)
            code=code[:a]+setup+'\n'+code[b:]
        compile(code,c.get('id','cell'),'exec');c.update(source=code.splitlines(keepends=True),outputs=[],execution_count=None)
    pack(nb)
    nb['cells'][0]['source']=[('# 정책1224·저장 공간 복구와 남은3라운드 PPO\n' if storage else '# 정책1216·수집/학습 확률 분리 보정 PPO\n' if corrected else '# 정책1216·2라운드 버퍼의 strict probability 진단/재개\n'),
        ('완료9/12라운드·2687단계·10라운드29판 유지. 체크포인트 저장 후 완료 버퍼를 검증된 무손실gzip으로 보존하고1GiB 여유 공간을 확보한다. PPO 설정 유지.\n' if storage else
         '12라운드 목표 유지. 수집 확률은 원본 보존하고 동결된 학습 old 확률과token IS를 분리한다. PPO clip0.1·IS cap2·KL 벌점OFF. 기존37판 재사용.\n' if corrected else
         '12라운드 목표 유지. 완료한1라운드와2라운드37판을 재사용한다. 확률 검증 기준 유지·실패 원인 수치 기록·안전한 paused 저장.\n')]
    dump(out/'deploy'/d['notebook_name'],nb)
    shutil.copyfile(out/'deploy'/d['notebook_name'],ROOT/'kaggle'/d['notebook_name'])
    metadata=json.loads((prior/'deploy/kernel-metadata.json').read_text())
    if storage:metadata['dataset_sources']=[n for n in metadata['dataset_sources'] if n!=d['dataset']]
    metadata['dataset_sources'].append(dataset)
    dump(out/'deploy/kernel-metadata.json',metadata)
    for name,text in sources.items():
        p=out/'isolated-controller'/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(text,encoding='utf-8',newline='\n')
    local=json.loads((prior/'startup-config.json').read_text())
    local.update(sequential_resume_root=str(stage),resume_checkpoint=str(stage/state['checkpoint']))
    if corrected:local.update(rollout_correction='decoupled_token_is',rollout_correction_max_weight=2.)
    if storage:local.update(compress_completed_buffers=True,buffer_min_free_bytes=1024**3)
    dump(out/'startup-config.json',local)
    d.update(config=cfg,dataset=dataset,upload_directory=str(upload),human_archive_path=str(bundle),human_archive_sha256=sha(bundle),
        notebook_sha256=sha(out/'deploy'/d['notebook_name']),
        source_files_sha256={n:hashlib.sha256(s.encode()).hexdigest() for n,s in sources.items()},
        required_datasets=metadata['dataset_sources'],expected_prior_version=version-1,expected_version=version,
        prepared_only=True,resume_policy=expected_policy,changed_training_files=changed,
        cached_cases_reused=expected_cases,source_failure_preserved=str(prior),
        sequential_resume_manifest_sha256=sha(stage/'resume-manifest.json'),
        policy_and_harness_sources_unchanged=False)
    for key in ['submitted_at','submitted_url','submitted_version']:d.pop(key,None)
    dump(out/'deployment.json',d);dump(out/'recovery-proof.json',proof)
    print('PPO_RECOVERY_PREPARED',bundle.stat().st_size,'bytes; policy',expected_policy,'cases',expected_cases,'eligible_calls',expected_calls)


if __name__=='__main__':prepare(corrected='--decoupled' in sys.argv,storage='--storage' in sys.argv)
