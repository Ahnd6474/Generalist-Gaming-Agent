"""Explicit, hash-pinned append-only migration of an unupdated on-policy round."""
import copy,json,os,hashlib,zipfile
from pathlib import Path
from synchronous_ppo import file_sha,write_json,RoundBuffer,all_game_cases
from sequential_ppo_cycle import collection_contract
from level_replay import plan


def verify(cfg,prior_root,*,verify_payloads=True):
    source=Path(prior_root).resolve();root=Path(cfg['critic_input']);spec=json.loads((root/'continuation-manifest.json').read_text())
    if file_sha(root/'continuation-manifest.json')!=cfg['continuation_manifest_sha256']:raise ValueError('wrong continuation manifest')
    seq=source/'sequential-state.json';manifest=source/'round-buffers/round-0000/manifest.json'
    if file_sha(seq)!=spec['sequence_sha256'] or file_sha(manifest)!=spec['buffer_manifest_sha256']:raise ValueError('wrong prior notebook output')
    state=json.loads(seq.read_text());cache=json.loads(manifest.read_text())
    if state['round']!=0 or state['optimizer_steps']!=0 or state['stage']!='update' or state['status']!='paused':raise ValueError('only an unchanged pre-PPO collection may migrate')
    if state['identity']!=cache['header']['identity'] or state['identity']!=spec['identity']:raise ValueError('source actor identity differs')
    if state['identity']!={'policy':cfg['selected_policy'],'weights_sha256':cfg['initial_trainable_sha256']}:raise ValueError('source differs from restored actor contract')
    if len(cache['entries'])!=spec['inherited_cases'] or len(state['baseline'])!=12:raise ValueError('incomplete inherited collection/baseline')
    source_cfg=cache['header']['contract']['config'];current=collection_contract(cfg)
    allowed={'success_collection','restore_initial_critic','resume_optimizer','continuation_manifest_sha256','critic_input_sha256'}
    revision=spec.get('training_revision',{})
    if revision:
        if revision!={'success_counts_block_updates':False,'effective_batches_per_epoch':1,'batch_diagnostics':True}:raise ValueError('unapproved training revision')
        allowed.update({'effective_batches_per_epoch','batch_diagnostics'})
        if cfg['effective_batches_per_epoch']!=1 or cfg.get('batch_diagnostics') is not True:raise ValueError('wrong training revision settings')
        for name,want in spec['training_sources_sha256'].items():
            if file_sha(Path(__file__).parent/name)!=want:raise ValueError('wrong revised training source: '+name)
    differences=[k for k in set(source_cfg)|set(current['config']) if source_cfg.get(k)!=current['config'].get(k)]
    if set(differences)-allowed:raise ValueError('behavior/reward changed during cache reuse: '+str(differences))
    old_success=copy.deepcopy(source_cfg['success_collection']);new_success=copy.deepcopy(cfg['success_collection'])
    new_count=new_success['extra_episodes_per_game'].pop('general_target_v1');old_count=old_success['extra_episodes_per_game'].pop('general_target_v1')
    if old_success!=new_success or new_count-old_count!=spec['additional_target_cases']:raise ValueError('only the declared fixed Target extension is allowed')
    for name,want in spec['unchanged_sources_sha256'].items():
        if file_sha(Path(__file__).parent/name)!=want:raise ValueError('cached rollout source differs: '+name)
    if file_sha(source/'training-audit.zip')!=spec['audit_zip_sha256']:raise ValueError('source trace archive differs')
    cases=plan(all_game_cases(cfg,0),cfg,state['level_replay_state'],0)
    old_cases=cache['header']['cases'];n=len(old_cases)
    if cases[:n]!=old_cases or any(c['game']!='general_target_v1' for c in cases[n:]):raise ValueError('existing case prefix changed')
    if len(cases)-n!=spec['additional_target_cases']:raise ValueError('wrong extension length')
    original=RoundBuffer(manifest.parent,state['identity'],cache['header']['contract'],old_cases)
    members={}
    for index,attempts in cache.get('attempts',{}).items():
        for item in attempts:members[item['file']]=(index,item)
    for index,item in cache['entries'].items():members[item['file']]=(index,item)
    for index,item in members.values():
        original.member_path(index,item)
        if verify_payloads:original.verify_member(index,item)
    return spec,state,cache,current,cases,members


def migrate(cfg,out,policy):
    source=Path(os.environ['GGA_PRIOR_OUTPUT_ROOT']).resolve()
    spec,state,cache,contract,cases,members=verify(cfg,source,verify_payloads=False)
    if policy.version!=state['identity']['policy']:raise ValueError('restored actor version differs')
    destination=Path(out)/'round-buffers/round-0000';destination.mkdir(parents=True,exist_ok=False)
    # One working copy, never a destructive move or a mutable link into Input.
    copied_bytes=0
    for completed,(file,(index,item)) in enumerate(members.items(),1):
        original=(source/'round-buffers/round-0000'/file).resolve()
        if original.parent!=source/'round-buffers/round-0000':raise ValueError('unsafe source buffer path')
        target=destination/file;temp=target.with_name(target.name+'.partial');digest=hashlib.sha256()
        with original.open('rb') as src,temp.open('wb') as dst:
            for chunk in iter(lambda:src.read(4*1024**2),b''):digest.update(chunk);dst.write(chunk)
        if digest.hexdigest()!=item['sha256']:raise ValueError('inherited tensor hash differs: '+file)
        temp.replace(target)
        copied_bytes+=target.stat().st_size
        if completed%10==0 or completed==len(members):
            print('CALL_PPO_BUFFER_COPY',json.dumps({'verified_files':completed,'required_files':len(members),'bytes':copied_bytes}),flush=True)
    traces=0
    with zipfile.ZipFile(source/'training-audit.zip') as archive:
        for name in archive.namelist():
            if not name.startswith(('round-0-','baseline-')) or not name.endswith(('.json','.jsonl')):continue
            target=(Path(out)/name).resolve()
            if not target.is_relative_to(Path(out).resolve()) or target.exists():raise ValueError('unsafe/duplicate inherited trace path')
            target.parent.mkdir(parents=True,exist_ok=True)
            with archive.open(name) as src,target.open('wb') as dst:
                for chunk in iter(lambda:src.read(1024**2),b''):dst.write(chunk)
            traces+=1
    state=copy.deepcopy(state);cache=copy.deepcopy(cache)
    state.update(contract=contract,planned_cases=cases,planned_round=0,
        stage='collect' if spec['additional_target_cases'] else 'update',status='paused')
    state.pop('checkpoint',None);state.pop('success_gate',None)
    cache['header'].update(contract=contract,cases=cases)
    write_json(destination/'manifest.json',cache);write_json(Path(out)/'sequential-state.json',state)
    policy.next_id=spec['maximum_sample_id']+1
    report={'source_identity':spec['identity'],'inherited_cases':spec['inherited_cases'],
        'additional_target_cases':spec['additional_target_cases'],'round_cases':len(cases),
        'source_payloads_verified':len(members),'source_payload_bytes_unchanged':True,
        'baseline_cases_reused':12,'all_old_trials_retained':True,'next_sample_id':policy.next_id,
        'inherited_trace_files':traces,'inherited_media_source':spec['prior_kernel'],
        'original_output_modified':False,'training_revision':spec.get('training_revision'),
        'manifest_migration':'explicit pinned migration; rollout behavior/reward unchanged'}
    write_json(Path(out)/'continuation-reuse.json',report)
    print('CALL_PPO_BUFFER_REUSE',json.dumps(report),flush=True)
