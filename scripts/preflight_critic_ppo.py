"""Audit immutable offline PPO package, real1194 heads, and isolated startup."""
import hashlib
import json
import os
import re
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch
from scripts.prepare_critic_ppo import ROOT,OUT,sha,dump


def check():
    from human_play.paths import configure_runtime,RUNTIME
    configure_runtime();sys.path.insert(0,str(RUNTIME))
    import torch
    torch.set_num_threads(2)
    d=json.loads((OUT/'deployment.json').read_text());cfg=json.loads((OUT/'startup-config.json').read_text())
    worker=d.get('startup_worker','critic_ppo_cycle.py')
    nb=json.loads((OUT/'deploy'/d['notebook_name']).read_text())
    metadata=json.loads((OUT/'deploy/kernel-metadata.json').read_text())
    if 'generalist-gaming-agent' not in metadata.get('competition_sources',[]) or metadata.get('enable_internet') is not False:
        raise ValueError('approved RTX Pro6000 run must be competition-linked and Internet OFF')
    from scripts.notebook_source_archive import embedded_sources
    sources=embedded_sources(nb)
    setup_source=''.join(next(c['source'] for c in nb['cells'] if c.get('id')=='branch-sft-setup-1'))
    clock=re.search(r'^MAX_SECONDS\s*=\s*(\d+)',setup_source,re.M)
    if not clock or int(clock.group(1))!=cfg['max_seconds']:raise ValueError('notebook clock differs from API session budget')
    for c in nb['cells']:
        if c['cell_type']=='code':compile(''.join(c['source']),c.get('id','cell'),'exec')
    smoke=''.join(next(c['source'] for c in nb['cells'] if c.get('id')=='branch-sft-smoke'))
    if worker not in smoke or '--startup-check' not in smoke or 'game_pipeline.py' in smoke:raise ValueError('smoke must execute dedicated no-KL PPO validator')
    for name,digest in d['source_files_sha256'].items():
        compile(sources[name],name,'exec')
        if hashlib.sha256(sources[name].encode()).hexdigest()!=digest or sha(OUT/'isolated-controller'/name)!=digest:raise ValueError('source mismatch: '+name)
    if sha(d['human_archive_path'])!=d['human_archive_sha256']:raise ValueError('Input changed')
    from frozen_checkpoint_audit import saved_manifest,attach_training_digest
    from safetensors.torch import load_file
    from restored_point_head import attach
    checkpoint=Path(cfg['critic_input'])/'checkpoint';fingerprint=saved_manifest(checkpoint)
    adapter=load_file(checkpoint/'adapter/adapter_model.safetensors')
    named=[(name,adapter[name.replace('.default.weight','.weight')]) for name in fingerprint['names']]
    meta=json.loads((checkpoint/'point_head.json').read_text())
    model=SimpleNamespace(named_parameters=lambda:iter(named),device=torch.device('cpu'),
        config=SimpleNamespace(text_config=SimpleNamespace(hidden_size=meta['hidden_size'])))
    policy=SimpleNamespace(model=model,stats={'max_pixels':65536});attach_training_digest(policy,checkpoint)
    with patch('transformers.AutoProcessor.from_pretrained',return_value=object()):attach(policy,cfg)
    if policy.point_enabled or not policy.motion_head_enabled:raise ValueError('1194 head flags changed')
    from critic_ppo_cycle import schedule,validate
    validate(cfg)
    sequential=cfg.get('execution_mode')=='all_game_rounds'
    if sequential:
        from synchronous_ppo import all_game_cases
        seen={c['game'] for c in all_game_cases(cfg,0)}
    else:seen={c['game'] for cycle in range(10) for c in schedule(cfg,cycle)}
    if seen!=set(cfg['train_games']):raise ValueError('full37-game scheduling failed')
    env=os.environ.copy()
    for key in ['PYTHONPATH','PYTHONHOME','GGA_HARNESS_ROOT']:env.pop(key,None)
    if d.get('prior_output_directory'):env['GGA_PRIOR_OUTPUT_ROOT']=d['prior_output_directory']
    target=OUT/'startup-check-output';i=1
    while target.exists():i+=1;target=OUT/f'startup-check-output-{i}'
    cmd=[sys.executable,'-X','utf8',str(OUT/'isolated-controller'/worker),
        '--config',str(OUT/'startup-config.json'),'--out',str(target),'--startup-check']
    with (OUT/'startup-worker.log').open('w',encoding='utf-8') as f:
        result=subprocess.run(cmd,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=180)
    if result.returncode:raise ValueError('isolated startup failed; see startup-worker.log')
    # Run the gradient/parity/rollback tests, not just static syntax checks.
    cmd=[sys.executable,'-X','utf8','-m','unittest','tests.test_call_critic_ppo','tests.test_context_recovery','tests.test_frozen_checkpoint_audit',
        'tests.test_policy_owned_harness','tests.test_interaction_harness']
    if sequential:cmd.extend(['tests.test_synchronous_ppo','tests.test_native_mc_validity','tests.test_pixel_hop_lifecycle'])
    if cfg.get('rollout_correction')=='decoupled_token_is':cmd.append('tests.test_rollout_correction')
    if cfg.get('compress_completed_buffers'):cmd.append('tests.test_buffer_storage')
    if cfg.get('repair_learning_cycle'):cmd.append('tests.test_repair_learning')
    if cfg.get('advantage_mode')=='task-cost-state-value-v1':
        cmd.extend(['tests.test_outcome_cost_ppo','tests.test_level_replay','tests.test_tower_waves'])
    if cfg.get('advantage_mode')=='task-cost-state-value-v2':
        cmd.extend(['tests.test_guarded_outcome_ppo','tests.test_outcome_cost_ppo','tests.test_level_replay','tests.test_tower_waves'])
    if cfg.get('continuation_manifest_sha256'):cmd.append('tests.test_guarded_buffer_resume')
    if cfg.get('batch_diagnostics'):cmd.append('tests.test_batch_stability')
    if cfg.get('signal_quality'):cmd.extend(['tests.test_signal_quality','tests.test_noise_allocation','tests.test_signal_followup'])
    if cfg.get('credit_assignment'):cmd.append('tests.test_verified_call_credit')
    if cfg.get('evaluation_seed_groups'):cmd.append('tests.test_credit_long_ppo')
    with (OUT/'unit-tests.log').open('w',encoding='utf-8') as f:result=subprocess.run(cmd,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=180)
    if result.returncode:raise ValueError('PPO/recovery regression tests failed')
    matches=re.findall(r'Ran (\d+) tests', (OUT/'unit-tests.log').read_text(encoding='utf-8'))
    if not matches:raise ValueError('unittest count missing')
    proof={'passed':True,'rejected':[],'notebook_sha256':d['notebook_sha256'],'human_manifest_sha256':d['human_manifest_sha256'],
        'isolated_worker_startup_passed':True,'initial_policy':fingerprint['policy'],'real_adapter_digest':fingerprint['digest'],'real_adapter_tensors':len(named),
        'both_real_heads_restored':True,'point_enabled':False,'motion_enabled':True,'unit_tests_passed':int(matches[-1]),
        'train_game_schedule_coverage':len(seen),'ppo_enabled':True,'KL_penalty':0,'target_KL_stop':False,
        'GPU_backbone_loaded':False,'GPU_training_verified':False}
    dump(OUT/'preflight.json',proof);print('CRITIC_PPO_PREFLIGHT_PASSED',json.dumps(proof),flush=True)


if __name__=='__main__':
    if '--revision2' in sys.argv:OUT=ROOT/'.tools/critic-ppo-v2'
    if '--root' in sys.argv:
        OUT=Path(sys.argv[sys.argv.index('--root')+1]).resolve()
        if not OUT.is_relative_to(ROOT/'.tools'):raise ValueError('project .tools root required')
    check()
