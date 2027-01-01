"""Policy200420, safe critics/reward order, focused success trials and short PPO."""
import argparse,json
from pathlib import Path


def startup(cfg,out):
    from critic_ppo_cycle import startup as base
    from guarded_outcome_reward import validate,VERSION
    from pipeline_common import dump,sha
    from level_replay import initial,plan
    from synchronous_ppo import all_game_cases
    spec=base(cfg,out);validate(cfg['outcome_cost_reward'])
    if cfg['advantage_mode']!=VERSION or not cfg['require_all_game_gradients'] or len(cfg['train_games'])!=37:raise ValueError('all37-game guarded PPO required')
    bank=initial(cfg);cases=plan(all_game_cases(cfg,0),cfg,bank,0)
    if len(cases)!=74+sum(cfg['success_collection']['extra_episodes_per_game'].values()):raise ValueError('missing fixed success trials')
    root=Path(cfg['critic_input'])
    if sha(root/'baseline-prefix.json')!=cfg['baseline_prefix_sha256']:raise ValueError('wrong fixed baseline')
    if json.loads((root/'level-replay-initial.json').read_text())!=cfg['level_replay']:raise ValueError('seed evidence mismatch')
    if cfg['ppo_epochs']!=1 or cfg['effective_batches_per_epoch'] not in {1,2}:raise ValueError('short one-epoch full-game rounds required')
    if (cfg['selected_policy']!=200420 and not cfg.get('signal_quality')) or cfg.get('reward_repair') or cfg.get('rehearsal_rows'):raise ValueError('explicit source PPO required')
    if cfg.get('signal_quality'):
        from signal_quality import spec as signal_spec
        signal_spec(cfg)
        if sha(root/'signal-state.json')!=cfg['signal_state_sha256']:raise ValueError('wrong frozen signal state')
        cfg['signal_quality_state']=json.loads((root/'signal-state.json').read_text())
    if cfg.get('credit_assignment'):
        from verified_call_credit import spec as credit_spec
        credit_spec(cfg)
    if cfg.get('initial_replay_state_sha256'):
        if sha(root/'replay-state.json')!=cfg['initial_replay_state_sha256']:raise ValueError('wrong inherited replay bank')
        inherited=json.loads((root/'replay-state.json').read_text())
        if inherited['version']!=cfg['level_replay']['version'] or set(inherited['games'])!=set(cfg['train_games']):
            raise ValueError('inherited replay games/version differ')
        if any(int(seed) in cfg['eval_seeds'] for levels in inherited['games'].values() for seed in levels):
            raise ValueError('holdout seed in inherited replay')
        cfg['initial_level_replay_state']=inherited
    if cfg.get('continuation_manifest_sha256'):
        import os
        from guarded_buffer_resume import verify
        verify(cfg,Path(os.environ['GGA_PRIOR_OUTPUT_ROOT']),verify_payloads=False)
    q=cfg['critic_quality']
    if q['max_zero_mse_ratio']>=1 or q['min_validation_episodes']<2:raise ValueError('critic acceptance must beat zero on separate episodes')
    dump(out/'guarded-startup.json',{'passed':True,'initial_policy':cfg['selected_policy'],'all_game_gradient_count':37,
        'episodes_per_round':len(cases),'focused_trials_all_retained':True,'critic_quality':q,
        'success_counts_block_updates':False,'baseline_Phi_synchronized':True,
        'MC_shaping_cancels_with_matched_baseline':True,'clip':cfg['clip_ratio'],'KL_penalty':0,'target_KL_stop':False})
    return spec


def run(cfg,out):
    spec=startup(cfg,out)
    from context_experiment import setup
    from pipeline_policy import make_policy
    from restored_point_head import attach
    from learned_pointer_tool import install as point_install
    from observation_recall import install as recall_install
    from context_recovery_eval import install_view
    from quality_value import QualityValueRuntime
    from sequential_ppo_cycle import run_sequential
    from pipeline_common import dump
    from training.joint_policy import parameter_digest
    import torch
    if 'RTX PRO 6000' not in torch.cuda.get_device_name(0).upper():raise ValueError('approved RTX PRO6000 required')
    rollout,environment=setup(cfg);dump(out/'environment.json',environment)
    policy=attach(make_policy(cfg,'cuda:0',checkpoint=cfg['initial_checkpoint'],resume=cfg.get('resume_optimizer',False)),cfg)
    if parameter_digest(policy.model)!=spec['policy_digest']:raise ValueError('source differs from policy200420')
    for head in [policy.point_head,policy.motion_head]:
        head.eval()
        for p in head.parameters():p.requires_grad_(False)
    policy.context_recovery_enabled=True;point_install(policy);recall_install();install_view()
    value=QualityValueRuntime(policy,cfg);policy.critic_runtime=value
    if cfg.get('restore_initial_critic'):
        restored=torch.load(Path(cfg['initial_checkpoint'])/'critic.pt',map_location='cpu',weights_only=True)
        value.load_state(restored)
        if cfg.get('signal_quality'):
            policy.stats['inherited_critic_version']=value.version
            value.version=0  # New sequence's Phi version; frozen weights/gates retained.
        elif value.version!=0:raise ValueError('only an unchanged pre-update critic may continue here')
    policy.stats.update(critic='per-game quality-gated raw-task/cost; exact shaped baseline transform',
        ppo_control='clip',fixed_reference_kl_penalty=0.,target_kl_stop=False,
        success_collection='fixed model-only trials; all failures retained; success counts diagnostic only')
    if cfg.get('reuse_prior_baseline',False):
        cfg['repair_baseline_rows']=json.loads((Path(cfg['critic_input'])/'baseline-prefix.json').read_text())
    print('CALL_PPO_MODEL_READY',json.dumps({'policy':policy.version,'effective_optimizer_games':37,
        'episodes_per_round':74+sum(cfg['success_collection']['extra_episodes_per_game'].values()),'critic_gate':'cold MC fallback'}),flush=True)
    if cfg.get('continuation_manifest_sha256'):
        from guarded_buffer_resume import migrate
        migrate(cfg,out,policy)
    run_sequential(policy,value,cfg,out,rollout)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--startup-check',action='store_true');a=p.parse_args()
    cfg=json.loads(a.config.read_text());a.out.mkdir(parents=True,exist_ok=False)
    try:
        if a.startup_check:startup(cfg,a.out)
        else:run(cfg,a.out)
    except BaseException as e:
        from pipeline_common import dump
        dump(a.out/'failure.json',{'type':type(e).__name__,'error':str(e)});raise
