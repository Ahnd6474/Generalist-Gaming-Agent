"""Policy200420: full-game gradient PPO with audited task/cost returns."""
import argparse,json
from pathlib import Path


def startup(cfg,out):
    from critic_ppo_cycle import startup as base
    from outcome_cost_reward import validate,VERSION
    from pipeline_common import dump
    spec=base(cfg,out);validate(cfg['outcome_cost_reward'])
    if cfg.get('advantage_mode')!=VERSION or cfg.get('require_all_game_gradients') is not True:
        raise ValueError('state/time task-cost advantages and all-game optimizer coverage required')
    if len(cfg['train_games'])!=37 or cfg['episodes_per_game']!=2:raise ValueError('37games x2 actual episodes required')
    if cfg.get('rehearsal_rows') or cfg.get('reward_repair'):raise ValueError('no legacy SFT/shaping mixed into this controlled PPO run')
    from level_replay import initial,plan
    from synchronous_ppo import all_game_cases
    bank=initial(cfg);cases=plan(all_game_cases(cfg,0),cfg,bank,0)
    if json.loads((__import__('pathlib').Path(cfg['critic_input'])/'level-replay-initial.json').read_text())!=cfg['level_replay']:
        raise ValueError('replay bank differs from pinned Input')
    if cfg['outcome_cost_reward']['potential_alpha']<=0:raise ValueError('explicit positive potential shaping required')
    if cfg.get('baseline_prefix_sha256'):
        from pipeline_common import sha
        path=__import__('pathlib').Path(cfg['critic_input'])/'baseline-prefix.json'
        if sha(path)!=cfg['baseline_prefix_sha256']:raise ValueError('baseline prefix changed')
    dump(out/'outcome-startup.json',{'passed':True,'policy':cfg['selected_policy'],'games_per_round':37,'episodes_per_round':74,
        'games_per_optimizer_step':37,'all_eligible_calls_per_epoch':True,'state_baseline':True,'PPO_control':'clip',
        'tower_clock':'tower-one-x-wave-v1','future_wave_state_preserved':True,'ppo_enabled':True,
        'potential_alpha':cfg['outcome_cost_reward']['potential_alpha'],'cold_potential_warmup_rounds':1,
        'seed_replay_cases_first_round':sum(c['level_source']=='replay' for c in cases)})
    return spec


def run(cfg,out):
    spec=startup(cfg,out)
    from context_experiment import setup
    from pipeline_policy import make_policy
    from restored_point_head import attach
    from learned_pointer_tool import install as point_install
    from observation_recall import install as recall_install
    from context_recovery_eval import install_view
    from call_value import ValueRuntime,make_head
    from sequential_ppo_cycle import run_sequential
    from pipeline_common import dump
    import torch
    if 'RTX PRO 6000' not in torch.cuda.get_device_name(0).upper():raise ValueError('approved GPU required')
    rollout,environment=setup(cfg);dump(out/'environment.json',environment)
    policy=attach(make_policy(cfg,'cuda:0',checkpoint=cfg['initial_checkpoint']),cfg)
    from training.joint_policy import parameter_digest
    if parameter_digest(policy.model)!=spec['policy_digest']:raise ValueError('loaded actor differs from selected checkpoint')
    for head in [policy.point_head,policy.motion_head]:
        head.eval()
        for p in head.parameters():p.requires_grad_(False)
    policy.context_recovery_enabled=True;point_install(policy);recall_install();install_view()
    value=ValueRuntime(policy,lr=cfg['critic_learning_rate'],mc_only=False)
    value.heads['cost']=make_head(value.hidden,'linear').to(policy.model.device)
    value.optimizers['cost']=torch.optim.AdamW(value.heads['cost'].parameters(),lr=cfg['critic_learning_rate'])
    value.target_keys={'linear':'shaped_return','mlp':'mc_return','cost':'cost_return'}
    policy.critic_runtime=value
    policy.stats.update(ppo_control='clip',target_kl_stop=False,fixed_reference_kl_penalty=0.,
        critic='pre-action prefix; shaped linear baseline, raw-task MLP potential, cost head',
        opportunity_cost='native time and bounded verified waste; no blanket call/idle cost')
    print('CALL_PPO_MODEL_READY',json.dumps({'policy':policy.version,'games':len(cfg['train_games']),
        'episodes_per_round':74,'effective_optimizer_games':37}),flush=True)
    if cfg.get('baseline_prefix_sha256'):
        from pipeline_common import sha
        path=__import__('pathlib').Path(cfg['critic_input'])/'baseline-prefix.json'
        if sha(path)!=cfg['baseline_prefix_sha256']:raise ValueError('reused baseline changed')
        cfg['repair_baseline_rows']=json.loads(path.read_text())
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
    finally:
        import torch.distributed as dist
        if dist.is_initialized():dist.destroy_process_group()
