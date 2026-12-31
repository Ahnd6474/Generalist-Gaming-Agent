"""GPU callbacks for sequential all-game MC PPO and a small fixed evaluation panel."""
import hashlib
import json
from pathlib import Path
import time
import zipfile

from synchronous_ppo import SequentialLoop, all_game_cases, digest, write_json


def validate_sequential(cfg):
    if type(cfg.get('compress_completed_buffers',False)) is not bool:
        raise ValueError('explicit boolean buffer compression mode required')
    if type(cfg.get('buffer_min_free_bytes',0)) is not int or cfg.get('buffer_min_free_bytes',0)<0:
        raise ValueError('nonnegative buffer storage reserve required')
    if cfg.get('rollout_correction','strict_parity') not in {'strict_parity','decoupled_token_is'}:
        raise ValueError('unknown rollout correction mode')
    if cfg.get('rollout_correction')=='decoupled_token_is':
        import math
        cap=cfg.get('rollout_correction_max_weight',2.)
        if isinstance(cap,bool) or not isinstance(cap,(int,float)) or not math.isfinite(cap) or cap<1:
            raise ValueError('finite rollout correction cap >=1 required')
    if type(cfg.get('collection_max_attempts', 3)) is not int or not 1 <= cfg.get('collection_max_attempts', 3) <= 5:
        raise ValueError('collection_max_attempts must be 1..5')
    if type(cfg.get('training_rounds')) is not int or cfg['training_rounds'] < 1:
        raise ValueError('positive explicit training_rounds required')
    all_game_cases(cfg, 0)
    games = cfg.get('sequential_eval_games', [])
    if not games or len(set(games)) != len(games) or set(games) - set(cfg['eval_games']):
        raise ValueError('fixed evaluation panel must be an explicit unique subset')
    if len(games) > 8:
        raise ValueError('sequential evaluation panel is limited to eight games')
    if cfg.get('max_update_calls_per_episode') is not None or cfg.get('main_update_steps') is not None:
        raise ValueError('all eligible calls must be retained without a step cap')
    if cfg.get('evaluation_reserve_seconds') != 0:
        raise ValueError('evaluation follows completed rounds; no reserved evaluation deadline')
    if (cfg.get('rehearsal_rows', 0) and not cfg.get('repair_learning_cycle')) or cfg.get('branch_audit_enabled', False):
        raise ValueError('this path uses factual MC PPO only')


def collection_contract(cfg):
    # Location/session clock are deliberately absent; behavior and reward are pinned.
    volatile = {'sequential_contract', 'sequential_eval_cases', 'sequential_resume_root',
                'deadline_unix', 'session_deadline_unix', 'max_seconds',
                'checkpoint_margin_seconds', 'evaluation_reserve_seconds',
                'initial_checkpoint', 'resume_checkpoint', 'critic_input', 'retention_data',
                'runtime', 'model', 'input_root','cost_multiplier','potential_version'}
    sources = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
               for p in sorted(Path(__file__).parent.glob('*.py'))}
    return {'config': {key: value for key, value in cfg.items() if key not in volatile},
            'harness_sha256': digest(sources)}


def run_sequential(policy, value, cfg, out, rollout):
    from critic_gameplay import play
    from critic_ppo_cycle import save
    from clipped_call_ppo import update
    from call_advantage import records_for_episode
    from training.joint_policy import parameter_digest
    from training.registry import get_game
    from offline_ocr import prepare_input, OCRProcess
    import sys

    supplied_baseline=cfg.pop('repair_baseline_rows',None)
    cfg['sequential_contract'] = collection_contract(cfg)
    seeds=cfg.get('repair_eval_seeds',[cfg['sequential_eval_seed']])
    cfg['sequential_eval_cases'] = [
        {'game': game, 'seed': seed,
         'sampling_seed': cfg['sequential_eval_sampling_seed'] + index*len(seeds)+si,
         'seconds': cfg.get('eval_seconds_by_game', {}).get(game, cfg['eval_seconds'])}
        for index, game in enumerate(cfg['sequential_eval_games']) for si,seed in enumerate(seeds)]
    bundle, site = prepare_input(cfg['input_root'], out / 'perception-worker',
                                manifest_sha256=cfg['perception_manifest_sha256'])
    boundary = cfg['deadline_unix'] - cfg.get('checkpoint_margin_seconds', 120)
    may_start = lambda seconds: time.time() + seconds < boundary
    identity = lambda: {'policy': policy.version, 'weights_sha256': parameter_digest(policy.model)}
    source_steps = cfg.get('sequential_source_actor_steps', 0)

    def unique(label):
        candidate = label
        i = 1
        while (out / candidate).exists():
            candidate = label + f'-retry-{i}'
            i += 1
        return candidate

    with OCRProcess(sys.executable, bundle, site_dir=site) as ocr:
        def collect(case, label):
            label = unique(label)
            metric, samples, points, rows = play(policy, rollout, cfg, out, case, label, ocr, learn=True)
            metric.update(label=label,game=case['game'],seed=case['seed'])
            if metric['status'] != 'complete' or not metric.get('reward_valid', True):
                return [], metric
            game = get_game(case['game'], store=Path(cfg['runtime']) / 'data/games')
            if cfg.get('advantage_mode')=='task-cost-state-value-v1':
                from outcome_cost_reward import records_for_episode as task_cost_records
                records,ledger=task_cost_records(samples,points,rows,case['game'],game.spec.scoring,cfg,label)
            else:records, ledger = records_for_episode(samples, points, rows, case['game'], game.spec.scoring, cfg, label)
            from training.tool_ppo_credit import call_credit
            owners = call_credit(rows, {**cfg['rollout'], 'gamma_per_second': cfg['gamma_per_second']})
            write_json(out / label / 'call-value-credit.json', {
                'native_ledger': ledger, 'ownership_scope': owners['note'],
                'physical_owners': [{'step': r['step'], 'owners': r['effect_owner_sample_ids']} for r in owners['intervals']],
                'calls': [{k: v for k, v in r.items() if k != 'sample'} | {'sample_id': r['sample'].id} for r in records]})
            print('CALL_PPO_ROLLOUT', json.dumps({'game': case['game'], 'seed': case['seed'],
                'policy': policy.version, 'raw_score': metric['raw_score'], 'calls': metric['model_calls'],
                'eligible_calls': sum(r['eligible'] for r in records), 'status': metric['status']}), flush=True)
            return records, metric

        def optimize(records):
            policy.anchor.snapshot()
            repaired=cfg.get('repair_learning_cycle') and cfg.get('rehearsal_rows')
            from clipped_call_ppo import snapshot,restore
            saved=snapshot(policy) if repaired else None
            try:
                report=update(policy, records, cfg, stop=lambda: not may_start(0), max_steps=None)
                if cfg.get('advantage_mode')=='task-cost-state-value-v1':
                    from outcome_cost_reward import update_dual
                    report['value_heads']=value.fit(records,epochs=3,seed=cfg['sampling_seed']+policy.version)
                    report['cost_dual']=update_dual(records,cfg)
                    cfg['potential_version']=cfg.get('potential_version',0)+1
                    print('OUTCOME_PPO_VALUE_AND_COST',json.dumps({'dual':report['cost_dual'],
                        'value_heads':report['value_heads'],'next_potential_version':cfg['potential_version'],
                        'potential_alpha':cfg['outcome_cost_reward']['potential_alpha']}),flush=True)
                if repaired:
                    from repair_learning_cycle import rehearse
                    report['rehearsal']=rehearse(policy,cfg,out,stop=lambda:not may_start(0))
                return report
            except BaseException:
                if saved is not None:restore(policy,saved)
                raise

        def evaluate(case, label):
            metric, _, _, _ = play(policy, rollout, cfg, out, case, unique(label), ocr, learn=False)
            if metric['status'] != 'complete' or not metric.get('reward_valid', True):
                raise ValueError('fixed-panel evaluation failed; not a completed case')
            metric['arm'] = 'before-ppo' if label.startswith('baseline-') else 'after-ppo'
            print('CALL_PPO_EVAL', json.dumps({'arm': metric['arm'], 'game': case['game'],
                'seed': case['seed'], 'policy_version': policy.version, 'raw_score': metric['raw_score'],
                'started': metric['started'], 'action_policy': metric['action_policy'],
                'action_ownership': metric['action_ownership']}), flush=True)
            return metric

        def checkpoint(label, state):
            candidate = label
            i = 1
            while (out / 'checkpoints' / candidate).exists():
                candidate = label + f'-{i}'
                i += 1
            progress = {'cycle': state['round'], 'pilot_complete': True, 'selected_advantage': 'mc',
                'actor_optimizer_steps': source_steps + state['optimizer_steps'],
                'clean_actor_optimizer_steps': state['optimizer_steps'],
                'attempted_optimizer_steps': state['optimizer_steps'],
                'rehearsal_steps':sum(r['ppo'].get('rehearsal',{}).get('updates',0) for r in state['round_reports']),
                'action_policy': cfg['action_policy'], 'sequential_stage': state['stage'],
                'rounds_completed': state['round'], 'training_rounds': cfg['training_rounds'],
                'status': state['status'], 'legacy_scores_comparable': False}
            path = save(policy, value, cfg, out, candidate, progress)
            print('CALL_PPO_SEQUENCE', json.dumps({**progress, 'policy': policy.version,
                'checkpoint': str(path.relative_to(out))}), flush=True)
            return str(path.relative_to(out))

        loop = SequentialLoop(cfg, out, identity=identity, collect=collect, update=optimize,
                              evaluate=evaluate, checkpoint=checkpoint, may_start=may_start)
        if cfg.get('advantage_mode')=='task-cost-state-value-v1':
            cfg['cost_multiplier']=loop.state.get('cost_multiplier',cfg['initial_cost_multiplier'])
            cfg['potential_version']=loop.state['round']
        if supplied_baseline is not None:
            cases={(c['game'],c['seed']) for c in cfg['sequential_eval_cases']}
            partial=cfg.get('allow_partial_baseline_reuse',False)
            if loop.state['round'] or loop.state['baseline'] or (not partial and len(supplied_baseline)!=len(cases)):
                raise ValueError('baseline reuse only before a fresh repaired PPO sequence')
            keys=[(r['game'],r['seed']) for r in supplied_baseline]
            expected=[(c['game'],c['seed']) for c in cfg['sequential_eval_cases'][:len(keys)]]
            if (partial and keys!=expected) or (not partial and set(keys)!=cases) or any(r['policy_version']!=policy.version or r['status']!='complete' or not r.get('reward_valid',True) for r in supplied_baseline):
                raise ValueError('reused pre-PPO panel differs in seed or actor')
            loop.state['baseline']=supplied_baseline;loop.state['stage']='collect' if len(keys)==len(cases) else 'baseline';loop.save()
            print('CALL_PPO_BASELINE_REUSE',json.dumps({'cases':len(keys),'policy':policy.version,'remaining':len(cases)-len(keys)}),flush=True)
        state = loop.run()
    write_json(out / 'before-ppo.json', state['baseline'])
    write_json(out / 'after-ppo.json', state['evaluation'])
    write_json(out / 'comparison.json', {'before': state['baseline'], 'after': state['evaluation'],
        'scope': 'fixed-panel paired evaluation of the latest trained policy; no best-checkpoint substitution; not official Kaggle score'})
    write_json(out / 'status.json', {'status': state['status'], 'stage': state['stage'],
        'policy': policy.version, 'rounds_completed': state['round'], 'training_rounds': cfg['training_rounds'],
        'new_optimizer_steps': state['optimizer_steps'], 'final_checkpoint': state['checkpoint'],
        'final_evaluation_cases': len(state['evaluation']), 'ppo_enabled': True,
        'execution_mode': cfg['execution_mode'], 'KL_penalty': 0, 'target_KL_stop': False,
        'resume': 'attach this output; set SEQUENTIAL_RESUME_ROOT to its result directory'})
    with zipfile.ZipFile(out / 'training-audit.zip', 'w', zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
        for path in out.rglob('*'):
            if path.is_file() and 'checkpoints' not in path.parts and path.suffix in {'.json', '.jsonl'}:
                archive.write(path, path.relative_to(out).as_posix())
    # .pt caches and checkpoint files remain separate Kaggle Output artifacts.
    # They are required for continuation; the smaller audit ZIP is not a resume bundle.
    return state
