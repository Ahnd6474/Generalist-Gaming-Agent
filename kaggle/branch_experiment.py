"""Short controlled group-PPO vs LOLS/Vine-style PPO + correction-SFT pilot."""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path

from pipeline_common import dump, sha


def validate_config(cfg):
    b = cfg['branch']
    if not 4 <= b['candidates'] <= 6 or not 2 <= b['policy_draws'] < b['candidates']:
        raise ValueError('4..6 total candidates and >=2 policy draws required')
    for key in ['step_frames', 'horizon_steps', 'nodes_per_episode', 'suffix_repeats', 'cycles']:
        if type(b[key]) is not int or b[key] < 1:
            raise ValueError('positive integer branch option required: '+key)
    if not cfg['train_games'] or not set(cfg['train_games']) <= set(cfg['eval_games']):
        raise ValueError('declare the training/evaluation game scope')
    if set(cfg['train_seeds']) & set(cfg['eval_seeds']):
        raise ValueError('training/evaluation seed overlap')
    if len(cfg['eval_seeds']) < 2:
        raise ValueError('pilot requires at least two held-out seeds')
    if cfg['reference_kind'] != 'checkpoint' or cfg['reference_policy_version'] != 258:
        raise ValueError('this pilot pins the actually available reference258')
    if cfg.get('preserve_automatic_controllers') is not True:
        raise ValueError('preserve the existing controllers in every arm')


def save_checkpoint(policy, folder, *, arm, phase, cfg):
    from training.joint_policy import parameter_digest
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    policy.reference.activate_default()
    policy.model.save_pretrained(folder/'adapter', selected_adapters=['default'], safe_serialization=True)
    dump(folder/'policy.json', {'policy_version': policy.version,
                              'trainable_sha256': parameter_digest(policy.model), 'stats': policy.stats})
    policy.torch.save({'optimizer': policy.optimizer.state_dict(), 'version': policy.version,
                       'baselines': policy.baselines, 'rng': policy.torch.get_rng_state(),
                       'cuda_rng': policy.torch.cuda.get_rng_state_all()}, folder/'learner.pt')
    dump(folder/'progress.json', {'arm': arm, 'phase': phase, 'config': cfg})
    files = {p.relative_to(folder).as_posix(): sha(p) for p in folder.rglob('*') if p.is_file()}
    dump(folder/'checkpoint.json', {'schema': 'gga-branch-pilot-checkpoint-v1', 'files_sha256': files})
    dump(folder.parent/'latest.json', {'checkpoint': folder.name})
    return folder


def correction_sample(policy, row):
    """Teacher forcing uses the SAME packed context as rollout; no fake logps."""
    from structured_actions import close_thinking, order_required, validate_target
    from training.joint_policy import Sample
    request = copy.deepcopy(row['request'])
    value = order_required(row['target'], request['response_schema'])
    validate_target(value, request['response_schema'])
    inputs, _ = close_thinking(policy.encode(request), policy.processor.tokenizer, policy.torch)
    text = json.dumps(value, ensure_ascii=False, separators=(',', ':'))
    ids = policy.processor.tokenizer.encode(text, add_special_tokens=False)
    end = policy.processor.tokenizer.convert_tokens_to_ids('<|im_end|>')
    if end is None or end == policy.processor.tokenizer.unk_token_id:
        raise ValueError('missing assistant EOS token')
    ids.append(end)
    if len(ids) > 512 or inputs['input_ids'].shape[-1]+len(ids) > 8192:
        raise ValueError('correction exceeds context; no truncation')
    sample = Sample(-1, policy.version, request['metadata']['agent_role'],
                    {k: v.cpu() for k, v in inputs.items()}, policy.torch.tensor(ids), None)
    # Ordinary CE uses unmasked language probabilities, rather than pretending
    # a forced target was sampled under the constrained behavior distribution.
    return {'sample': sample, 'game': row['game'], 'weight': 1.,
            'experience_origin': 'forced-correction-sft', 'ppo_eligible': False}


def persist_factual(factual, folder, torch):
    folder.mkdir(parents=True, exist_ok=False)
    calls = [{k: v for k, v in c.items() if k != 'sample'} for c in factual['calls']]
    dump(folder/'factual.json', {**factual, 'calls': calls})
    torch.save([c['sample'].__dict__ for c in factual['calls']], folder/'behavior-samples.pt')


def baseline_records(episodes):
    """Existing whole-trajectory group-relative PPO control, same paused env."""
    from pipeline_common import select_experience
    if any(e['initial'] != episodes[0]['initial'] for e in episodes):
        raise ValueError('baseline initial states differ')
    outcomes = [e['outcome'] for e in episodes]
    mean = sum(outcomes)/len(outcomes)
    std = max(.02, math.sqrt(sum((x-mean)**2 for x in outcomes)/len(outcomes)))
    result = []
    for e in episodes:
        samples = [c['sample'] for c in e['calls']]
        eligible = {s.id for s in samples}
        for s, weight in select_experience(samples, eligible, 16, e['sampling_seed']):
            if abs(e['outcome']-mean) > 1e-8:
                result.append({'sample': s, 'game': e['game'], 'weight': weight,
                               'advantage': (e['outcome']-mean)/std, 'experience_origin': 'factual'})
    return result, {'outcomes': outcomes, 'std_floor': .02, 'informative': bool(result)}


def run(cfg, out):
    validate_config(cfg)
    from context_experiment import setup
    rollout, environment = setup(cfg)
    from pipeline_policy import make_policy, stream_update
    from training.distributed_context import DistributedContext
    from training.joint_policy import parameter_digest
    from branch_rollout import collect_factual, collect_nodes
    from offline_ocr import OCRProcess, prepare_input
    from context_budget_evaluation import verify_input
    from pipeline_common import preflight, episode_metrics, write_analysis
    from eval_inference import EvaluationPolicyView
    from skill_runtime import install_classes
    from game_pipeline import objective_score
    import torch

    root = Path(cfg['input'])
    proof = json.loads((root/cfg['input_manifest']).read_text())
    verify_input(root, proof, cfg['runtime'])
    dump(out/'preflight.json', preflight(Path(cfg['runtime']), cfg))
    from training.registry import get_game
    games = {name: get_game(name, store=Path(cfg['runtime'])/'data/games') for name in cfg['train_games']}
    bundle, site = prepare_input(cfg['input_root'], out/'perception-worker',
                                  manifest_sha256=cfg['perception_manifest_sha256'])
    initial = Path(cfg['initial_checkpoint'])
    initial_info = json.loads((initial/'policy.json').read_text())
    if initial_info['policy_version'] != 944:
        raise ValueError('short pilot must start from actual policy944')
    ctx = DistributedContext(0, 1, gradient_backend='nccl')
    reports = {}
    evaluations = {}
    deadline = cfg['deadline_unix']

    def stopping():
        return time.time() > deadline-600

    def evaluate(policy, arm):
        policy.reference.activate_default()
        rollout.MotorDelegatingAgent = install_classes(ocr=ocr, preserve_controllers=True)[0]
        values = []
        for gi, game in enumerate(cfg['eval_games']):
            for si, seed in enumerate(cfg['eval_seeds']):
                if time.time() > deadline-60:
                    raise InterruptedError('pilot deadline before complete evaluation')
                sampling_seed = cfg['eval_sampling_seed']+gi*len(cfg['eval_seeds'])+si
                view = EvaluationPolicyView(policy, sampling_seed)
                ecfg = {**cfg['rollout'], 'seconds': cfg['eval_seconds'],
                        'heldout_games': cfg['eval_games'], 'eval_seeds': cfg['eval_seeds'],
                        'train_games': cfg['train_games'], 'train_seeds': cfg['train_seeds'],
                        'sampling_seed': sampling_seed}
                label = f'{arm}-{game}-{seed}'
                ep, _, _ = rollout.play_aligned_episode(view, out, ecfg,
                    game_id=game, seed=seed, label=label, learn=False)
                if ep['status'] != 'complete':
                    raise ValueError('real-time evaluation incomplete: '+label)
                ep['objective_score'] = objective_score(ep, out/label, cfg)
                dump(out/label/'episode.json', ep)
                row = episode_metrics(out/label)
                row['arm'] = arm
                values.append(row)
                dump(out/f'{arm}-evaluation.json', values)
                print('BRANCH_REAL_GAME', json.dumps({k: row.get(k) for k in
                    ['arm', 'game', 'seed', 'raw_score', 'started', 'fallback_steps', 'latency_mean_s']}), flush=True)
        evaluations[arm] = values

    try:
        with OCRProcess(sys.executable, bundle, site_dir=site) as ocr:
            policy = make_policy(cfg, 'cuda:0', initial)
            device = torch.cuda.get_device_name(0)
            if 'RTX PRO 6000' not in device.upper():
                raise ValueError('retain approved RTX Pro6000 hardware')
            from peft import get_peft_model_state_dict, set_peft_model_state_dict
            from training.joint_kl import cpu_copy
            initial_weights = {k: v.detach().cpu().clone() for k, v in
                               get_peft_model_state_dict(policy.model).items()}
            initial_optimizer = cpu_copy(policy.optimizer.state_dict())
            digest = parameter_digest(policy.model)
            dump(out/'environment.json', {**environment, 'device': device,
                'initial_policy': 944, 'initial_digest': digest, 'reference_policy': 258,
                'training_environment': 'fixed-step; exact prefix replay',
                'evaluation_environment': 'independent real-time unpaused games',
                'compute_matched': False, 'official_kaggle_score': False})
            # Warm decoder outside gameplay, same for all conditions.
            from ppo_preflight import request_from_row, verify
            data = Path(cfg['warmup_data'])
            row = json.loads((data/'train.jsonl').open().readline())
            request = request_from_row(row, data)
            dump(out/'probability-preflight.json', verify(policy, request))
            evaluate(policy, 'frozen')
            for arm in ['group-ppo', 'branch-vine-sft']:
                set_peft_model_state_dict(policy.model, initial_weights)
                policy.optimizer.load_state_dict(copy.deepcopy(initial_optimizer))
                policy.version = 944
                policy.reference.activate_default()
                if parameter_digest(policy.model) != digest:
                    raise ValueError('arm did not reset to identical initial weights')
                arm_reports = []
                for cycle in range(cfg['branch']['cycles']):
                    if stopping():
                        raise InterruptedError('reserve time for actual game evaluation')
                    records, corrections, collect_reports = [], [], []
                    before_collection = parameter_digest(policy.model)
                    collection_start = time.monotonic()
                    for gi, game_id in enumerate(cfg['train_games']):
                        game = games[game_id]
                        seed = cfg['train_seeds'][cycle % len(cfg['train_seeds'])]
                        group = []
                        for candidate in range(4 if arm == 'group-ppo' else 1):
                            factual = collect_factual(policy, game, seed,
                                cfg['sampling_seed']+cycle*10000+gi*100+candidate, cfg, ocr)
                            folder = out/arm/f'cycle-{cycle}'/game_id/f'factual-{candidate}'
                            persist_factual(factual, folder, torch)
                            dump(out/'status.json', {'status': 'running', 'phase': 'factual-collection',
                                'arm': arm, 'cycle': cycle, 'game': game_id, 'candidate': candidate,
                                'factual_calls': len(factual['calls']), 'native_outcome': factual['outcome']})
                            print('BRANCH_FACTUAL', json.dumps({'arm': arm, 'cycle': cycle, 'game': game_id,
                                'candidate': candidate, 'calls': len(factual['calls']),
                                'native_outcome': factual['outcome'], 'wall_s': factual['wall_s']}), flush=True)
                            group.append(factual)
                            if arm == 'branch-vine-sft':
                                nodes_path = folder/'nodes.jsonl'
                                def on_node(report):
                                    with nodes_path.open('a', encoding='utf-8') as handle:
                                        handle.write(json.dumps(report, ensure_ascii=False)+'\n')
                                    print('BRANCH_NODE', game_id, report.get('call_index'),
                                          json.dumps(report.get('credit', report), ensure_ascii=False), flush=True)
                                items, labels, node_reports = collect_nodes(policy, game, factual, cfg, ocr, on_node)
                                records.extend(items)
                                corrections.extend(labels)
                                collect_reports.append({'game': game_id, 'nodes': node_reports})
                        if arm == 'group-ppo':
                            items, report = baseline_records(group)
                            records.extend(items)
                            collect_reports.append({'game': game_id, **report})
                    if parameter_digest(policy.model) != before_collection:
                        raise ValueError('collection changed the frozen policy')
                    phase = out/arm/f'cycle-{cycle}'
                    dump(phase/'correction-sft.json', corrections)
                    dump(phase/'collection.json', collect_reports)
                    dump(phase/'ppo-experience.json', [{'sample_id': r['sample'].id,
                        'role': r['sample'].role, **{k: v for k, v in r.items() if k != 'sample'}} for r in records])
                    report = {'cycle': cycle, 'collection_wall_s': time.monotonic()-collection_start,
                              'ppo_samples': len(records), 'correction_rows': len(corrections)}
                    dump(out/'status.json', {'status': 'running', 'phase': 'update', 'arm': arm, **report})
                    if records:
                        report['ppo'] = stream_update(policy, ctx, records, cfg, should_stop=stopping)
                    else:
                        report['ppo'] = {'updated': False, 'reason': 'no measured policy-distributed outcome difference'}
                    save_checkpoint(policy, out/'checkpoints'/f'{arm}-cycle-{cycle}-ppo', arm=arm, phase='ppo', cfg=cfg)
                    # PPO must precede SFT: SFT changes weights and invalidates
                    # the collected old-policy probabilities. Next cycle is fresh.
                    if corrections:
                        teachers = [correction_sample(policy, r) for r in corrections]
                        report['sft'] = stream_update(policy, ctx, teachers,
                            {**cfg, 'learning_rate': cfg['warmup_lr']}, supervised=True, should_stop=stopping)
                        save_checkpoint(policy, out/'checkpoints'/f'{arm}-cycle-{cycle}-sft', arm=arm, phase='sft', cfg=cfg)
                    else:
                        report['sft'] = {'updated': False, 'reason': 'no forced alternative with measured native gain'}
                    arm_reports.append(report)
                    dump(out/f'{arm}-training.json', arm_reports)
                    policy.samples.clear()
                    policy.calls.clear()
                reports[arm] = arm_reports
                evaluate(policy, arm)
            write_analysis(out/'branch-vs-group', evaluations['group-ppo'], evaluations['branch-vine-sft'],
                           labels=('전체 궤적 그룹 PPO', '실제 궤적 분기 PPO + 교정 SFT'))
            write_analysis(out/'branch-vs-frozen', evaluations['frozen'], evaluations['branch-vine-sft'],
                           labels=('고정 정책944', '실제 궤적 분기 PPO + 교정 SFT'))
            dump(out/'status.json', {'status': 'complete', 'arms': list(evaluations),
                'training_reports': reports, 'official_kaggle_score': False,
                'comparison': 'small pilot; training compute not matched; not a significance claim'})
    finally:
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    try:
        run(json.loads(args.config.read_text()), args.out)
    except BaseException as error:
        dump(args.out/'status.json', {'status': 'paused' if isinstance(error, InterruptedError) else 'failed',
              'error': repr(error), 'partial_results_retained': True, 'no_improvement_claim': True})
        raise


if __name__ == '__main__':
    main()
