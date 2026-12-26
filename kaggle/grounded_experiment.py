"""Grounded failure correction collection -> gated SFT -> fresh root-MC PPO."""
from __future__ import annotations

import argparse
import copy
import json
import random
import sys
import time
from pathlib import Path

from pipeline_common import dump
from branch_experiment import correction_sample, save_checkpoint, persist_factual, baseline_records
from correction_data import deduplicate, data_gate


def evaluate(policy, rollout, cfg, out, label, ocr, existing=None):
    from eval_inference import EvaluationPolicyView
    from skill_runtime import install_classes
    from game_pipeline import objective_score
    from pipeline_common import episode_metrics
    rollout.MotorDelegatingAgent = install_classes(ocr=ocr, preserve_controllers=True)[0]
    rows = copy.deepcopy(existing or [])
    for gi, game in enumerate(cfg['eval_games']):
        for si, seed in enumerate(cfg['eval_seeds']):
            if any(r['game']==game and r['seed']==seed for r in rows):
                continue
            if time.time() > cfg['deadline_unix']-60:
                raise InterruptedError('deadline before complete real-game evaluation')
            sampling = cfg['eval_sampling_seed']+gi*len(cfg['eval_seeds'])+si
            view = EvaluationPolicyView(policy, sampling)
            ecfg = {**cfg['rollout'], 'seconds': cfg.get('eval_seconds_by_game',{}).get(game,cfg['eval_seconds']),
                'heldout_games': cfg['eval_games'], 'eval_seeds': cfg['eval_seeds'],
                'train_games': cfg['train_games'], 'train_seeds': cfg['train_seeds'], 'sampling_seed': sampling}
            name = f'{label}-{game}-{seed}'
            ep, _, _ = rollout.play_aligned_episode(view, out, ecfg, game_id=game, seed=seed, label=name, learn=False)
            if ep['status'] != 'complete':
                raise ValueError('real game driver failed: '+name)
            ep['objective_score'] = objective_score(ep, out/name, cfg)
            dump(out/name/'episode.json', ep)
            row = episode_metrics(out/name)
            row['arm'] = label
            rows.append(row)
            dump(out/f'{label}-evaluation.json', rows)
            print('GROUNDED_REAL_GAME', json.dumps({k: row.get(k) for k in
                ['arm','game','seed','raw_score','started','fallback_steps','latency_mean_s']}), flush=True)
    return rows


def supervised_validation(policy, rows, out):
    import torch
    results = []
    for row in rows:
        record = correction_sample(policy, row)
        sample = record['sample']
        with torch.no_grad():
            distribution = policy.log_distribution(sample, training=False)
            distribution = (distribution*policy.temperature).log_softmax(-1)
            loss = -distribution.gather(-1, sample.tokens.to(distribution.device)[:, None]).mean()
        results.append({'game': row['game'], 'role': row['role'], 'id': row['id'], 'ce': float(loss)})
    dump(out, {'rows': results, 'mean_ce': sum(r['ce'] for r in results)/len(results)})


def retention_rows(policy, cfg):
    from ppo_preflight import request_from_row
    root = Path(cfg['warmup_data'])
    rows = [json.loads(line) for line in (root/'train.jsonl').read_text().splitlines()]
    random.Random(cfg['sampling_seed']).shuffle(rows)
    result = []
    for row in rows:
        if row['game'] not in cfg['train_games'] or row['target'].get('name') in {
            'skip','wait','wait_change','scene_snapshot','vision','find_ui','crop','track_objects','effect','verify_transition'}:
            continue
        request = request_from_row(row, root)
        try:
            item = correction_sample(policy, {'request': request, 'target': row['target'], 'game': row['game']})
        except ValueError:
            continue
        item['experience_origin'] = 'retention-sft'
        result.append(item)
        if len(result) >= cfg['dataset']['retention_rows']:
            break
    return result


def run(cfg, out):
    from context_experiment import setup
    rollout, environment = setup(cfg)
    import torch
    from training.distributed_context import DistributedContext
    from training.registry import get_game
    from training.joint_policy import parameter_digest
    from pipeline_policy import make_policy, stream_update
    from pipeline_common import preflight, write_analysis
    from context_budget_evaluation import verify_input
    from offline_ocr import prepare_input, OCRProcess
    from branch_rollout import collect_factual, collect_nodes
    from grounded_collection import collect_teacher_corrections, collect_public_demonstration
    from peft import get_peft_model_state_dict, set_peft_model_state_dict
    from training.joint_kl import cpu_copy

    if set(cfg['train_seeds']) & set(cfg['eval_seeds']):
        raise ValueError('training/evaluation seeds overlap')
    root = Path(cfg['input'])
    proof = json.loads((root/cfg['input_manifest']).read_text())
    verify_input(root, proof, cfg['runtime'])
    dump(out/'preflight.json', preflight(Path(cfg['runtime']), cfg))
    games = {g: get_game(g, store=Path(cfg['runtime'])/'data/games') for g in cfg['train_games']}
    bundle, site = prepare_input(cfg['input_root'], out/'perception-worker', manifest_sha256=cfg['perception_manifest_sha256'])
    ctx = DistributedContext(0, 1, gradient_backend='nccl')
    stopped = lambda: time.time() > cfg['deadline_unix']-cfg['evaluation_reserve_seconds']
    try:
        with OCRProcess(sys.executable, bundle, site_dir=site) as raw_ocr:
            cache = {}
            def ocr(image):
                import hashlib
                key = hashlib.sha256(image).hexdigest()
                if key not in cache:
                    cache[key] = raw_ocr(image)
                    if len(cache) > 256:
                        cache.pop(next(iter(cache)))
                return copy.deepcopy(cache[key])
            policy = make_policy(cfg, 'cuda:0', cfg['initial_checkpoint'])
            if policy.version != 944 or 'RTX PRO 6000' not in torch.cuda.get_device_name(0).upper():
                raise ValueError('requires actual944 and approved RTX Pro6000')
            initial = {k: v.detach().cpu().clone() for k,v in get_peft_model_state_dict(policy.model).items()}
            optimizer = cpu_copy(policy.optimizer.state_dict())
            start_digest = parameter_digest(policy.model)
            dump(out/'environment.json', {**environment, 'device': torch.cuda.get_device_name(0),
                'initial_policy':944, 'initial_digest':start_digest, 'reference_policy':258,
                'simulated_seconds_per_model_call':cfg['branch']['call_frames']/20,
                'compute_matched':False, 'official_kaggle_score':False})
            from ppo_preflight import request_from_row, verify
            data = Path(cfg['warmup_data'])
            warm = json.loads((data/'train.jsonl').open().readline())
            dump(out/'probability-preflight.json', verify(policy, request_from_row(warm, data)))
            evaluations = {'frozen': evaluate(policy, rollout, cfg, out, 'frozen', ocr)}

            # Controlled existing whole-trajectory group PPO, same timing model.
            control = []
            for gi, (name, game) in enumerate(games.items()):
                episodes = []
                for draw in range(4):
                    if stopped():
                        raise InterruptedError('deadline during baseline collection')
                    factual = collect_factual(policy, game, cfg['train_seeds'][0]+gi*100,
                        cfg['sampling_seed']+gi*100+draw, cfg, ocr)
                    persist_factual(factual, out/'control-data'/name/f'candidate-{draw}', torch)
                    episodes.append(factual)
                items, report = baseline_records(episodes)
                control.extend(items)
                dump(out/'control-data'/name/'group.json', report)
            control_report = stream_update(policy, ctx, control, cfg, should_stop=stopped) if control else {'updated':False}
            dump(out/'group-ppo-training.json', control_report)
            save_checkpoint(policy, out/'checkpoints/group-ppo-final', arm='group-ppo', phase='ppo', cfg=cfg)
            evaluations['group-ppo'] = evaluate(policy, rollout, cfg, out, 'group-ppo', ocr)

            set_peft_model_state_dict(policy.model, initial)
            policy.optimizer.load_state_dict(optimizer)
            policy.version, policy.next_id = 944, 0
            policy.samples.clear(); policy.calls.clear(); policy.reference.activate_default()
            if parameter_digest(policy.model) != start_digest:
                raise ValueError('correction arm failed initial weight reset')
            train_rows, val_rows, collected = [], [], []
            dataset = cfg['dataset']
            reuse=cfg.get('collection_optimization',{})
            reused=False
            if reuse.get('reuse_dataset'):
                from record_mining import load_reuse_dataset
                train_rows,val_rows,quality=load_reuse_dataset(reuse['reuse_dataset'],reuse.get('reuse_manifest_sha256'),cfg)
                train_gate,val_gate=quality['train'],quality['validation'];reused=True
                dump(out/'data-quality.json',quality)
                dump(out/'correction-train.json',train_rows);dump(out/'correction-validation.json',val_rows)
                print('GROUNDED_DATA_GATE',json.dumps({**quality,'reused':True}),flush=True)
            # Validation is a separate entire game seed, never a random row split.
            for round_index, base_seed in enumerate([] if reused else cfg['train_seeds'][:dataset['max_seed_rounds']]):
                split = 'validation' if round_index % 4 == 3 else 'train'
                for gi, (name, game) in enumerate(games.items()):
                    if stopped():
                        raise InterruptedError('insufficient verified data before deadline; no SFT started')
                    seed = base_seed+gi*100
                    demo_rows, demo = collect_public_demonstration(game, seed, cfg, ocr)
                    persist_factual(demo, out/'public-demonstrations'/name/str(seed), torch)
                    (val_rows if split == 'validation' else train_rows).extend(demo_rows)
                    print('GROUNDED_PUBLIC_DEMO',json.dumps({'game':name,'seed':seed,
                        'split':split,'rows':len(demo_rows),'outcome':demo['outcome']}),flush=True)
                    factual = collect_factual(policy, game, seed, cfg['sampling_seed']+seed, cfg, ocr)
                    folder = out/'correction-data'/name/str(seed)
                    persist_factual(factual, folder, torch)
                    def on_node(report, current):
                        dump(folder/'nodes-live.json', {'last_node': report})
                        print('GROUNDED_CORRECTION', json.dumps({'game':name,'seed':seed,'split':split,
                            'call_index':report['call_index'],'winner':report.get('winner'),
                            'rows_so_far':len(current),'rejected':report.get('rejected')}), flush=True)
                    rows, reports = collect_teacher_corrections(policy, game, factual, cfg, ocr, on_node)
                    (val_rows if split == 'validation' else train_rows).extend(rows)
                    train_rows, val_rows = deduplicate(train_rows), deduplicate(val_rows)
                    train_ids = {r['id'] for r in train_rows}
                    val_rows = [r for r in val_rows if r['id'] not in train_ids]
                    collected.append({'game':name,'seed':seed,'split':split,'reports':reports})
                    train_gate = data_gate(train_rows, cfg['train_games'], dataset['train_gate'])
                    val_gate = data_gate(val_rows, cfg['train_games'], dataset['validation_gate'])
                    dump(out/'correction-train.json', train_rows)
                    dump(out/'correction-validation.json', val_rows)
                    dump(out/'data-quality.json', {'train':train_gate,'validation':val_gate})
                    dump(out/'status.json', {'status':'running','phase':'correction-collection',
                        'game':name,'seed':seed,'train':train_gate,'validation':val_gate,'training_started':False})
                    print('GROUNDED_DATA_GATE', json.dumps({'train':train_gate,'validation':val_gate}), flush=True)
                    policy.samples.clear(); policy.calls.clear()
                if train_gate['passed'] and val_gate['passed']:
                    break
            dump(out/'correction-collection.json', collected)
            if not train_gate['passed'] or not val_gate['passed']:
                dump(out/'status.json', {'status':'data_insufficient','train':train_gate,'validation':val_gate,
                    'sft_executed':False,'ppo_executed':False,'baseline_completed':True})
                return
            supervised_validation(policy, val_rows, out/'validation-before-sft.json')
            teachers = [correction_sample(policy, r) for r in train_rows]
            for record in teachers:
                record['weight'] = 2.
            retention = retention_rows(policy, cfg)
            training = teachers*dataset['correction_replay']+retention
            sft_reports = []
            for epoch in range(dataset['sft_epochs']):
                order = list(range(len(training)))
                random.Random(cfg['sampling_seed']+epoch).shuffle(order)
                for offset in range(0, len(order), cfg['minibatch_calls_per_rank']):
                    batch = [training[i] for i in order[offset:offset+cfg['minibatch_calls_per_rank']]]
                    for row in batch:
                        row['sample'].version = policy.version
                    report = stream_update(policy, ctx, batch, {**cfg,'learning_rate':cfg['warmup_lr']},
                                           supervised=True, should_stop=stopped)
                    sft_reports.append(report)
                    dump(out/'sft-training.json', {'updates':sft_reports, 'unique_corrections':len(train_rows),
                        'retention_rows':len(retention),'epochs':dataset['sft_epochs']})
                    if len(sft_reports) % 8 == 0:
                        save_checkpoint(policy, out/f'checkpoints/sft-{len(sft_reports):04}', arm='grounded', phase='sft', cfg=cfg)
            save_checkpoint(policy, out/'checkpoints/sft-final', arm='grounded', phase='sft', cfg=cfg)
            supervised_validation(policy, val_rows, out/'validation-after-sft.json')
            evaluations['sft'] = evaluate(policy, rollout, cfg, out, 'sft', ocr)
            # Fresh behavior after SFT. Never relabel the pre-SFT rollout version.
            policy.samples.clear(); policy.calls.clear()
            records, ppo_nodes = [], []
            ppo_cfg = {**cfg,'branch':{**cfg['branch'],
                'horizon_seconds':cfg['branch']['ppo_horizon_seconds'],
                'nodes_per_episode':cfg['branch']['ppo_nodes_per_episode']}}
            for round_index in range(cfg['branch']['ppo_seed_rounds']):
                for gi, (name, game) in enumerate(games.items()):
                    seed = cfg['ppo_train_seed']+round_index+gi*100
                    factual = collect_factual(policy, game, seed, cfg['sampling_seed']+seed, cfg, ocr)
                    folder = out/'ppo-data'/name/str(seed)
                    persist_factual(factual, folder, torch)
                    def on_ppo_node(report):
                        print('GROUNDED_PPO_NODE', json.dumps({'game':name,'seed':seed,
                            'call_index':report['call_index'],'credit':report.get('credit'),
                            'root_advantages':report.get('root_advantages'),'reason':report.get('reason')}), flush=True)
                    items, _, reports = collect_nodes(policy, game, factual, ppo_cfg, ocr, on_ppo_node)
                    records.extend(items); ppo_nodes.append({'game':name,'seed':seed,'nodes':reports})
                    dump(folder/'nodes.json', reports)
                    dump(out/'ppo-coverage.json', {'records':len(records), 'games':dict(__import__('collections').Counter(r['game'] for r in records)),
                        'roles':dict(__import__('collections').Counter(r['sample'].role for r in records)),
                        'behavior_policy_version':policy.version})
                if len(records) >= cfg['branch']['min_ppo_records'] and set(r['game'] for r in records) == set(cfg['train_games']):
                    break
            dump(out/'ppo-nodes.json', ppo_nodes)
            if len(records) < cfg['branch']['min_ppo_records'] or set(r['game'] for r in records) != set(cfg['train_games']):
                dump(out/'status.json', {'status':'ppo_data_insufficient','sft_executed':True,'ppo_records':len(records),
                    'ppo_executed':False,'sft_evaluation_complete':True})
                return
            dump(out/'ppo-experience.json', [{**{k:v for k,v in r.items() if k!='sample'},
                'sample_id':r['sample'].id,'role':r['sample'].role,'policy_version':r['sample'].version} for r in records])
            report = stream_update(policy, ctx, records, cfg, should_stop=stopped)
            dump(out/'ppo-training.json', report)
            save_checkpoint(policy, out/'checkpoints/ppo-final', arm='grounded', phase='ppo', cfg=cfg)
            evaluations['sft-ppo'] = evaluate(policy, rollout, cfg, out, 'sft-ppo', ocr)
            write_analysis(out/'versus-group', evaluations['group-ppo'], evaluations['sft-ppo'],
                           labels=('기존 그룹 PPO','공개 객체 교정 SFT + fresh-root PPO'))
            write_analysis(out/'versus-frozen', evaluations['frozen'], evaluations['sft-ppo'],
                           labels=('고정944','공개 객체 교정 SFT + fresh-root PPO'))
            write_analysis(out/'ppo-effect', evaluations['sft'], evaluations['sft-ppo'], labels=('SFT','SFT+PPO'))
            dump(out/'status.json', {'status':'complete','sft_executed':True,'ppo_executed':True,
                'sft_unique_rows':len(train_rows),'sft_steps':len(sft_reports),'ppo_records':len(records),
                'ppo_steps':report['optimizer_steps'],'evaluation_cases':sum(map(len,evaluations.values())),
                'reference':258,'kl_beta':cfg['kl_beta'],'target_kl':cfg['target_kl'],'official_kaggle_score':False})
    finally:
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    try:
        run(json.loads(args.config.read_text()), args.out)
    except BaseException as error:
        dump(args.out/'status.json', {'status':'paused' if isinstance(error,InterruptedError) else 'failed',
                                    'error':repr(error),'partial_data_and_checkpoints_retained':True})
        raise
