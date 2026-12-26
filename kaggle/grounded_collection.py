"""Failure-root SFT collection with explicit continuation policy and data gates.

Teacher outcomes never supply PPO advantages or policy-distributed V estimates.
Every fork starts at an actual policy trajectory; no recursive fork expansion.
"""
import copy
from dataclasses import asdict

from branch_credit import make_candidates
from branch_rollout import ReplayMismatch, choice, fork
from correction_data import correction_row, teacher_winner
from failure_sampling import select_failures
from grounded_teacher import PublicTeacher, NoGroundedAction


def replay_fork(*args, **kwargs):
    # Retry only prefix reconstruction, never select retries by achieved score.
    failures = []
    for attempt in range(2):
        teacher=kwargs.get('continuation')
        if attempt and (getattr(teacher,'is_public_teacher',False) or getattr(teacher,'is_policy_continuation',False)):
            teacher.reset()
        try:
            actual_args=list(args);actual_kwargs=dict(kwargs)
            config=actual_args[6] if len(actual_args)>6 else actual_kwargs.get('cfg')
            if attempt and config and config.get('collection_optimization',{}).get('training_clock_rate',1)>1:
                config=copy.deepcopy(config)
                config['collection_optimization']['training_clock_rate']=1
                if len(actual_args)>6:actual_args[6]=config
                else:actual_kwargs['cfg']=config
            outcome = fork(*actual_args, **actual_kwargs)
            outcome['prefix_attempts'] = attempt+1
            outcome['prefix_failures'] = failures
            return outcome
        except ReplayMismatch as error:
            failures.append(str(error))
    raise ReplayMismatch('; '.join(failures))


def suffix_rows(records, actions, game, seed, evidence):
    events = {event.get('sample_id'): (item, event) for item in actions
              for event in item['trace'].get('events', [])}
    rows = []
    for record in records:
        found = events.get(record['sample_id'])
        if found is None:
            continue
        item, event = found
        if item['trace'].get('status') != 'complete' or event.get('operation') == 'invalid':
            continue
        if event.get('tool_result', {}).get('status') == 'tool_error':
            continue
        value = record['target']
        if value.get('name') in {'skip', 'wait', 'wait_change', 'release_inputs', 'crop', 'scroll'}:
            continue
        rows.append(correction_row(record['request'], value, game, seed,
            kind='verified-success-continuation', evidence={**evidence,
                'continuation_public_evidence': record['evidence'], 'source_step': record['step']}))
    return rows


def collect_public_demonstration(game, seed, cfg, ocr):
    """Supplement sparse root corrections with a verified positive trajectory.

    These rows are identified as demonstration supervision, not counterfactual
    labels or proof of individual call contributions. Root-correction gates
    still have to pass independently.
    """
    from branch_rollout import collect_factual, task_value
    teacher = PublicTeacher(seed, ocr, delegate=True)
    factual = collect_factual(teacher, game, seed, seed, cfg, ocr)
    initial = task_value(factual['initial']['reading'], game.spec.scoring, cfg, game.spec.id)
    progress = factual['outcome']-initial
    if progress < .05:
        return [], factual
    evidence = {'native_trajectory_gain':progress,'final_reading':factual['final_reading'],
        'source':'independent public-pixel teacher trajectory',
        'individual_call_causal_effect_verified':False,'not_a_policy_value_estimate':True}
    actions = [{'trace': step['trace']} for step in factual['steps'] if not step.get('unexecuted')]
    rows = suffix_rows(teacher.records, actions, game.spec.id, seed, evidence)
    for row in rows:
        row['supervision_kind'] = 'verified-positive-demonstration'
    return rows, factual


def collect_teacher_corrections(policy, game, factual, cfg, ocr, on_node=None, accept_context=None):
    all_rows, reports = [], []
    from collection_efficiency import RolloutCache,cache_identity,digest,screened_comparisons,usable
    optimization=cfg.get('collection_optimization',{})
    mode=optimization.get('continuation','public-teacher')
    if mode not in {'policy','public-teacher'}:raise ValueError('unknown branch continuation')
    cache=(RolloutCache(optimization['cache_dir'],cache_identity(policy,cfg))
        if optimization.get('cache_dir') else None)
    factual_id=digest({**factual,'calls':[{k:v for k,v in c.items() if k!='sample'} for c in factual['calls']]})
    node_limit=cfg['branch']['nodes_per_episode'];attempted_nodes=0
    ranked=select_failures(factual,len(factual['calls']) if accept_context is not None else node_limit,cfg)
    for selection in ranked:
        if attempted_nodes>=node_limit:break
        from time import time
        if time() > cfg['deadline_unix']-cfg.get('evaluation_reserve_seconds', 1800):
            raise InterruptedError('collection deadline; retain data without starting SFT')
        index = selection['index']
        node = factual['calls'][index]
        request = node['request']
        stage='decode_original';diagnostics=None
        try:
            if accept_context is not None and not accept_context(request):
                report={'call_index':index,'selection':selection,'rejected':'context reserved by other split',
                        'rejected_stage':'split_ownership','new_rows':0}
                reports.append(report)
                if on_node:on_node(report,all_rows)
                continue
            attempted_nodes+=1
            original = choice(node['response'])
            draws = []
            for draw in range(optimization.get('policy_draws',2)):
                seed = cfg['sampling_seed']+factual['seed']*31+index*101+draw
                policy.torch.manual_seed(seed)
                policy.torch.cuda.manual_seed_all(seed)
                draws.append(choice(policy.complete(copy.deepcopy(request))))
                policy.samples.pop()
            stage='candidate_generation'
            candidates = make_candidates(request, original, draws, count=optimization.get('candidates',cfg['branch']['candidates']),
                                         seed=factual['seed']+index, ocr=ocr)
            cache_keys={}
            def execute(candidate,rep):
                if time() > cfg['deadline_unix']-cfg.get('evaluation_reserve_seconds',1800):
                    raise InterruptedError('deadline before next correction suffix')
                suffix_seed = cfg['sampling_seed']+index*101+factual['seed']+rep
                key=cache.key(factual_id,index,candidate.value,suffix_seed,cfg) if cache else None
                if key:
                    cache_keys.setdefault(candidate.key,[]).append(key)
                    previous=cache.get(key)
                    if previous:return previous['outcome'],previous['records']
                from policy_continuation import make_continuation
                teacher=make_continuation(policy,suffix_seed,mode,ocr)
                try:
                    outcome = replay_fork(policy, game, factual, index, candidate.value,
                        suffix_seed, cfg, ocr, continuation=teacher)
                    if outcome.get('continuation_source')!=mode:
                        raise ValueError('continuation source differs from requested label semantics')
                    if cache:cache.put(key,outcome,teacher.records)
                    return outcome,teacher.records
                except (ReplayMismatch, NoGroundedAction) as error:
                    return {'valid':False,'replay_verified':False,'reason':str(error)},[]
            stage='paired_comparison'
            outcomes,demonstrations,cost=screened_comparisons(candidates,execute,
                margin=cfg['branch']['min_margin'],screen=optimization.get('paired_screening',False))
            from branch_diagnostics import summarize
            diagnostics=summarize(candidates,outcomes,cfg['branch']['min_margin'])
            stage='label_export'
            winner = teacher_winner(candidates, outcomes, cfg['branch']['min_margin'])
            produced = []
            if winner:
                baseline = [x['task_return'] for x in outcomes[candidates[0].key]]
                gains = [x['task_return']-b for x, b in zip(outcomes[winner.key], baseline)]
                evidence = {'prefix_verified': True, 'continuation': 'same '+mode+' for each candidate',
                    'continuation_source':mode,'continuation_policy_version':policy.version if mode=='policy' else None,
                    'continuation_weights_sha256':cfg.get('initial_trainable_sha256') if mode=='policy' else None,
                    'policy_version': factual['version'], 'parent_call': index, 'selection': selection,
                    'baseline_returns': baseline, 'winning_returns': [x['task_return'] for x in outcomes[winner.key]],
                    'paired_gains': gains, 'native_outcome_used_for_labels_only': True,
                    'not_a_policy_value_estimate': True}
                produced.append(correction_row(request, winner.value, game.spec.id, factual['seed'],
                    kind='root-correction', evidence=evidence))
                for outcome, records in zip(outcomes[winner.key], demonstrations[winner.key]):
                    produced.extend(suffix_rows(records, outcome['actions'], game.spec.id, factual['seed'], evidence))
            # Successful suffix demonstrations remain useful even when no
            # forced root beats the baseline. They are weak trajectory labels,
            # never proof that every individual call caused the improvement.
            if optimization.get('harvest_positive_suffixes',False):
                for candidate in candidates:
                    for outcome,records in zip(outcomes[candidate.key],demonstrations[candidate.key]):
                        if usable(outcome) and outcome['task_return']>=optimization.get('positive_suffix_gain',.05):
                            rows=suffix_rows(records,outcome['actions'],game.spec.id,factual['seed'],
                                {'prefix_verified':True,'native_suffix_return':outcome['task_return'],
                                 'individual_call_causal_effect_verified':False,'source':'verified positive '+mode+' suffix',
                                 'continuation_source':mode,'continuation_policy_version':policy.version if mode=='policy' else None,
                                 'continuation_weights_sha256':cfg.get('initial_trainable_sha256') if mode=='policy' else None})
                            for row in rows:row['supervision_kind']='verified-positive-demonstration'
                            produced.extend(rows)
            all_rows.extend(produced)
            report = {'call_index': index, 'selection': selection, 'candidate_count': len(candidates),
                'candidates': [asdict(c) for c in candidates], 'outcomes': outcomes,
                'winner': winner.key if winner else None, 'new_rows': len(produced),
                'continuation_source': mode, 'ppo_eligible': False,
                'collection_cost':cost,'cache_keys':cache_keys,'diagnostics':diagnostics,
                'cache_totals':{'hits':cache.hits,'misses':cache.misses} if cache else None}
            if not cache:report['teacher_records']=demonstrations
        except (ValueError, ReplayMismatch) as error:
            report = {'call_index': index, 'selection': selection, 'rejected': str(error), 'new_rows': 0,
                      'rejected_stage':stage,'diagnostics':diagnostics}
        reports.append(report)
        if on_node:
            on_node(report, all_rows)
    return all_rows, reports
