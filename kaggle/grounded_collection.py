"""Failure-root SFT collection with public teacher continuations and data gates.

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
        try:
            outcome = fork(*args, **kwargs)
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
                'teacher_public_evidence': record['evidence'], 'source_step': record['step']}))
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


def collect_teacher_corrections(policy, game, factual, cfg, ocr, on_node=None):
    all_rows, reports = [], []
    for selection in select_failures(factual, cfg['branch']['nodes_per_episode'], cfg):
        from time import time
        if time() > cfg['deadline_unix']-cfg.get('evaluation_reserve_seconds', 1800):
            raise InterruptedError('collection deadline; retain data without starting SFT')
        index = selection['index']
        node = factual['calls'][index]
        request = node['request']
        try:
            original = choice(node['response'])
            draws = []
            for draw in range(2):
                seed = cfg['sampling_seed']+factual['seed']*31+index*101+draw
                policy.torch.manual_seed(seed)
                policy.torch.cuda.manual_seed_all(seed)
                draws.append(choice(policy.complete(copy.deepcopy(request))))
                policy.samples.pop()
            candidates = make_candidates(request, original, draws, count=cfg['branch']['candidates'],
                                         seed=factual['seed']+index, ocr=ocr)
            outcomes, demonstrations = {}, {}
            for candidate in candidates:
                outcomes[candidate.key], demonstrations[candidate.key] = [], []
                for rep in range(2):
                    if time() > cfg['deadline_unix']-cfg.get('evaluation_reserve_seconds',1800):
                        raise InterruptedError('deadline before next correction suffix')
                    suffix_seed = cfg['sampling_seed']+index*101+factual['seed']+rep
                    teacher = PublicTeacher(suffix_seed, ocr, delegate=True)
                    try:
                        outcome = replay_fork(policy, game, factual, index, candidate.value,
                            suffix_seed, cfg, ocr, continuation=teacher)
                        outcomes[candidate.key].append(outcome)
                        demonstrations[candidate.key].append(teacher.records)
                    except (ReplayMismatch, NoGroundedAction) as error:
                        outcomes[candidate.key].append({'valid': False, 'replay_verified': False,
                                                       'reason': str(error)})
                        demonstrations[candidate.key].append([])
            winner = teacher_winner(candidates, outcomes, cfg['branch']['min_margin'])
            produced = []
            if winner:
                baseline = [x['task_return'] for x in outcomes[candidates[0].key]]
                gains = [x['task_return']-b for x, b in zip(outcomes[winner.key], baseline)]
                evidence = {'prefix_verified': True, 'continuation': 'same public teacher for each candidate',
                    'policy_version': factual['version'], 'parent_call': index, 'selection': selection,
                    'baseline_returns': baseline, 'winning_returns': [x['task_return'] for x in outcomes[winner.key]],
                    'paired_gains': gains, 'native_outcome_used_for_labels_only': True,
                    'not_a_policy_value_estimate': True}
                produced.append(correction_row(request, winner.value, game.spec.id, factual['seed'],
                    kind='root-correction', evidence=evidence))
                for outcome, records in zip(outcomes[winner.key], demonstrations[winner.key]):
                    produced.extend(suffix_rows(records, outcome['actions'], game.spec.id, factual['seed'], evidence))
                all_rows.extend(produced)
            report = {'call_index': index, 'selection': selection, 'candidate_count': len(candidates),
                'candidates': [asdict(c) for c in candidates], 'outcomes': outcomes,
                'winner': winner.key if winner else None, 'new_rows': len(produced),
                'continuation_source': 'public-teacher', 'ppo_eligible': False}
        except (ValueError, ReplayMismatch) as error:
            report = {'call_index': index, 'selection': selection, 'rejected': str(error), 'new_rows': 0}
        reports.append(report)
        if on_node:
            on_node(report, all_rows)
    return all_rows, reports
