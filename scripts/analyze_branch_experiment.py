"""Audit measured pilot results, learner provenance and checkpoint certificates."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def digest(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def analyze(root):
    status = load(root/'status.json')
    if status['status'] != 'complete':
        raise ValueError('cannot report an incomplete pilot as complete')
    arms = ['frozen', 'group-ppo', 'branch-vine-sft']
    evaluations = {arm: load(root/f'{arm}-evaluation.json') for arm in arms}
    keys = {(r['game'], r['seed']) for r in evaluations['frozen']}
    if len(keys) != 8 or any({(r['game'], r['seed']) for r in rows} != keys or len(rows) != 8
                             for rows in evaluations.values()):
        raise ValueError('expected the same8 held-out game/seed pairs in each arm')
    training = {arm: load(root/f'{arm}-training.json') for arm in arms[1:]}
    env = load(root/'environment.json')
    for arm, reports in training.items():
        if reports[0]['ppo']['before'] != env['initial_digest']:
            raise ValueError('arms did not share actual initial trainable weights: '+arm)
    verified = []
    for certificate in sorted((root/'checkpoints').glob('*/checkpoint.json')):
        proof = load(certificate)
        for name, sha in proof['files_sha256'].items():
            path = (certificate.parent/name).resolve()
            if not path.is_relative_to(certificate.parent.resolve()) or digest(path) != sha:
                raise ValueError('incomplete/changed checkpoint: '+name)
        verified.append({'folder': str(certificate.parent), 'files': len(proof['files_sha256']),
                         'policy': load(certificate.parent/'policy.json')})
    groups = load(root/'branch-vine-sft/cycle-0/collection.json')
    nodes = [(group['game'], row) for group in groups for row in group['nodes']]
    accepted = [(game, row) for game, row in nodes if row.get('credit', {}).get('accepted')]
    forced = []
    duplicate_draws = 0
    for game, node in accepted:
        for candidate in node['candidates']:
            if candidate['source'] == 'factual':
                duplicate_draws += len(candidate['policy_draws'])
            if candidate['source'] == 'forced':
                value = candidate['value']
                forced.append({'game': game, 'call_index': node['call_index'], 'value': value,
                    'mean_native_return': node['credit']['native_values'][candidate['key']],
                    'factual_native_return': node['credit']['native_values'][node['candidates'][0]['key']],
                    'consistent_correction': candidate['key'] == node['credit'].get('correction_key')})
    experience = load(root/'branch-vine-sft/cycle-0/ppo-experience.json')
    corrections = load(root/'branch-vine-sft/cycle-0/correction-sft.json')
    if any(r['experience_origin'] != 'factual' for r in experience):
        raise ValueError('forced alternative leaked into PPO')
    if any(r['ppo_eligible'] is not False or r['origin'] != 'forced-counterfactual' for r in corrections):
        raise ValueError('correction provenance differs')
    paired = Counter()
    left = {(r['game'], r['seed']): r for r in evaluations['group-ppo']}
    for right in evaluations['branch-vine-sft']:
        before = left[(right['game'], right['seed'])]
        if not before['started'] and not right['started']:
            paired['same_failure'] += 1
        elif before['started'] != right['started']:
            paired['improved' if right['started'] else 'worse'] += 1
        elif before['raw_score'] is None or right['raw_score'] is None:
            paired['unmeasured'] += 1
        else:
            # All four pilot games use higher-is-better native outcomes.
            paired['improved' if right['raw_score'] > before['raw_score'] else
                   'worse' if right['raw_score'] < before['raw_score'] else 'same_score'] += 1
    return {'status': 'complete', 'kernel_version': 1, 'real_episodes': 24,
        'initial_policy': 944, 'reference_policy': 258, 'environment': env,
        'evaluations': evaluations, 'training': training, 'checkpoint_certificates': verified,
        'nodes': len(nodes), 'accepted_nodes': len(accepted),
        'rejected_nodes': [{'game': game, **row} for game, row in nodes if not row.get('credit', {}).get('accepted')],
        'accepted_candidates': sum(len(row['candidates']) for _, row in accepted),
        'verified_suffixes': sum(len(rows) for _, node in accepted for rows in node['outcomes'].values()),
        'policy_draws_equal_to_factual': duplicate_draws,
        'policy_draws': sum(node['credit']['policy_draw_count'] for _, node in accepted),
        'ppo_experience': experience, 'correction_rows': len(corrections), 'forced_candidates': forced,
        'forced_tools': dict(Counter(row['value'].get('name', row['value'].get('op')) for row in forced)),
        'branch_vs_group': dict(paired), 'official_kaggle_score': False,
        'compute_matched': False, 'improvement_confirmed': False}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=ROOT/'.tools/branch-pilot-v3/output/gga-branch-pilot-results')
    parser.add_argument('--out', type=Path, default=ROOT/'.tools/branch-pilot-v3/audit.json')
    args = parser.parse_args()
    result = analyze(args.root)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    print(json.dumps({k: result[k] for k in ['real_episodes', 'nodes', 'accepted_nodes', 'accepted_candidates',
        'verified_suffixes', 'policy_draws_equal_to_factual', 'policy_draws', 'ppo_experience',
        'correction_rows', 'forced_tools', 'branch_vs_group']}, ensure_ascii=False, indent=2))
    print('CHECKPOINT_CERTIFICATES_OK', len(result['checkpoint_certificates']))


if __name__ == '__main__':
    main()
