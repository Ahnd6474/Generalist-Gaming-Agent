import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'kaggle'), str(ROOT)]
from branch_credit import Candidate, make_candidates, monte_carlo_credit, ppo_record


def request():
    from structured_actions import operation_schema
    cards = {'skip': {'parameters': {'type': 'object', 'properties': {}, 'additionalProperties': False}},
             'click': {'parameters': {'type': 'object', 'required': ['x', 'y'], 'additionalProperties': False,
                        'properties': {'button': {'enum': ['left']}, 'x': {'type': 'integer', 'minimum': 0, 'maximum': 100},
                                       'y': {'type': 'integer', 'minimum': 0, 'maximum': 100}}}}}
    import json
    state = {'frame': 0, 'game': {'width': 100, 'height': 100, 'controls': 'Click moving targets.',
             'description': 'Visible targets'}, 'returned_results': [{'tool': 'vision', 'result': {'frame': 0,
             'objects': [{'kind': 'target', 'box': [x, y, x+10, y+10], 'selectable': True}
                         for x, y in [(10,10),(30,10),(50,10),(70,10)]]}}]}
    return {'response_schema': operation_schema(cards, ['skill'], 'main'),
            'messages': [{'role': 'user', 'content': [{'type': 'text', 'text': json.dumps(state)}]}]}


class BranchCreditTests(unittest.TestCase):
    def candidates(self):
        return [Candidate({'a': 0}, 'factual'), Candidate({'a': 1}, 'policy', [0, 1]),
                Candidate({'a': 2}, 'forced'), Candidate({'a': 3}, 'forced')]

    def outcomes(self, cs, scores, costs=None):
        return {c.key: [{'task_return': score, 'cost': cost, 'valid': True, 'replay_verified': True}]
                for c, score, cost in zip(cs, scores, costs or [0]*len(cs))}

    def test_four_to_six_distinct_valid_candidates(self):
        from structured_actions import validate_target
        original = {'op': 'tool', 'name': 'skip', 'args': {}}
        draw = {'op': 'tool', 'name': 'click', 'args': {'x': 50, 'y': 50}}
        for count in [4, 5, 6]:
            cs = make_candidates(request(), original, [draw, draw], count=count)
            self.assertEqual(len(cs), count)
            self.assertEqual(len({c.key for c in cs}), count)
            self.assertEqual(cs[1].policy_draws, [0, 1])
            for c in cs:
                validate_target(c.value, request()['response_schema'])

    def test_duplicate_draw_multiplicity_and_forced_exclusion(self):
        cs = self.candidates()
        result = monte_carlo_credit(cs, self.outcomes(cs, [1, .5, 100, 90]))
        self.assertEqual(result['v_policy_mc'], .5)
        self.assertEqual(result['advantage'], .5)
        self.assertEqual(result['policy_draw_count'], 2)
        self.assertEqual(result['correction_key'], cs[2].key)

    def test_distinct_draws_have_empirical_sampling_weights(self):
        cs = self.candidates()
        cs[2].source = 'policy'
        cs[2].policy_draws = [2]
        r = monte_carlo_credit(cs, self.outcomes(cs, [1, 0, .9, 100]))
        self.assertAlmostEqual(r['v_policy_mc'], .3)

    def test_cost_only_differences_cannot_train(self):
        cs = self.candidates()
        r = monte_carlo_credit(cs, self.outcomes(cs, [0]*4, [.01, 0, 0, 0]))
        self.assertEqual(r['advantage'], 0)
        self.assertIsNone(r['correction_key'])

    def test_forced_improvement_is_sft_only_when_policy_has_no_signal(self):
        cs = self.candidates()
        r = monte_carlo_credit(cs, self.outcomes(cs, [0, 0, 1, 0], [.01, 0, 0, 0]))
        self.assertEqual(r['advantage'], 0)
        self.assertEqual(r['correction_key'], cs[2].key)

    def test_unverified_branch_rejects_entire_node(self):
        cs = self.candidates()
        outcomes = self.outcomes(cs, [0, 1, 2, 3])
        outcomes[cs[0].key][0]['replay_verified'] = False
        self.assertFalse(monte_carlo_credit(cs, outcomes)['accepted'])

    def test_noisy_forced_winner_is_not_a_correction_label(self):
        cs = self.candidates()
        outcomes = self.outcomes(cs, [0, 0, 1, 0])
        for rows in outcomes.values():
            rows.append(dict(rows[0]))
        outcomes[cs[2].key][1]['task_return'] = -.1
        self.assertIsNone(monte_carlo_credit(cs, outcomes)['correction_key'])

    def test_forced_actions_cannot_be_wrapped_as_ppo(self):
        sample = SimpleNamespace(old_logps=[-.1])
        with self.assertRaises(ValueError):
            ppo_record(sample, 'game', 1., origin='forced')
        self.assertEqual(ppo_record(sample, 'game', 1., origin='factual')['experience_origin'], 'factual')
        sample.collection_origin = 'auxiliary'
        with self.assertRaises(ValueError):
            ppo_record(sample, 'game', 1., origin='factual')

    def test_real_optimizer_rejects_forced_record_and_updates_factual_credit(self):
        from tests.test_game_pipeline import PipelineTest
        from pipeline_policy import stream_update
        p, ctx, records, cfg = PipelineTest().toy()
        record = records[0]
        record['experience_origin'] = 'forced-correction-sft'
        with self.assertRaisesRegex(ValueError, 'forced'):
            stream_update(p, ctx, [record], cfg)
        record['experience_origin'] = 'factual'
        result = stream_update(p, ctx, [record], cfg)
        self.assertTrue(result['updated'])

    def test_memory_changes_are_distinct_decisions(self):
        from branch_credit import action_key
        self.assertNotEqual(action_key({'a': 0, 'memory': 'left'}), action_key({'a': 0, 'memory': 'right'}))

    def test_replay_failure_cannot_turn_into_fallback_skip(self):
        from branch_rollout import ReplayMismatch
        self.assertFalse(issubclass(ReplayMismatch, Exception))

    def test_only_factual_calls_selected(self):
        from branch_rollout import select_nodes
        rows = {'calls': [{'response': {'choices': [{'finish_reason': 'stop'}]}} for _ in range(10)]}
        self.assertEqual(select_nodes(rows, 2), [0, 9])


if __name__ == '__main__':
    unittest.main()
