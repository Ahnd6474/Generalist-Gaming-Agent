import copy
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'kaggle'),str(ROOT)]
from branch_diagnostics import summarize,split_summary
from correction_data import teacher_winner
from scripts.audit_branch_collection import analyze


class DiagnosticTests(unittest.TestCase):
    def candidates(self):return [SimpleNamespace(key=str(i),source='factual' if not i else 'forced') for i in range(4)]
    def outcome(self,value,valid=True):return {'task_return':value,'valid':valid,'replay_verified':valid,'wall_s':3}

    def test_distinguishes_replay_failure_screening_and_inconsistent_gain(self):
        cs=self.candidates();o=self.outcome
        results={'0':[o(.2),o(.3)],'1':[dict(o(0,False),reason='pixel mismatch')],
                 '2':[o(.1)],'3':[o(.5),o(.3)]}
        saved=copy.deepcopy(results);value=summarize(cs,results,.001)
        self.assertEqual(value['invalid_reasons'],{'pixel mismatch':1})
        self.assertEqual(value['candidate_classification'],{'invalid_candidate_suffix':1,
            'confirmation_not_executed':1,'insufficient_or_inconsistent_native_gain':1})
        self.assertEqual(results,saved);self.assertIsNone(teacher_winner(cs,results,.001))

    def test_baseline_failure_is_not_reported_as_an_equal_score(self):
        cs=self.candidates();o=self.outcome
        values={'0':[o(0,False),o(0)],'1':[o(1),o(1)],'2':[],'3':[]}
        report=summarize(cs,values,.001)
        self.assertFalse(report['baseline_valid'])
        self.assertEqual(report['candidate_classification'],{'baseline_invalid_or_incomplete':3})
        self.assertIsNone(teacher_winner(cs,values,.001))

    def test_consistent_gain_classification_agrees_with_the_existing_labeler(self):
        cs=self.candidates();o=self.outcome
        values={'0':[o(.2),o(.3)],'1':[o(.4),o(.5)],'2':[o(.2)],'3':[o(.3),o(.1)]}
        report=summarize(cs,values,.001)
        self.assertEqual(report['candidate_classification']['consistent_native_gain'],1)
        self.assertEqual(teacher_winner(cs,values,.001).key,'1')

    def test_reports_training_roots_removed_by_validation_priority(self):
        def r(identity):return {'id':identity,'game':'a','seed':1,'role':'main',
                                'supervision_kind':'root-correction'}
        first=r('reserved');second=r('train')
        summary=split_summary([first,first,second],[first])
        self.assertEqual(summary['raw_train_roots'],3)
        self.assertEqual(summary['deduplicated_train_roots'],2)
        self.assertEqual(summary['validation_overlap_roots'],1)
        self.assertEqual(summary['retained_train_roots'],1)

    def test_live_log_audit_keeps_unreported_inner_failures_unknown(self):
        rows=[]
        for index,winner in enumerate([None,'winner']):
            node={'game':'a','seed':1,'split':'train','candidate_count':4,'winner':winner,'rejected':None,'rows':index}
            rows.append({'time':index*200+1,'data':'BRANCH_SFT_NODE '+json.dumps(node)+'\n'})
        raw='\n'.join('data: '+json.dumps(r) for r in rows)
        report=analyze(raw)
        self.assertEqual(report['splits']['train']['winner_nodes_before_context_dedup'],1)
        self.assertEqual(report['splits']['train']['no_winner_with_unreported_inner_reason'],1)
        self.assertFalse(report['inner_replay_failure_counts_available'])
        self.assertEqual(report['node_time_summary']['median_s'],200)


if __name__=='__main__':unittest.main()
