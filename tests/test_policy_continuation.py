"""Ensure counterfactual labels use the current model, not a rule teacher."""
import copy
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock,patch

ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'kaggle'),str(ROOT)]
from policy_continuation import make_continuation
from branch_rollout import response_for
from branch_credit import Candidate
from grounded_collection import collect_teacher_corrections,replay_fork
from branch_reuse import checked_rows


class PolicyContinuationTests(unittest.TestCase):
    def request(self):
        from tests.test_branch_credit import request
        req=request();req['metadata']={'agent_role':'main'};return req

    def parent(self):
        return SimpleNamespace(torch=object(),model=SimpleNamespace(eval=Mock()),processor=None,
            temperature=1.,version=1110,encode=lambda r:None)

    def test_current_model_view_has_private_sampler_state_reset_on_retry(self):
        calls=[]
        def generate(view,requests,seeds):
            calls.append((view.model,seeds[0]));view.next_id+=1
            response=response_for({'op':'tool','name':'click','args':{'x':15,'y':15}},view.next_id)
            view.calls.append({'sampling_seed':seeds[0]});view.samples.append(SimpleNamespace())
            return [response],[]
        parent=self.parent()
        with patch('eval_inference.complete_batch',side_effect=generate),patch('grounded_teacher.PublicTeacher',side_effect=AssertionError('teacher must not run')):
            suffix=make_continuation(parent,123,'policy',None)
            suffix.complete(self.request());suffix.complete(self.request())
            self.assertIs(calls[0][0],parent.model)
            self.assertNotEqual(calls[0][1],calls[1][1])
            first=calls[0][1];suffix.reset();suffix.complete(self.request())
            self.assertEqual(calls[-1][1],first);self.assertEqual(len(suffix.records),1)
            self.assertEqual(suffix.records[0]['evidence']['policy_version'],1110)

    def test_candidates_and_baseline_all_use_policy_suffix_and_only_paired_gains_label_roots(self):
        req=self.request();values=[{'op':'tool','name':'skip','args':{}},
            *[{'op':'tool','name':'click','args':{'x':x,'y':15}} for x in [15,35,55]]]
        candidates=[Candidate(v,'factual' if i==0 else 'forced') for i,v in enumerate(values)]
        factual={'seed':1,'version':1110,'calls':[{'request':req,'response':response_for(values[0])}]}
        cfg={'deadline_unix':1e20,'sampling_seed':1,'initial_trainable_sha256':'weights1110',
            'branch':{'nodes_per_episode':1,'candidates':4,'min_margin':.001},
            'collection_optimization':{'continuation':'policy','policy_draws':0,'paired_screening':True}}
        parent=SimpleNamespace(version=1110);instances=[]
        def factory(policy,seed,mode,ocr):
            self.assertIs(policy,parent);self.assertEqual(mode,'policy')
            instance=SimpleNamespace(records=[],seed=seed);instances.append(instance);return instance
        def replay(policy,game,factual,index,value,seed,config,ocr,continuation):
            val=.5 if value==values[1] else .2
            return {'valid':True,'replay_verified':True,'task_return':val,'suffix_seed':seed,
                    'continuation_source':'policy','actions':[]}
        with (patch('grounded_collection.select_failures',return_value=[{'index':0}]),
              patch('grounded_collection.make_candidates',return_value=candidates),
              patch('policy_continuation.make_continuation',side_effect=factory),
              patch('grounded_collection.replay_fork',side_effect=replay)):
            rows,reports=collect_teacher_corrections(parent,SimpleNamespace(spec=SimpleNamespace(id='g')),factual,cfg,None)
        roots=[r for r in rows if r['supervision_kind']=='root-correction']
        self.assertEqual(len(roots),1);self.assertEqual(roots[0]['target'],values[1])
        self.assertEqual(roots[0]['evidence']['continuation_source'],'policy')
        self.assertEqual(roots[0]['evidence']['continuation_weights_sha256'],'weights1110')
        self.assertEqual(reports[0]['continuation_source'],'policy')
        self.assertEqual(len(instances),6) # baseline2 + winner2 + two rejected first pairs

    def test_teacher_and_other_weights_labels_are_not_reused_as_policy_labels(self):
        from scripts.prepare_branch_sft_round import configuration
        from correction_data import correction_row
        cfg=configuration({'selected':{'trainable_sha256':'weights1110'},'selection_eval_seeds':[2675001,2675002]})
        cfg['collection_optimization']['continuation']='policy'
        row=correction_row(self.request(),{'op':'tool','name':'click','args':{'x':15,'y':15}},cfg['train_games'][0],2781001,
            kind='root-correction',evidence={'prefix_verified':True,'paired_gains':[.1,.2]})
        self.assertEqual(checked_rows([row],cfg,'train'),[])
        model=copy.deepcopy(row);model['evidence'].update(continuation_source='policy',continuation_weights_sha256='other')
        self.assertEqual(checked_rows([model],cfg,'train'),[])
        model['evidence']['continuation_weights_sha256']='weights1110'
        self.assertEqual(len(checked_rows([model],cfg,'train')),1)

    def test_cache_separates_teacher_and_policy_continuations(self):
        from collection_efficiency import RolloutCache
        with tempfile.TemporaryDirectory(dir=ROOT/'.tools') as folder:
            cache=RolloutCache(folder,{'weights':'1110','runtime':'fixed','code':'fixed'})
            cfg={'branch':{},'rollout':{}}
            teacher=cache.key('factual',0,{},1,cfg)
            model=cache.key('factual',0,{},1,{**cfg,'collection_optimization':{'continuation':'policy'}})
            self.assertNotEqual(teacher,model)

    def test_retry_resets_model_rng_and_call_history(self):
        from branch_rollout import ReplayMismatch
        model=SimpleNamespace(is_policy_continuation=True,reset=Mock())
        with patch('grounded_collection.fork',side_effect=[ReplayMismatch('pixels'),{'valid':True}]) as run:
            result=replay_fork(continuation=model)
        model.reset.assert_called_once();self.assertEqual(run.call_count,2)
        self.assertEqual(result['prefix_attempts'],2)
