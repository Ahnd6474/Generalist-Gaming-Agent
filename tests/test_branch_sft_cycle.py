import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'kaggle'),str(ROOT)]
from branch_sft_cycle import gate,retention_rows,retention_records,split_rows,validate_config
from scripts.prepare_branch_sft_round import configuration,notebook
from scripts.select_branch_sft_start import select


def row(game,seed,score,started=True):
    return {'game':game,'seed':seed,'raw_score':score,'normalized_score':score,
            'started':started,'status':'complete','reward_valid':True,'repeated_steps':0,'valid_action_steps':10}


def report(before,after,left='original',right='trained'):
    return {'schema':'gga-paired-sft-evaluation-v1','official_kaggle_score':False,
        'games':[{'game':g} for g in sorted({r['game'] for r in before})],
        'condition':{'eval_seeds':[1,2]},'before':before,'after':after,
        'before_weights_sha256':left,'after_weights_sha256':right}


class SelectionTests(unittest.TestCase):
    def test_start_regression_is_not_hidden_by_higher_conditional_score(self):
        before=[row('a',1,.3),row('a',2,.3)]
        after=[row('a',1,.9),row('a',2,.9,False)]
        value=select({'one':report(before,after)})
        self.assertEqual(value['selected']['trainable_sha256'],'original')

    def test_same_weights_pool_runs_and_missing_scores_are_excluded_for_every_candidate(self):
        before=[row('a',1,.2),row('a',2,None)]
        trained=[row('a',1,.4),row('a',2,1)]
        other=[row('a',1,.5),row('a',2,.1)]
        value=select({'one':report(before,trained),'two':report(before,other,right='second')})
        self.assertEqual(value['common_valid_cases'],1)
        self.assertEqual(value['selected']['trainable_sha256'],'second')
        original=next(r for r in value['ranking'] if r['trainable_sha256']=='original')
        self.assertEqual(len(original['runs']),2)
        self.assertFalse(value['missing_scores_are_zero'])

    def test_incomplete_evaluation_cannot_trigger_model_selection(self):
        before=[row('a',1,.2),row('a',2,.3)]
        with self.assertRaisesRegex(ValueError,'incomplete'):
            select({'one':report(before,before[:1])})

    def test_different_runtime_conditions_cannot_be_ranked_together(self):
        rows=[row('a',1,.2),row('a',2,.3)]
        first=report(rows,rows);second=copy.deepcopy(first)
        second['condition']['eval_seconds']=30
        with self.assertRaisesRegex(ValueError,'conditions'):select({'one':first,'two':second})


class CycleTests(unittest.TestCase):
    def config(self):return configuration({'selected':{'trainable_sha256':'frozen'},'selection_eval_seeds':[2675001,2675002]})

    def test_seeds_and_ppo_guard_are_checked_before_model_load(self):
        cfg=self.config();validate_config(cfg)
        for mutation in [{'ppo_enabled':True},{'eval_seeds':[2781001,2785001]},
                         {'branch_validation_seeds':[2781001]}]:
            with self.subTest(mutation=mutation),self.assertRaises(ValueError):validate_config({**cfg,**mutation})

    def test_validation_context_is_removed_from_training_and_duplicates_do_not_inflate_roots(self):
        def correction(identity):
            return {'id':identity,'game':'a','seed':2,'role':'main','native_verified':True,
                    'ppo_eligible':False,'supervision_kind':'root-correction'}
        shared=correction('same');other=correction('different')
        train,validation=split_rows([shared,shared,other],[shared])
        self.assertEqual([r['id'] for r in train],['different'])
        self.assertEqual(len(validation),1)
        limits={'min_rows':2,'min_root_corrections':2,'min_rows_per_game':1,
                'min_seeds_per_game':1,'min_subagent_rows':0,'min_games':2}
        value=gate([shared,shared],limits)
        self.assertFalse(value['passed']);self.assertEqual(value['unique_rows'],1)

    def test_retention_uses_verified_successes_role_coverage_and_seed_exclusion(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'.tools') as tmp:
            data=[]
            for index,role in enumerate(['main','main','skill','coach']):
                data.append({'id':str(index),'game':'a','seed':4,'role':role,'native_event_verified':True,
                             'kind':'success','target':{'op':'return'}})
            data += [{**data[0],'id':'fake','native_event_verified':False},
                     {**data[0],'id':'replay','kind':'public_tool_replay:vision'},
                     {**data[0],'id':'holdout','seed':99},
                     {**data[0],'id':'wait','target':{'name':'skip'}}]
            (Path(tmp)/'train.jsonl').write_text('\n'.join(json.dumps(r) for r in data))
            chosen=retention_rows(tmp,['a'],{99},3,71)
            self.assertEqual({r['role'] for r in chosen},{'main','skill','coach'})
            self.assertFalse({r['id'] for r in chosen}&{'fake','replay','holdout','wait'})

    def test_notebook_embeds_the_sft_only_entrypoint_and_fresh_full_evaluation(self):
        choice={'selected':{'trainable_sha256':'frozen'},'selection_eval_seeds':[2675001,2675002]}
        nb=notebook(choice,'manifest','archive')
        codes=[''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code']
        for i,text in enumerate(codes):compile(text,str(i),'exec')
        self.assertIn('branch_sft_cycle.py',codes[-1]);self.assertNotIn('grounded_experiment.py',codes[-1])
        cfg=self.config();self.assertEqual(len(cfg['eval_games']),38)
        self.assertFalse(cfg['ppo_enabled']);self.assertNotIn('cavebots',cfg['retention_games'])
        self.assertEqual(cfg['eval_seeds'],[2785001,2785002])

    def test_retention_cannot_reintroduce_the_validation_context(self):
        from unittest.mock import patch
        from correction_data import context_key
        def request(memory):
            return {'metadata':{'agent_role':'main'},'messages':[{'role':'user','content':[
                {'type':'text','text':json.dumps({'game':{'controls':'click'},'memory':memory})}]}]}
        one,two=request('validation'),request('training')
        rows=[{'game':'a','id':'one','target':{'op':'return'}},
              {'game':'a','id':'two','target':{'op':'return'}}]
        with patch('ppo_preflight.request_from_row',side_effect=[one,two]):
            kept,records=retention_records(rows,ROOT,[{'id':context_key(one)}])
        self.assertEqual([r['id'] for r in kept],['two'])
        self.assertEqual(records[0]['row']['request'],two)


if __name__=='__main__':unittest.main()
