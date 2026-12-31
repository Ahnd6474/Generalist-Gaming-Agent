from contextlib import ExitStack,redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock,patch

ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'kaggle'),str(ROOT)]


class DemonstrationCycleTests(unittest.TestCase):
    def test_disjoint_native_demonstrations_validate_sft_without_comparing_twelve_suffixes(self):
        from scripts.prepare_branch_sft_round import configuration
        from branch_sft_cycle import run
        from correction_data import correction_row
        from tests.test_model_tool_branches import request
        cfg=configuration({'selected':{'trainable_sha256':'fixed'},'selection_eval_seeds':[2675001,2675002]})
        cfg.update(train_games=['a','b'],eval_games=['a','b'],branch_train_seeds=[1001],branch_validation_seeds=[3001],
            eval_seeds=[5001,5002],input_root='unused',runtime='unused',initial_checkpoint='unused',
            perception_manifest_sha256='unused',retention_data='unused',deadline_unix=time.time()+20000,
            sft_supervision_mode='verified-demonstrations-and-paired-corrections',validation_collection='model-demonstrations',
            validation_demonstration_games=['a','b'])
        cfg['collection_optimization']['continuation']='policy'
        limits={'min_rows':2,'min_root_corrections':2,'min_rows_per_game':1,'min_seeds_per_game':1,'min_subagent_rows':0,'min_games':2}
        cfg['dataset']['train_gate']=dict(limits)
        cfg['dataset']['validation_gate']={**limits,'min_root_corrections':0}
        train_cases=[];val_cases=[]
        def row(game,seed,kind):
            req=request();part=req['messages'][0]['content'][0];state=json.loads(part['text'])
            state['memory']={'id':str((game,seed))};part['text']=json.dumps(state)
            return correction_row(req,{'op':'tool','name':'click','args':{'x':15,'y':15}},game,seed,kind=kind,
                evidence={'prefix_verified':kind=='root-correction','paired_gains':[.1,.2]})
        def demonstration(policy,game,seed,local,ocr,initial_phase):
            val_cases.append((game.spec.id,seed,initial_phase))
            return [row(game.spec.id,seed,'verified-positive-demonstration')],{'calls':[]},{'native_gain':.1}
        def factual(view,game,seed,*args):
            train_cases.append((game.spec.id,seed));return {'game':game.spec.id,'seed':seed}
        def corrections(policy,game,f,local,ocr,on_node,accept):
            self.assertIn(f['seed'],{1001,1101})
            r=row(game.spec.id,f['seed'],'root-correction');self.assertTrue(accept(r['request']))
            report={'winner':'verified','candidate_count':4};on_node(report,[r]);return [r],[report]
        worker=MagicMock();worker.__enter__.return_value=lambda image:[]
        evaluations=[{'game':g,'seed':s} for g in ['a','b'] for s in [5001,5002]]
        with tempfile.TemporaryDirectory(dir=ROOT/'.tools') as temp,ExitStack() as stack:
            patches={
                'context_experiment.setup':lambda cfg:(None,{}),
                'training.distributed_context.DistributedContext':lambda *a,**k:None,
                'training.registry.get_game':lambda game,**k:SimpleNamespace(spec=SimpleNamespace(id=game)),
                'training.joint_policy.parameter_digest':lambda m:'fixed',
                'pipeline_policy.make_policy':lambda *a,**k:SimpleNamespace(model=object(),version=1110),
                'pipeline_policy.stream_update':lambda *a,**k:{'objective':'supervised CE','kl_controls_applied':False,'optimizer_steps':1},
                'grounded_experiment.evaluate':lambda *a,**k:evaluations,
                'grounded_experiment.supervised_validation':lambda *a,**k:None,
                'grounded_collection.collect_teacher_corrections':corrections,
                'branch_rollout.collect_factual':factual,
                'model_demonstrations.collect_model_demonstration':demonstration,
                'branch_experiment.persist_factual':lambda *a,**k:None,
                'branch_experiment.correction_sample':lambda *a,**k:{},
                'branch_experiment.save_checkpoint':lambda p,path,**k:path,
                'offline_ocr.prepare_input':lambda *a,**k:(Path(temp),Path(temp)),
                'offline_ocr.OCRProcess':lambda *a,**k:worker,
                'eval_inference.EvaluationPolicyView':lambda *a,**k:SimpleNamespace(samples=[],calls=[]),
                'paired_evaluation.write':lambda *a,**k:{'paired_episodes':4},
                'branch_sft_cycle.retention_rows':lambda *a,**k:[],
                'branch_sft_cycle.retention_records':lambda *a,**k:([],[]),
            }
            for name,value in patches.items():stack.enter_context(patch(name,value))
            out=Path(temp)/'results'
            with redirect_stdout(io.StringIO()):run(cfg,out)
            self.assertEqual(val_cases,[('a',3001,'observe'),('b',3101,'delegate')])
            self.assertEqual(train_cases,[('a',1001),('b',1101)])
            final=json.loads((out/'status.json').read_text())
            self.assertTrue(final['sft_executed']);self.assertFalse(final['ppo_executed'])
            plan=json.loads((out/'training-plan.json').read_text())
            self.assertEqual(plan['paired_root_rows'],2)
            self.assertEqual(plan['supervision_mode'],'verified-demonstrations-and-paired-corrections')


if __name__=='__main__':unittest.main()
