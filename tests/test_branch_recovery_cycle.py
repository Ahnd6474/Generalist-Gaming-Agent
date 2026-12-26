"""Exercise collection/gate interruption through SFT with no browser or GPU."""
from contextlib import ExitStack,redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch,MagicMock

ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'kaggle'),str(ROOT)]


class CycleIntegrationTests(unittest.TestCase):
    def test_completed_labels_survive_gate_interrupt_and_reach_sft(self):
        from scripts.prepare_branch_sft_round import configuration
        from branch_sft_cycle import run
        from correction_data import correction_row
        from tests.test_branch_credit import request
        cfg=configuration({'selected':{'trainable_sha256':'frozen'},'selection_eval_seeds':[2675001,2675002]})
        cfg.update(train_games=['a','b'],eval_games=['a','b'],branch_train_seeds=[1001],
            branch_validation_seeds=[3001],eval_seeds=[5001,5002],input_root='unused',runtime='unused',
            initial_checkpoint='unused',perception_manifest_sha256='unused',retention_data='unused',
            deadline_unix=time.time()+20000)
        limits={'min_rows':2,'min_root_corrections':2,'min_rows_per_game':1,
                'min_seeds_per_game':1,'min_subagent_rows':0,'min_games':2}
        cfg['dataset']['train_gate']=dict(limits);cfg['dataset']['validation_gate']=dict(limits)
        cases=[]
        def factual(view,game,seed,*args):
            cases.append((game.spec.id,seed))
            return {'calls':[],'version':1110,'game':game.spec.id,'seed':seed}
        def collect(view,game,trajectory,local,ocr,on_node,accept):
            req=request();req['metadata']={'agent_role':'main'}
            state=json.loads(req['messages'][0]['content'][0]['text'])
            state['memory']={'identity':str((game.spec.id,trajectory['seed']))}
            req['messages'][0]['content'][0]['text']=json.dumps(state)
            self.assertTrue(accept(req))
            row=correction_row(req,{'op':'tool','name':'click','args':{'x':15,'y':15}},game.spec.id,
                trajectory['seed'],kind='root-correction',evidence={'prefix_verified':True,'paired_gains':[.1,.2]})
            report={'winner':'verified','candidate_count':4}
            on_node(report,[row])
            return [row],[report]
        policy=SimpleNamespace(model=object(),version=1110)
        worker=MagicMock();worker.__enter__.return_value=lambda image:[]
        evaluations=[{'game':g,'seed':seed} for g in ['a','b'] for seed in [5001,5002]]
        with tempfile.TemporaryDirectory(dir=ROOT/'.tools') as temp,ExitStack() as stack:
            replacements={
                'context_experiment.setup':lambda cfg:(None,{}),
                'training.distributed_context.DistributedContext':lambda *a,**k:None,
                'training.registry.get_game':lambda game,**k:SimpleNamespace(spec=SimpleNamespace(id=game)),
                'training.joint_policy.parameter_digest':lambda model:'frozen',
                'pipeline_policy.make_policy':lambda *a,**k:policy,
                'pipeline_policy.stream_update':lambda *a,**k:{'objective':'supervised CE','kl_controls_applied':False,'optimizer_steps':1},
                'grounded_experiment.evaluate':lambda *a,**k:evaluations,
                'grounded_experiment.supervised_validation':lambda *a,**k:None,
                'grounded_collection.collect_teacher_corrections':collect,
                'branch_rollout.collect_factual':factual,
                'branch_experiment.correction_sample':lambda policy,row:{'sample':None},
                'branch_experiment.save_checkpoint':lambda policy,path,**k:path,
                'offline_ocr.prepare_input':lambda *a,**k:(Path(temp),Path(temp)),
                'offline_ocr.OCRProcess':lambda *a,**k:worker,
                'eval_inference.EvaluationPolicyView':lambda *a,**k:SimpleNamespace(samples=[],calls=[]),
                'paired_evaluation.write':lambda *a,**k:{'paired_episodes':4},
                'branch_sft_cycle.retention_rows':lambda *a,**k:[],
                'branch_sft_cycle.retention_records':lambda *a,**k:([],[]),
            }
            for name,value in replacements.items():stack.enter_context(patch(name,value))
            out=Path(temp)/'results'
            with redirect_stdout(io.StringIO()):run(cfg,out)
            final=json.loads((out/'status.json').read_text())
            self.assertTrue(final['sft_executed']);self.assertTrue(final['sft_training_complete'])
            self.assertEqual(final['sft_optimizer_steps'],2)
            self.assertEqual(cases,[('a',1001),('b',1101),('a',3001),('b',3101)])
            self.assertEqual(len(json.loads((out/'correction-train.json').read_text())),2)
            self.assertEqual(len(json.loads((out/'correction-validation.json').read_text())),2)
            collected=json.loads((out/'collection-summary.json').read_text())
            self.assertEqual(collected[-1]['stop_reason'],'validation gate satisfied; stop extra collection')


if __name__=='__main__':unittest.main()
