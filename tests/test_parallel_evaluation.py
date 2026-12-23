import json,multiprocessing as mp,sys,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'kaggle'))
from parallel_evaluation import RemoteEvaluationPolicy,run_parallel


def rpc_worker(connection,cfg,cases,out):
    from tests.test_eval_inference import request
    try:
        policy=RemoteEvaluationPolicy(connection,712,cases[0]['seed'])
        connection.send({'op':'ready'});cfg['barrier'].wait(timeout=45)
        for _ in range(2):
            response=policy.complete(request())
            assert json.loads(response['choices'][0]['message']['content'])['name']=='skip'
        connection.send({'op':'episode','metrics':{'game':cases[0]['game'],'seed':cases[0]['seed'],
            'condition':'fixture','raw_score':None,'started':False,'model_calls':len(policy.samples),
            'latency_mean_s':sum(policy.client_latencies)/len(policy.client_latencies),
            'client_call_latencies_s':policy.client_latencies}})
        connection.send({'op':'done'})
    except BaseException as error:connection.send({'op':'error','error':repr(error),'traceback':'fixture RPC failed'})
    finally:connection.close()


class ParallelEvaluationTest(unittest.TestCase):
    def test_spawn_workers_batch_and_route_replies_and_control_packets(self):
        from tests.test_eval_inference import toy_policy
        cfg={'barrier':mp.get_context('spawn').Barrier(4)}
        cases=[{'game':f'fixture-{i}','seed':i+1} for i in range(4)]
        with tempfile.TemporaryDirectory(dir=ROOT/'.tools') as folder:
            with patch('parallel_evaluation.environment_worker',rpc_worker):
                run=run_parallel(toy_policy(),cfg,cases,Path(folder),concurrency=4,decoder='evaluation')
        self.assertEqual(len(run['episodes']),4);self.assertEqual(len(run['calls']),8)
        self.assertEqual(len({c['sample_id'] for c in run['calls']}),8)
        self.assertGreaterEqual(max(c['batch_size'] for c in run['calls']),2)
        self.assertTrue(all(c['evaluation_only'] for c in run['calls']))
        self.assertEqual(sum(len(e['client_call_latencies_s']) for e in run['episodes']),8)


if __name__=='__main__':unittest.main()
