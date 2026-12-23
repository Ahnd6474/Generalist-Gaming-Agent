import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'kaggle'))
from eval_throughput import summarize
from parallel_evaluation import request_seed


class ThroughputReportTest(unittest.TestCase):
    def test_queue_latency_and_missing_scores_are_not_hidden(self):
        row={'game':'tower','seed':1,'raw_score':None,'started':False,'non_skip_steps':0,
            'fallback_steps':0,'client_call_latencies_s':[1.,3.],
            'action_audit':{'accepted_non_skip_inputs':0}}
        calls=[{'rpc_elapsed_s':.1,'queue_s':.01,'batch_size':2,'completion_tokens':10}]*2
        result=summarize({'episodes':[row],'calls':calls,'wall_s':10.,'startup_to_first_ready_s':2.,
            'concurrency':2,'decoder':'evaluation'})
        self.assertEqual(result['latency_mean_s'],2.)
        self.assertEqual(result['latency_p95_s'],3.)
        self.assertIsNone(result['scores_by_game'][0]['score'])
        self.assertEqual(result['games_per_hour'],360.)
        self.assertEqual(result['output_tokens_per_s'],2.)

    def test_request_rng_does_not_depend_on_worker_or_concurrency(self):
        values=[request_seed(712,index) for index in range(1,10)]
        self.assertEqual(len(set(values)),len(values))
        self.assertEqual(values,[request_seed(712,index) for index in range(1,10)])
        self.assertNotEqual(request_seed(712,1),request_seed(713,1))


if __name__=='__main__':unittest.main()
