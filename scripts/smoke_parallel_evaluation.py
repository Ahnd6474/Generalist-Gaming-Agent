"""Real local browsers + scripted responses: IPC/isolation check, not model score."""
import json,os,sys,time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'kaggle'),str(ROOT)]


def main():
    import torch
    from parallel_evaluation import run_parallel
    from pipeline_common import dump
    root=ROOT/'.tools/eval-throughput-v1';root.mkdir(exist_ok=True)
    base=json.loads((ROOT/'.tools/kaggle-gga-v1/v4-output/gga-longtrain-results/before.json').read_text())['identity']['config']
    cfg={'runtime':str(ROOT/'.tools/game-pipeline-v1/runtime'),'base_config':base,
        'benchmark_seeds':[1915001],'benchmark_harness':'baseline','local_fixture_smoke':True}
    policy=SimpleNamespace(version=712,next_id=0,samples=[],calls=[],torch=torch)
    def fixture(policy,requests,seeds):
        replies=[];records=[]
        for req,seed in zip(requests,seeds):
            policy.next_id+=1;target='{"op":"tool","name":"skip","args":{}}'
            response={'_sample_id':policy.next_id,'choices':[{'message':{'content':target},'finish_reason':'stop'}],
                'usage':{'completion_tokens':len(target),'prompt_tokens':0}}
            record={'request':req,'response':response,'sample_id':policy.next_id,'policy_version':712,
                'role':'main','generated_token_ids':list(target.encode()),'behavior_logps':None,
                'latency_s':0.,'batch_size':len(requests),'evaluation_only':True,'fixture_backend':True}
            replies.append(response);records.append(record)
        return replies,records
    report=[]
    for concurrency in (1,2,4):
        out=root/f'local-fixture-{concurrency}-{time.time_ns()}';out.mkdir()
        cases=[{'game':g,'seed':1915001,'sampling_seed':2000000+i,'seconds':3,
            'condition':f'fixture_{concurrency}','label':g} for i,g in enumerate(
                ('general_memory_v1','general_tower_v2','general_pong_v1','general_maze_v1'))]
        with patch('eval_inference.complete_batch',side_effect=fixture):
            run=run_parallel(policy,cfg,cases,out,concurrency=concurrency,decoder='evaluation')
        value={'concurrency':concurrency,'completed_games':len(run['episodes']),'calls':len(run['calls']),
            'wall_s':run['wall_s'],'batch_sizes':sorted(set(c['batch_size'] for c in run['calls'])),
            'sample_ids_unique':len({c['sample_id'] for c in run['calls']})==len(run['calls']),
            'all_drivers_complete':all(r['status']=='complete' for r in run['episodes'])}
        assert value['all_drivers_complete'] and value['sample_ids_unique']
        report.append(value);dump(root/'local-browser-smoke.json',{'fixture_backend':True,
            'model_play':False,'usable_for_training':False,'runs':report})
        print('LOCAL_PARALLEL_SMOKE',json.dumps(value),flush=True)


if __name__=='__main__':main()
