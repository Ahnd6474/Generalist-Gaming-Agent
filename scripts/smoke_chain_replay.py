"""Actual local browser replay with a scripted decoder; never training data."""
import copy,json,time,os
from pathlib import Path
from types import SimpleNamespace
from human_play.paths import ROOT,configure_runtime
configure_runtime()


def main():
    import torch
    from context_experiment import setup
    from branch_rollout import collect_factual,fork,response_for,choice,ReplayMismatch
    from structured_actions import validate_target
    from agent_runtime import payloads
    from training.registry import get_game
    cfg=json.loads((ROOT/'.tools/balanced-chain-sft-v1/startup-config.json').read_text());setup(cfg,check_model_environment=False)
    cfg['branch']={**cfg['chain_branch'],'train_seconds':5,'call_frames':4,'horizon_seconds':2}
    cfg['branch'].update(settle_rendering=True,initial_settle_frames=4)
    cfg['collection_deadline_unix']=time.time()+240
    cfg.pop('reward_repair',None)
    class Actor:
        version=1;supports_tool_ppo=False
        def __init__(self):self.torch=torch;self.samples=[];self.calls=[];self.next_id=0
        def complete(self,request):
            state,_,_=payloads(request['messages']);role=request['metadata']['agent_role']
            if role!='main':value={'op':'return','result':{'summary':'Test only: click a fixed point.','action':{'op':'tool','name':'click','args':{'x':1,'y':1}}}}
            elif not state.get('returned_results') and 'coach' in state.get('allowed_callees',[]):value={'op':'call','agent':'coach','task':'Test protocol only','context':{}}
            else:value={'op':'tool','name':'click','args':{'x':1,'y':1}}
            validate_target(value,request['response_schema']);self.next_id+=1;response=response_for(value,self.next_id)
            self.samples.append(SimpleNamespace(id=self.next_id,version=1,role=role,tokens=torch.tensor([1])))
            self.calls.append({'request':copy.deepcopy(request),'response':response,'sample_id':self.next_id,'role':role});return response
    results=[]
    from learned_pointer_tool import install as point_install
    from observation_recall import install as recall_install
    point_install(Actor());recall_install()
    for name in ['general_memory_v1','general_target_v1','general_tower_v2']:
        actor=Actor();game=get_game(name,store=Path(cfg['runtime'])/'data/games')
        os.environ['GGA_REPLAY_DEBUG']=str(ROOT/'.tools/balanced-chain-sft-v1/replay-debug'/name)
        factual=collect_factual(actor,game,2,3,cfg,None)
        index=min(2,len(factual['calls'])-1)
        try:
            outcome=fork(actor,game,factual,index,choice(factual['calls'][index]['response']),4,cfg,None,continuation=actor)
            results.append({'game':name,'calls':len(factual['calls']),'target':index,'replay_verified':outcome['replay_verified']})
        except ReplayMismatch as error:results.append({'game':name,'replay_verified':False,'error':str(error)})
    from pipeline_common import dump
    dump(ROOT/'.tools/balanced-chain-sft-v1/browser-replay-check.json',{'scope':'scripted CPU browser/stack replay only; no Qwen labels or performance claim','results':results})
    print(json.dumps(results),flush=True)
    if not all(r['replay_verified'] for r in results):raise SystemExit(1)


if __name__=='__main__':main()
