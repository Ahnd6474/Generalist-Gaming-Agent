"""Local browser candidate probe and scoped fork timing; no Qwen or optimizer."""
import argparse
from collections import Counter,defaultdict
import copy
import functools
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'kaggle'),str(ROOT),str(ROOT/'.tools/official-relay-check/site')]
RUNTIME=ROOT/'.tools/ui-expansion-training-v1/game-runtime'
os.environ['GGA_HARNESS_ROOT']=str(RUNTIME/'generalist-gaming-agent')
from scripts.prepare_branch_sft_round import configuration


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--games',nargs='+',default=['general_laser_v1','general_pong_v1','asteroid_capitalist'])
    parser.add_argument('--profile',action='store_true');parser.add_argument('--profile-only',action='store_true')
    parser.add_argument('--out',type=Path);parser.add_argument('--after-start',action='store_true');args=parser.parse_args()
    import torch
    from training.registry import get_game
    from training.env import TrainingBrowser
    from gga.browser import GameBrowser
    from branch_credit import action_key
    from grounded_candidates import proposal_pool
    import grounded_candidates
    import branch_rollout
    from branch_rollout import make_training_agent,env_for,collect_factual,fork,choice,response_for
    from grounded_teacher import PublicTeacher
    from offline_ocr import OCRProcess
    from pipeline_common import dump
    out=ROOT/'.tools/branch-sft-round-v1/audit';out.mkdir(exist_ok=True)
    report_path=args.out or out/('local-frame-profile.json' if args.profile_only else 'local-probe.json')
    report_path.parent.mkdir(parents=True,exist_ok=True)
    cfg=configuration({'selected':{'trainable_sha256':'scripted'},'selection_eval_seeds':[2675001,2675002]})
    cfg.update(runtime=str(RUNTIME),deadline_unix=time.time()+1200,evaluation_reserve_seconds=0)
    counts=Counter();seconds=defaultdict(float);cache={}
    def wrap_async(cls,name,label):
        old=getattr(cls,name)
        @functools.wraps(old)
        async def wrapped(*a,**kw):
            tick=time.perf_counter()
            try:return await old(*a,**kw)
            finally:counts[label]+=1;seconds[label]+=time.perf_counter()-tick
        setattr(cls,name,wrapped)
    for cls,name,label in [(GameBrowser,'_capture','screenshot'),(GameBrowser,'read','native_read'),
                           (GameBrowser,'run_frames','frame_advance'),(GameBrowser,'_frame_eval','frame_eval_inclusive'),
                           (TrainingBrowser,'start','browser_start')]:wrap_async(cls,name,label)
    old_fp=branch_rollout.fingerprint
    def fp(*a,**kw):
        tick=time.perf_counter()
        try:return old_fp(*a,**kw)
        finally:counts['fingerprint']+=1;seconds['fingerprint']+=time.perf_counter()-tick
    branch_rollout.fingerprint=fp
    original_pool=grounded_candidates.proposal_pool
    def pool(*a,**kw):
        tick=time.perf_counter()
        try:return original_pool(*a,**kw)
        finally:counts['proposal_pool_inclusive']+=1;seconds['proposal_pool_inclusive']+=time.perf_counter()-tick
    grounded_candidates.proposal_pool=pool
    # PublicTeacher imports the callable at module import; instrument that alias too.
    import grounded_teacher
    grounded_teacher.proposal_pool=pool
    class Captured(BaseException):pass
    class Actor:
        version=1110;supports_tool_ppo=False
        def __init__(self,capture=False):self.torch=torch;self.samples=[];self.calls=[];self.next_id=0;self.capture=capture;self.request=None
        def complete(self,request):
            if self.capture:self.request=copy.deepcopy(request);raise Captured()
            self.next_id+=1;response=response_for({'op':'tool','name':'skip','args':{}},self.next_id)
            self.samples.append(SimpleNamespace(id=self.next_id,version=self.version,role=request['metadata']['agent_role'],
                inputs=None,old_logps=None,tokens=torch.tensor([],dtype=torch.long)))
            self.calls.append({'request':copy.deepcopy(request),'response':response,'sample_id':self.next_id,
                               'role':request['metadata']['agent_role']});return response
    report={'scope':'local Windows Chromium, scripted actor and CPU OCR; not running Kaggle Qwen profile','probes':[]}
    with OCRProcess(ROOT/'.tools/perception/venv/Scripts/python.exe',ROOT/'.tools/perception/bundle') as worker:
        def ocr(image):
            key=hashlib.sha256(image).hexdigest()
            if key not in cache:
                tick=time.perf_counter();cache[key]=worker(image)
                seconds['ocr_worker']+=time.perf_counter()-tick;counts['ocr_worker']+=1
                if len(cache)>256:cache.pop(next(iter(cache)))
            else:counts['ocr_cache_hits']+=1
            return copy.deepcopy(cache[key])
        for index,name in enumerate([] if args.profile_only else args.games):
            actor=Actor(capture=True);game=get_game(name,store=RUNTIME/'data/games')
            agent=make_training_agent(actor,cfg,ocr)
            with env_for(game,2781001+index*100,cfg) as env:
                result=env.reset()
                try:
                    for _ in range(8):result=env.step(agent.step(result.observation,env.tools()))
                except Captured:pass
                if actor.request is None:raise RuntimeError('no request captured')
                req=actor.request;proposals,evidence=proposal_pool(req,ocr=ocr)
                unique={action_key(p['value']):p for p in proposals}
                row={'game':name,'scope':'initial public observation, not exact live failure node',
                     'controls':game.spec.controls,'objects':dict(Counter(o.get('kind') for o in evidence['objects'])),
                     'ocr_labels':[t['text'] for t in evidence['labels']],
                     'raw_proposals':len(proposals),'distinct_proposals':len(unique),
                     'proposals':list(unique.values()),'public_schema':req['response_schema']}
                report['probes'].append(row);dump(report_path,report)
                print('BRANCH_PUBLIC_PROBE',json.dumps({k:v for k,v in row.items() if k not in ['proposals','public_schema']}),flush=True)
                if args.after_start:
                    from gga.protocol import Action
                    start=next((p['value'] for p in proposals if p['category']=='start'
                                and p['value'].get('name') in {'click','press_key'}),None)
                    if start:
                        env.charge(26);result=env.step(Action(start['name'],start['args']))
                        follow=Actor(capture=True);child=make_training_agent(follow,cfg,ocr)
                        try:
                            for _ in range(8):result=env.step(child.step(result.observation,env.tools()))
                        except Captured:pass
                        if follow.request is None:raise RuntimeError('no post-start request captured')
                        options,ev=proposal_pool(follow.request,ocr=ocr)
                        row2={'game':name,'phase':'after_start','scope':'ordinary public observation after one grounded start input',
                            'held':ev['state'].get('held'),'distinct_proposals':len({action_key(p['value']) for p in options}),
                            'proposals':options,'native_start_state_for_verification_only':result.info['reading'].get('state')}
                        report['probes'].append(row2);dump(report_path,report)
                        print('BRANCH_POST_START_PROBE',json.dumps({k:v for k,v in row2.items() if k!='proposals'}),flush=True)
        if args.profile or args.profile_only:
            local=copy.deepcopy(cfg);local['branch'].update(train_seconds=30,horizon_seconds=12)
            actor=Actor();game=get_game('general_target_v1',store=RUNTIME/'data/games')
            factual=collect_factual(actor,game,2781001,2789001,local,ocr)
            target=min(2,len(factual['calls'])-1);value=choice(factual['calls'][target]['response'])
            counts.clear();seconds.clear();outcomes=[];tick=time.perf_counter()
            for rep in range(2):
                teacher=PublicTeacher(2789501+rep,ocr,delegate=True)
                result=fork(actor,game,factual,target,value,2789501+rep,local,ocr,continuation=teacher)
                outcomes.append({k:result[k] for k in ['wall_s','replay_verified','suffix_calls','task_return','end_frame']})
            report['profile']={'wall_s':time.perf_counter()-tick,'counts':dict(counts),'seconds':dict(seconds),
                'outcomes':outcomes,'timings_are_inclusive_and_must_not_all_be_summed':True,
                'game':'general_target_v1','scripted_actor':True,'qwen_calls':0,'suffix_horizon_s':12}
            print('BRANCH_LOCAL_PROFILE',json.dumps(report['profile']),flush=True)
    dump(report_path,report)


if __name__=='__main__':main()
