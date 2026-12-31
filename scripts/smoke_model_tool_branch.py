"""Actual local Chromium tool-chain plumbing; scripted decoder, NOT Qwen skill."""
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'kaggle'),str(ROOT),str(ROOT/'.tools/official-relay-check/site')]
os.environ['GGA_HARNESS_ROOT']=str(ROOT/'.tools/ui-expansion-training-v1/game-runtime/generalist-gaming-agent')


def main():
    import torch
    from scripts.prepare_branch_sft_round import configuration
    from branch_rollout import collect_factual,fork,response_for
    from policy_continuation import PolicyContinuation
    from grounded_candidates import proposal_pool
    from agent_runtime import payloads
    from offline_ocr import OCRProcess
    from training.registry import get_game
    from structured_actions import validate_target
    from tool_curriculum import chain_evidence
    from pipeline_common import dump
    out=ROOT/'.tools/model-tool-branch-v1/local-game-smoke';out.mkdir(parents=True,exist_ok=True)
    cfg=configuration({'selected':{'trainable_sha256':'scripted'},'selection_eval_seeds':[2675001,2675002]})
    cfg.update(runtime=str(ROOT/'.tools/ui-expansion-training-v1/game-runtime'),deadline_unix=time.time()+600,
               evaluation_reserve_seconds=0,collection_deadline_unix=time.time()+600)
    cfg['branch'].update(train_seconds=30,horizon_seconds=22,nodes_per_episode=1)
    cfg['collection_optimization'].update(training_clock_rate=1,cache_dir=None,continuation='policy',tool_curriculum=True)
    class Actor:
        version=1110;supports_tool_ppo=False
        def __init__(self):self.torch=torch;self.samples=[];self.calls=[];self.next_id=0
        def emit(self,request,value):
            validate_target(value,request['response_schema'])
            self.next_id+=1;r=response_for(value,self.next_id)
            self.samples.append(SimpleNamespace(id=self.next_id,version=1110,role=request['metadata']['agent_role'],tokens=torch.tensor([],dtype=torch.long)))
            self.calls.append({'request':copy.deepcopy(request),'response':r,'sample_id':self.next_id,'sampling_seed':1})
            return r
        def complete(self,request):return self.emit(request,{'op':'tool','name':'skip','args':{}})
    actor=Actor();game=get_game('general_target_v1',store=Path(cfg['runtime'])/'data/games')
    with OCRProcess(ROOT/'.tools/perception/venv/Scripts/python.exe',ROOT/'.tools/perception/bundle') as ocr:
        class Decoder(Actor):
            def complete(self,request):
                names={n for b in request['response_schema']['oneOf'] for n in b.get('properties',{}).get('name',{}).get('enum',[])}
                state,_,_=payloads(request['messages'])
                if not names and any('call' in b.get('properties',{}).get('op',{}).get('enum',[]) for b in request['response_schema']['oneOf']):
                    value={'op':'call','agent':'skill','task':'Observe, probe one useful input, verify, note and act, then return.','context':{}}
                elif names and names<={'scene_snapshot','find_ui','track_objects','vision','crop'}:
                    value={'op':'tool','name':'scene_snapshot','args':{'name':'before-demo'}}
                elif names=={'run_skill'}:
                    proposals,_=proposal_pool(request_for_inputs(request),ocr=ocr)
                    selected=next(p['value'] for p in proposals if p['value'].get('name') in {'click','press_key'})
                    value={'op':'tool','name':'run_skill','args':{'mode':'probe','prediction':'The visible screen may change after this input.',
                        'actions':[{'tool':selected['name'],'params':selected['args']}],'goal':{'kind':'image_change'},'duration_ms':1000}}
                elif names=={'verify_transition'}:
                    exp=state['interaction_state']['recent_experiments'][-1]['experiment_id']
                    value={'op':'tool','name':'verify_transition','args':{'snapshot_id':exp,'kind':'image_change'}}
                elif names and names<={'notes','remember_skill'}:
                    value={'op':'tool','name':'notes','args':{'key':'test','value':'An input was tested. Pixel change alone cannot verify task success; use the current screen.'}}
                else:
                    proposals,_=proposal_pool(request,ocr=ocr)
                    options=[p['value'] for p in proposals if p['value'].get('name') in {'click','press_key'}]
                    value=options[0] if options else {'op':'tool','name':'skip','args':{}}
                return self.emit(request,value)
        # Probe's actions use the unmodified public input schemas, not a guessed
        # geometry. Save them before collector-only schema filtering.
        original=None
        def request_for_inputs(request):
            value=copy.deepcopy(request);value['response_schema']=original['response_schema'];return value
        factual=collect_factual(actor,game,2781001,2789001,cfg,ocr)
        original=factual['calls'][0]['request']
        # Regression: the new collector budget differs from the saved prefix.
        # Every original observation/request must still reconstruct exactly.
        cfg['branch']['train_seconds']=50
        with patch('eval_inference.EvaluationPolicyView',side_effect=lambda parent,seed:Decoder()):
            suffix=PolicyContinuation(actor,123);suffix.enable_curriculum()
            outcome=fork(actor,game,factual,0,{'op':'tool','name':'scene_snapshot','args':{'name':'before-test'}},123,cfg,ocr,continuation=suffix)
        chains=chain_evidence(outcome['actions'])
        from model_demonstrations import collect_model_demonstration
        cfg['validation_demonstration_seconds']=20
        demo_reports=[]
        for phase in ['observe','delegate']:
            with patch('eval_inference.EvaluationPolicyView',side_effect=lambda parent,seed:Decoder()):
                rows,demo,report=collect_model_demonstration(actor,game,2783001,cfg,ocr,initial_phase=phase)
            roles={r['role'] for r in rows};demo_reports.append({**report,'roles':sorted(roles)})
            if not rows or not report['tool_chains']:raise RuntimeError('No positive complete validation demonstration: '+str(report))
            if phase=='delegate' and 'skill' not in roles:raise RuntimeError('Sub-agent demonstration did not execute')
        result={'scope':'scripted decoder and actual local Chromium/OCR; no Qwen, SFT or performance comparison',
                'replay_verified':outcome['replay_verified'],'chains':chains,'task_return':outcome['task_return'],
                'validation_demonstrations':demo_reports,
                'continuation_records':len(suffix.records),'outcome':outcome,
                'code_sha256':{n:hashlib.sha256((ROOT/'kaggle'/n).read_bytes()).hexdigest() for n in
                    ['model_candidates.py','tool_curriculum.py','policy_continuation.py','branch_rollout.py','grounded_collection.py','model_demonstrations.py']}}
        dump(out/'result.json',result)
        print('MODEL_TOOL_BROWSER_SMOKE',json.dumps({k:v for k,v in result.items() if k not in {'outcome','code_sha256'}}),flush=True)
        if not outcome['replay_verified'] or not chains:raise RuntimeError('No complete acknowledged tool chain; inspect saved trace')


if __name__=='__main__':main()
