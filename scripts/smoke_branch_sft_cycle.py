"""Real local browser fork/label smoke with a scripted actor, no Qwen training."""
import json
import argparse
import hashlib
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'kaggle'),str(ROOT),str(ROOT/'.tools/official-relay-check/site')]
os.environ['GGA_HARNESS_ROOT']=str(ROOT/'.tools/ui-expansion-training-v1/game-runtime/generalist-gaming-agent')
from scripts.prepare_branch_sft_round import configuration


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path)
    parser.add_argument('--clock-rate',type=int,choices=[1,3],default=1)
    parser.add_argument('--factual-clock-rate',type=int,choices=[1,3])
    parser.add_argument('--continuation',choices=['public-teacher','policy'],default='public-teacher');args=parser.parse_args()
    source_names=['grounded_candidates.py','grounded_collection.py','branch_rollout.py','branch_sft_cycle.py',
                  'training_clock.py','branch_timing.py','branch_reuse.py','clock_validation.py',
                  'policy_continuation.py','collection_efficiency.py']
    tested_sha={name:hashlib.sha256((ROOT/'kaggle'/name).read_bytes()).hexdigest() for name in source_names}
    import torch
    from training.registry import get_game
    from grounded_collection import collect_teacher_corrections
    from branch_rollout import collect_factual,response_for
    from offline_ocr import OCRProcess
    from pipeline_common import dump
    class Actor:
        version=1110;supports_tool_ppo=False
        def __init__(self):self.torch=torch;self.samples=[];self.calls=[];self.next_id=0
        def complete(self,request):
            self.next_id+=1;response=response_for({'op':'tool','name':'skip','args':{}},self.next_id)
            sample=SimpleNamespace(id=self.next_id,version=self.version,role=request['metadata']['agent_role'],
                inputs=None,old_logps=None,tokens=torch.tensor([],dtype=torch.long))
            self.samples.append(sample);self.calls.append({'request':request,'response':response,
                'sample_id':sample.id,'role':sample.role});return response
    cfg=configuration({'selected':{'trainable_sha256':'scripted'},'selection_eval_seeds':[2675001,2675002]})
    cfg.update(runtime=str(ROOT/'.tools/ui-expansion-training-v1/game-runtime'),deadline_unix=time.time()+900,
               evaluation_reserve_seconds=0)
    cfg['branch'].update(train_seconds=30,horizon_seconds=12,nodes_per_episode=1)
    cfg['collection_optimization'].update(candidates=4,cache_dir=None,continuation=args.continuation)
    cfg['collection_optimization'].update(training_clock_rate=args.clock_rate,
        fast_clock_verified_games=['general_target_v1'])
    out=args.out or ROOT/'.tools/branch-sft-round-v1/local-browser-smoke'
    actor=Actor();game=get_game('general_target_v1',store=Path(cfg['runtime'])/'data/games')
    with OCRProcess(ROOT/'.tools/perception/venv/Scripts/python.exe',ROOT/'.tools/perception/bundle') as ocr:
        import copy
        factual_cfg=copy.deepcopy(cfg)
        factual_cfg['collection_optimization']['training_clock_rate']=args.factual_clock_rate or args.clock_rate
        factual=collect_factual(actor,game,2781001,2789001,factual_cfg,ocr)
        if args.continuation=='policy':
            # Exercise the production policy-continuation wrapper and browser,
            # replacing only the neural decoder with a scripted view. This is
            # not a Qwen inference/performance claim.
            from unittest.mock import patch
            with patch('eval_inference.EvaluationPolicyView',side_effect=lambda parent,seed:Actor()):
                rows,reports=collect_teacher_corrections(actor,game,factual,cfg,ocr)
        else:rows,reports=collect_teacher_corrections(actor,game,factual,cfg,ocr)
    roots=[r for r in rows if r['supervision_kind']=='root-correction']
    result={'scope':'scripted actor, actual Chromium and OCR; no Qwen or SFT optimizer',
        'game':game.spec.id,'seed':factual['seed'],'factual_calls':len(factual['calls']),'training_clock_rate':args.clock_rate,
        'factual_training_clock_rate':args.factual_clock_rate or args.clock_rate,
        'continuation_source':args.continuation,'neural_decoder':'scripted replacement; no Qwen',
        'candidate_counts':[r.get('candidate_count') for r in reports],
        'root_corrections':len(roots),'rows':len(rows),'reports':reports,
        'code_sha256':tested_sha}
    if any(hashlib.sha256((ROOT/'kaggle'/name).read_bytes()).hexdigest()!=expected for name,expected in tested_sha.items()):
        raise RuntimeError('source changed during actual-browser smoke; rerun after edits')
    dump(out/'result.json',result)
    print(json.dumps({k:v for k,v in result.items() if k!='reports'}),flush=True)
    if not roots:raise RuntimeError('smoke did not produce a verified root correction; inspect report')


if __name__=='__main__':main()
