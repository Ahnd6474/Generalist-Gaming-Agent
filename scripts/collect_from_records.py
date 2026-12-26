"""CPU-only SFT branch collection from an integrity-checked factual prefix.

No LLM inference or PPO: old responses replay verbatim; new suffixes use the
public teacher. Different browser pixels/runtime still fail strict replay.
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'kaggle'),str(ROOT)]


def run(args):
    import torch
    from context_experiment import setup
    from offline_ocr import OCRProcess
    from pipeline_common import dump
    from grounded_collection import collect_teacher_corrections
    from correction_data import deduplicate
    from collection_efficiency import digest
    out=args.out.resolve()
    if not out.is_relative_to(ROOT) or out.exists():raise ValueError('new project output required')
    if not args.cache.resolve().is_relative_to(ROOT):raise ValueError('project cache required')
    if not 0<args.max_minutes<=120:raise ValueError('bounded CPU collection time required')
    raw=args.factual.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=args.expected_sha256:raise ValueError('factual SHA mismatch')
    factual=json.loads(raw)
    if factual['seed'] in {1975001,1975002,1971004,1971104,1971204}:raise ValueError('heldout seed cannot become training data')
    if factual.get('source')!='policy':raise ValueError('policy factual required')
    cfg=json.loads(args.config.read_text());cfg=cfg.get('config',cfg)
    training_seeds={(game,seed+gi*100) for gi,game in enumerate(cfg['train_games'])
        for index,seed in enumerate(cfg['train_seeds']) if index%4!=3}
    training_seeds|={(game,cfg['ppo_train_seed']+gi*100+round_index)
        for gi,game in enumerate(cfg['train_games']) for round_index in range(cfg['branch'].get('ppo_seed_rounds',6))}
    if (factual['game'],factual['seed']) not in training_seeds:
        raise ValueError('factual game/seed is not an explicitly configured training case')
    cfg['runtime']=str(args.runtime.resolve())
    cfg['perception_manifest_sha256']=hashlib.sha256((args.ocr_bundle/'ocr-bundle.json').read_bytes()).hexdigest()
    proof=json.loads((args.runtime/'runtime-manifest.json').read_text())
    for name,expected in proof['files_sha256'].items():
        path=(args.runtime/name).resolve()
        if not path.is_relative_to(args.runtime.resolve()) or hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
            raise ValueError('runtime changed: '+name)
    setup(cfg,check_model_environment=False)
    from training.registry import get_game
    cfg.update(deadline_unix=time.time()+args.max_minutes*60,evaluation_reserve_seconds=0)
    cfg['collection_optimization']={'candidates':4,'policy_draws':0,'paired_screening':True,
        'harvest_positive_suffixes':True,'cache_dir':str(args.cache.resolve())}
    class RecordedPrefix:
        version=factual['version'];recorded_prefix_identity=digest(factual)
        def __init__(self):self.torch=torch;self.samples=[];self.calls=[]
        def complete(self,request):raise RuntimeError('recorded prefix cannot sample fresh actions')
    game=get_game(factual['game'],store=args.runtime/'data/games')
    out.mkdir(parents=True)
    with OCRProcess(args.ocr_python,args.ocr_bundle) as ocr:
        def persist(report,rows):
            dump(out/'correction-train.json',deduplicate(rows));dump(out/'last-node.json',report)
        rows,reports=collect_teacher_corrections(RecordedPrefix(),game,factual,cfg,ocr,persist)
    dump(out/'correction-train.json',deduplicate(rows));dump(out/'nodes.json',reports)
    dump(out/'status.json',{'status':'complete' if rows else 'no_verified_rows','llm_inference_calls':0,'gpu_training_started':False,
        'unique_sft_rows':len(deduplicate(rows)),'factual_sha256':args.expected_sha256,
        'rejected_nodes':sum(bool(r.get('rejected')) for r in reports),
        'invalid_suffixes':sum(not outcome.get('valid') for r in reports for outcomes in r.get('outcomes',{}).values() for outcome in outcomes)})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--factual',type=Path,required=True)
    p.add_argument('--expected-sha256',required=True);p.add_argument('--runtime',type=Path,required=True)
    p.add_argument('--config',type=Path,required=True);p.add_argument('--ocr-python',type=Path,required=True)
    p.add_argument('--ocr-bundle',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--cache',type=Path,default=ROOT/'.tools/sft-record-cache')
    p.add_argument('--max-minutes',type=float,default=10);run(p.parse_args())
