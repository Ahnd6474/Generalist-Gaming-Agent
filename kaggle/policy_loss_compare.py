"""Read-only, paired multimodal loss and actual skip-sampling comparisons."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

from sft_loss import encode_fields, merge_stats, summarize, terms


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix+'.partial')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    temp.replace(path)


def summarize_policy(cases, draws):
    fields = summarize([c['fields'] for c in cases])
    games = {}
    for game in sorted({c['game'] for c in cases}):
        subset = [c for c in cases if c['game']==game]
        sampled = [s for s in draws if s['game']==game]
        games[game] = {'cases':len(subset), 'fields':summarize([c['fields'] for c in subset]),
            'sampling':sample_summary(sampled)}
    return {'cases':len(cases), 'teacher_json_ce':sum(c['ce'] for c in cases)/len(cases),
        'fields':fields, 'sampling':sample_summary(draws), 'games':games,
        'roles':{role:summarize([c['fields'] for c in cases if c['role']==role])
            for role in sorted({c['role'] for c in cases})}}


def sample_summary(draws):
    valid = sum(d.get('valid',False) for d in draws)
    skip = sum(d.get('skip',False) for d in draws)
    # Empirical probability on these frozen inputs, not a teacher-forced answer likelihood.
    cases = {}
    for d in draws:
        cases.setdefault(d['case_id'], []).append(d)
    return {'draws':len(draws), 'valid':valid, 'invalid':len(draws)-valid, 'skip':skip,
        'skip_rate_all':skip/len(draws) if draws else None,
        'skip_rate_valid':skip/valid if valid else None,
        'scene_macro_skip_rate':sum(sum(x.get('skip',False) for x in group)/len(group)
            for group in cases.values())/len(cases) if cases else None,
        'definition':'independent first-operation samples at temperature0.6, top_k0, top_p1, original192-token schema decoder'}


def configure_runtime(cfg):
    runtime=Path(cfg['runtime']).resolve()
    if not (runtime/'training/joint_policy.py').is_file():
        raise FileNotFoundError('diagnostic runtime is missing training/joint_policy.py')
    sys.path[:0]=[str(runtime),str(runtime/'generalist-gaming-agent')]
    os.environ['GGA_HARNESS_ROOT']=str(runtime/'generalist-gaming-agent')
    import training.joint_policy
    if Path(training.joint_policy.__file__).resolve()!=runtime/'training/joint_policy.py':
        raise ValueError('diagnostic imported a different training runtime')
    return {'runtime':str(runtime),'training_module':training.joint_policy.__file__}


def run(cfg, output):
    configure_runtime(cfg)
    import torch
    from peft import PeftModel, get_peft_model_state_dict
    from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig, BatchEncoding
    from training.joint_policy import JointQwenPolicy, Sample
    from agent_runtime import supervised_rows
    from train_multigame import encode_rows
    from structured_actions import complete

    started=time.monotonic()
    from importlib.metadata import version as package_version
    environment={name:package_version(name) for name in ['torch','transformers','peft','bitsandbytes']}
    if environment['transformers']!='5.24.0' or environment['peft']!='0.22.0':
        raise ValueError('diagnostic environment differs from original training: '+str(environment))
    dump(output/'environment.json',environment)
    print('LOSS_AUDIT_ENVIRONMENT',environment,flush=True)
    root=Path(cfg['input'])
    manifest=json.loads((root/'policy-loss-audit-input.json').read_text())
    for name, expected in manifest['files_sha256'].items():
        path=(root/name).resolve()
        if not path.is_relative_to(root.resolve()) or hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
            raise ValueError('audit input missing/corrupt: '+name)
    if set(manifest['policy_versions'])!={258,712,713}:
        raise ValueError('actual three checkpoints required')
    raw=[json.loads(s) for s in (root/'validation/validation.jsonl').read_text().splitlines()]
    if any(r['split']!='validation' for r in raw):
        raise ValueError('fixed diagnostic requires validation-only examples')
    rejected=[]
    rows=supervised_rows(raw,rejected=rejected,root=root/'validation',structured=True)
    dump(output/'rejected.json',rejected)
    if rejected:
        raise ValueError('frozen validation has unavailable labels')
    processor=AutoProcessor.from_pretrained(cfg['model'],local_files_only=True,max_pixels=65536,min_pixels=3136)
    encoded=encode_rows(rows,root/'validation',processor,{'close_thinking':True,
        'max_response_tokens':512,'max_sequence_length':8192})
    field_labels=[]
    for row, (inputs,tokens,role) in zip(rows,encoded):
        ids, labels=encode_fields(processor.tokenizer,row['target'])
        if ids!=tokens.tolist():raise ValueError('field/teacher token mismatch')
        field_labels.append(labels)
    dump(output/'validation-coverage.json',{'rows':len(rows),'manifest_sha256':hashlib.sha256((root/'policy-loss-audit-input.json').read_bytes()).hexdigest(),
        'policies':manifest['policy_versions'],'sampled_scenes':sum(bool(r.get('sample_draws')) for r in rows),
        'holdout':manifest['validation_scope'], 'field_definition':'JSON leaf values by tokenizer offset; boundary-straddling tokens assigned to overlapping value; remaining syntax/EOS separate'})
    print('FIXED_VALIDATION_READY',len(rows),'scenes',sum(bool(r.get('sample_draws')) for r in rows),flush=True)
    base=AutoModelForImageTextToText.from_pretrained(cfg['model'],local_files_only=True,dtype=torch.bfloat16,
        device_map={'':'cuda:0'},attn_implementation='sdpa',use_kernels=False,
        quantization_config=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',
            bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.bfloat16))
    model=PeftModel.from_pretrained(base,root/'policies/policy258/adapter',adapter_name='policy258',
        is_trainable=False,local_files_only=True)
    for version in (712,713):
        model.load_adapter(root/f'policies/policy{version}/adapter',adapter_name=f'policy{version}',
            is_trainable=False,local_files_only=True)
    for module in model.modules():
        if isinstance(module,torch.nn.Dropout):module.p=0.

    class Policy:
        temperature=.6
        next_id=0
        def __init__(self):
            self.model=model
            self.processor=processor
            self.torch=torch
            self.samples=[]
            self.calls=[]
        def encode(self, request):
            # Reuse the exact fixed teacher prompt/pixels; close_thinking is idempotent.
            return BatchEncoding({k:v.clone() for k,v in request['_prepared_inputs'].items()})
        def complete(self,request):return complete(self,request)
    p=Policy()

    def digest(version):
        h=hashlib.sha256()
        for name, tensor in sorted(get_peft_model_state_dict(model,adapter_name=f'policy{version}').items()):
            h.update(name.encode());h.update(tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
        return h.hexdigest()
    before={v:digest(v) for v in (258,712,713)}
    summaries={}
    for version in (258,712,713):
        model.set_adapter(f'policy{version}')
        for parameter in model.parameters():parameter.requires_grad_(False)
        model.eval()
        p.version=version
        cases, draws=[],[]
        for index,(row,(inputs,tokens,role),labels) in enumerate(zip(rows,encoded,field_labels)):
            if time.monotonic()-started>cfg.get('max_seconds',7200):raise TimeoutError('loss audit time limit')
            sample=Sample(index,version,role,inputs,tokens,None)
            with torch.inference_mode():
                logd=JointQwenPolicy.log_distribution(p,sample,training=False)
                # Exact same temperature-one full-vocabulary CE used by SFT.
                logd=(logd*p.temperature).log_softmax(-1)
                logps=logd.gather(-1,tokens.to(logd.device)[:,None]).squeeze(-1)
                objective, stats=terms(logps,labels)
                ce=float(objective)
                del logd,logps,objective
            cases.append({'case_id':row['id'],'game':row['game'],'role':role,'panel':row['panel'],
                'target':row['target'],'tokens':tokens.numel(),'ce':ce,'fields':stats})
            for draw in range(row.get('sample_draws',0)):
                seed=1899000+index*100+draw
                torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
                request={'messages':row['messages'],'metadata':{'agent_role':role},'max_tokens':192,
                    'response_schema':row['response_schema'],'_prepared_inputs':inputs}
                result={'case_id':row['id'],'game':row['game'],'draw':draw,'seed':seed}
                try:
                    reply=p.complete(request)
                    text=reply['choices'][0]['message']['content']
                    value=json.loads(text)
                    valid=reply['choices'][0]['finish_reason']=='stop'
                    result.update(valid=valid,skip=valid and value.get('op')=='tool' and value.get('name')=='skip',
                        response=value,finish_reason=reply['choices'][0]['finish_reason'])
                except (ValueError,RuntimeError) as error:
                    result.update(valid=False,skip=False,error=str(error))
                    if isinstance(error,torch.OutOfMemoryError):raise
                finally:
                    p.calls.clear();p.samples.clear()
                draws.append(result)
            if (index+1)%8==0 or index+1==len(rows):
                dump(output/f'policy{version}-cases.json',cases)
                dump(output/f'policy{version}-draws.json',draws)
                print('LOSS_AUDIT_PROGRESS',version,index+1,'/',len(rows),'draws',len(draws),flush=True)
        summaries[str(version)]=summarize_policy(cases,draws)
        dump(output/f'policy{version}-summary.json',summaries[str(version)])
        print('POLICY_LOSS_RESULT',version,json.dumps({'json_ce':summaries[str(version)]['teacher_json_ce'],
            'fields':{k:v['example_ce'] for k,v in summaries[str(version)]['fields'].items()},
            'sampling':summaries[str(version)]['sampling']}),flush=True)
    after={v:digest(v) for v in (258,712,713)}
    if before!=after:raise ValueError('read-only audit changed adapter tensors')
    result={'status':'complete','policies':summaries,'adapter_tensors_unchanged':True,
        'adapter_digests':before,'optimizer_created':False,'training_performed':False,
        'elapsed_s':time.monotonic()-started,'official_kaggle_score':False,
        'scope':manifest['validation_scope'],'probability_method':'paired independent actual schema-constrained first-operation sampling; finite-sample frequency, not exact model probability'}
    dump(output/'comparison.json',result)
    dump(output/'status.json',{'status':'complete','policies':[258,712,713],'optimizer_created':False})
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--check-only',action='store_true')
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    try:
        config=json.loads(args.config.read_text())
        if args.check_only:
            print(json.dumps(configure_runtime(config),indent=2))
        else:run(config,args.out)
    except BaseException as error:
        dump(args.out/'status.json',{'status':'failed','error':repr(error),'partial_results_retained':True})
        raise
