"""Read-only, paired feedback-subfield sampling on real captured failures."""
import argparse,json,hashlib
from pathlib import Path
from pipeline_common import dump


def run(cfg,out):
    from context_experiment import setup
    _,environment=setup(cfg)
    from frozen_policy import FrozenPolicy
    from context_feedback import adapt,VARIANTS
    from context_interventions import request_sha
    root=Path(cfg['input']).resolve()
    manifest=json.loads((root/'policy-loss-audit-input.json').read_text())
    for name,expected in manifest['files_sha256'].items():
        path=(root/name).resolve()
        if not path.is_relative_to(root) or hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
            raise ValueError('input integrity failed: '+name)
    policy=FrozenPolicy(cfg['model'],root/'policies/policy712',712)
    device=policy.torch.cuda.get_device_name(0)
    if 'RTX PRO 6000' not in device.upper():raise ValueError('requires authorized RTX Pro 6000: '+device)
    environment.update(device=device,cuda=policy.torch.version.cuda)
    dump(out/'environment.json',environment);before=policy.digest();rows=[]
    dump(out/'plan.json',{'variants':VARIANTS,'draws_per_case_variant':cfg['feedback_probe_draws'],
        'cases':len(cfg['feedback_snapshots']),'purpose':'paired frozen inputs, not gameplay',
        'comparison_live_fix':'predeclared compact; not auto-selected from lowest skip'})
    for ci,case in enumerate(cfg['feedback_snapshots']):
        for variant in VARIANTS:
            request=adapt(case['request'],variant)
            for draw in range(cfg['feedback_probe_draws']):
                seed=1950000+ci*100+draw
                policy.torch.manual_seed(seed);policy.torch.cuda.manual_seed_all(seed)
                response=policy.complete(request)
                raw=response['choices'][0]['message']['content']
                try:choice=json.loads(raw)
                except ValueError:choice={'unparsed':raw}
                rows.append({'case_id':case['case_id'],'game':case['game'],'kind':case['kind'],
                    'variant':variant,'draw':draw,'sampling_seed':seed,'choice':choice,
                    'valid':response['choices'][0]['finish_reason']=='stop',
                    'skip':choice.get('op')=='tool' and choice.get('name')=='skip',
                    'request_sha256':request_sha(request)})
                policy.samples.clear();policy.calls.clear()
            dump(out/'feedback-probe.json',rows)
        print('CONTEXT_FEEDBACK_PROBE_CASE',ci,case['game'],case['kind'],flush=True)
    if before!=policy.digest():raise ValueError('probe changed weights')
    dump(out/'status.json',{'status':'complete','policy':712,'samples':len(rows),
        'adapter_digest':before,'weights_unchanged':True,'optimizer_created':False})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    args=p.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    try:run(json.loads(args.config.read_text()),args.out)
    except BaseException as error:
        dump(args.out/'status.json',{'status':'failed','error':repr(error),'partial_results_retained':True})
        raise
