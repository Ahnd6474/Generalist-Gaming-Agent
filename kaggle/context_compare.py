"""Matched, read-only live gameplay comparison after context diagnosis.

This worker is prepared locally, not automatically submitted. The caller must
explicitly choose fix_features after examining the ablation evidence.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from pipeline_common import dump,episode_metrics


def comparison_plan(cfg):
    features=cfg['fix_features']
    if set(features)!={'memory','results','feedback'} or any(type(v) is not bool for v in features.values()):
        raise ValueError('explicit memory/results/feedback booleans required')
    if not any(features.values()):raise ValueError('no fix selected')
    if cfg.get('fix_kind','scoped_context') not in {'scoped_context','compact_feedback'}:
        raise ValueError('unknown comparison fix')
    games=cfg['comparison_games'];seeds=cfg['comparison_seeds']
    if not games or len(games)!=len(set(games)) or not seeds or len(seeds)!=len(set(seeds)):
        raise ValueError('games and seeds must be nonempty and unique')
    if set(seeds)&set(cfg.get('diagnostic_seeds',[])):
        raise ValueError('comparison requires fresh seeds')
    base=cfg['base_config'];plan=[]
    for gi,game in enumerate(games):
        if game not in base['eval_games']:raise ValueError('unknown evaluation game: '+game)
        for si,seed in enumerate(seeds):
            order=['baseline','freshness'] if (gi+si)%2==0 else ['freshness','baseline']
            for condition in order:
                plan.append({'game':game,'seed':seed,'condition':condition,
                    'sampling_seed':cfg['comparison_sampling_seed']+gi*len(seeds)+si,
                    'seconds':base['eval_seconds_by_game'].get(game,base['eval_seconds'])})
    return plan


def matched_results(rows):
    pairs={}
    for row in rows:
        key=(row['game'],row['seed']);group=pairs.setdefault(key,{})
        condition=row['condition']
        if condition in group:raise ValueError('duplicate comparison arm')
        group[condition]=row
    output=[]
    for (game,seed),group in sorted(pairs.items()):
        if set(group)!={'baseline','freshness'}:continue
        old,new=group['baseline'],group['freshness']
        if any(old[k]!=new[k] for k in ('policy_version','sampling_seed','seconds')):
            raise ValueError('unmatched evaluation conditions')
        pair={'game':game,'seed':seed,'baseline':old,'freshness':new,'delta':{}}
        for field in ('raw_score','normalized_score','non_skip_steps','latency_mean_s','latency_p95_s'):
            a,b=old.get(field),new.get(field)
            pair['delta'][field]=b-a if isinstance(a,(int,float)) and isinstance(b,(int,float)) else None
        pair['delta']['started']=int(new['started'])-int(old['started'])
        output.append(pair)
    return output


def run(cfg,out):
    plan=comparison_plan(cfg)
    # Shared original runtime/model setup; the queued diagnostic source stays frozen.
    from context_experiment import setup
    rollout,environment=setup(cfg)
    from frozen_policy import FrozenPolicy
    from context_freshness import scoped_agent_class
    from agent_runtime import install_classes
    from game_pipeline import objective_score
    from ppo_preflight import request_from_row
    input_root=Path(cfg['input']).resolve()
    manifest=json.loads((input_root/'policy-loss-audit-input.json').read_text())
    for name,expected in manifest['files_sha256'].items():
        path=(input_root/name).resolve()
        if not path.is_relative_to(input_root) or hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
            raise ValueError('input integrity failed: '+name)
    policy=FrozenPolicy(cfg['model'],input_root/'policies/policy712',712)
    device=policy.torch.cuda.get_device_name(0)
    if 'RTX PRO 6000' not in device.upper():raise ValueError('requires authorized RTX Pro 6000: '+device)
    environment.update(device=device,cuda=policy.torch.version.cuda,policy_version=712)
    before=policy.digest()
    warm_row=json.loads((input_root/'validation/validation.jsonl').open().readline())
    policy.complete(request_from_row(warm_row,input_root/'validation'))
    policy.samples.clear();policy.calls.clear();policy.next_id=0
    baseline=install_classes()[0]
    if cfg.get('fix_kind')=='compact_feedback':
        from context_feedback import compact_agent_class
        candidate=compact_agent_class()
    else:candidate=scoped_agent_class(cfg['fix_features'])
    dump(out/'environment.json',environment)
    dump(out/'plan.json',{'cases':plan,'fix_features':cfg['fix_features'],'fix_kind':cfg.get('fix_kind','scoped_context'),
        'mode':'realtime-unpaused-execution-aligned','policy':712,'training':False,
        'diagnosis_evidence':cfg.get('diagnosis_evidence'),
        'note':'same seeds/time budgets per pair; paired games, not official Kaggle score'})
    results=[];base=cfg['base_config']
    for case in plan:
        game,seed,condition=(case[k] for k in ('game','seed','condition'))
        rollout.MotorDelegatingAgent=baseline if condition=='baseline' else candidate
        label=f'{condition}-{game}-{seed}'
        ecfg={**base['rollout'],'seconds':case['seconds'],'heldout_games':base['eval_games'],
            'train_games':base['train_games'],'train_seeds':[],
            'eval_seeds':cfg['comparison_seeds'],'sampling_seed':case['sampling_seed']}
        policy.samples.clear();policy.calls.clear()
        episode,_,_=rollout.play_aligned_episode(policy,out,ecfg,game_id=game,seed=seed,label=label,learn=False)
        if episode['status']!='complete':raise ValueError('driver failed: '+label)
        episode['objective_score']=objective_score(episode,out/label,base)
        dump(out/label/'episode.json',episode)
        metric=episode_metrics(out/label);metric.update(case)
        results.append(metric);dump(out/'live-results.json',results)
        dump(out/'matched-results.json',matched_results(results))
        print('CONTEXT_COMPARE_RESULT',json.dumps({k:metric.get(k) for k in
            ('game','seed','condition','raw_score','started','non_skip_steps','latency_mean_s')}),
            'model_skip',metric['action_audit']['categories'].get('model_skip',0),flush=True)
        policy.samples.clear();policy.calls.clear()
    if before!=policy.digest():raise ValueError('evaluation changed adapter weights')
    dump(out/'status.json',{'status':'complete','policy':712,'live_cases':len(results),
        'pairs':len(matched_results(results)),'weights_unchanged':True,
        'adapter_digest':before,'optimizer_created':False})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    args=p.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    try:run(json.loads(args.config.read_text()),args.out)
    except BaseException as error:
        dump(args.out/'status.json',{'status':'failed','error':repr(error),'partial_results_retained':True})
        raise
