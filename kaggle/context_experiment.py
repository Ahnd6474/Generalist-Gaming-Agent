"""Policy712 real-time context ablations and paired frozen-input interventions."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import sys
import time
from functools import partial
from pathlib import Path

from context_interventions import PROFILES,profiles_factorial,transform,request_sha
from pipeline_common import dump,episode_metrics


def setup(cfg,*,check_model_environment=True):
    runtime=Path(cfg['runtime']).resolve()
    sys.path[:0]=[str(runtime),str(runtime/'generalist-gaming-agent')]
    os.environ['GGA_HARNESS_ROOT']=str(runtime/'generalist-gaming-agent')
    from importlib.metadata import version
    env={n:version(n) for n in ['torch','transformers','peft','bitsandbytes']} if check_model_environment else {'scope':'CPU environment worker; no model loaded'}
    if check_model_environment and (env['transformers']!='5.24.0' or env['peft']!='0.22.0'):raise ValueError('training package versions differ')
    from training import tool_ppo_rollout,registry
    from agent_runtime import install_classes
    from gga.game import Game
    from gga.spec import load_games
    class Shell(Game):
        def __init__(self,game_id):super().__init__(game_id if game_id in load_games() else 'off_line')
    tool_ppo_rollout.Game=Shell
    tool_ppo_rollout.get_game=partial(registry.get_game,store=runtime/'data/games')
    tool_ppo_rollout.MotorDelegatingAgent=install_classes()[0]
    return tool_ppo_rollout,env


def run(cfg,out):
    rollout,environment=setup(cfg)
    from frozen_policy import FrozenPolicy
    from agent_runtime import payloads
    from game_pipeline import objective_score
    from model_harness import public_request
    input_root=Path(cfg['input'])
    manifest=json.loads((input_root/'policy-loss-audit-input.json').read_text())
    for name,expected in manifest['files_sha256'].items():
        path=(input_root/name).resolve()
        if not path.is_relative_to(input_root.resolve()) or hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
            raise ValueError('input integrity failed: '+name)
    policy=FrozenPolicy(cfg['model'],input_root/'policies/policy712',712)
    before=policy.digest()
    from ppo_preflight import request_from_row
    warm_row=json.loads((input_root/'validation/validation.jsonl').open().readline())
    policy.complete(request_from_row(warm_row,input_root/'validation'))
    policy.samples.clear();policy.calls.clear();policy.next_id=0
    print('CONTEXT_MODEL_WARMED',712,flush=True)
    dump(out/'environment.json',environment)
    captures=[];seen=set();current={}
    images=out/'snapshot-images';images.mkdir(parents=True,exist_ok=True)
    # public_request stores files under its folder/images.
    (out/'images').mkdir(exist_ok=True)

    def filter_request(request):
        adapted,audit=transform(request,PROFILES[current['profile']])
        current['last_audit']=audit
        return adapted

    def observe(original,adapted,response):
        policy.calls[-1]['context_intervention']={**current['last_audit'],'profile':current['profile'],
            'original_request_sha256':request_sha(original),'actual_request_sha256':request_sha(adapted)}
        if current['profile']!='full' or original.get('metadata',{}).get('agent_role')!='main':return
        try:value=json.loads(response['choices'][0]['message']['content'])
        except ValueError:return
        if value.get('op')!='tool' or value.get('name')!='skip':return
        state,_,_=payloads(original['messages'])
        streak=state.get('execution_flow',{}).get('consecutive_skip_decisions',0)
        kind='repeated_skip' if streak>=3 else 'first_skip'
        key=(current['episode'],kind)
        if key in seen:return
        seen.add(key)
        captures.append({'case_id':len(captures),'episode':current['episode'],'game':current['game'],
            'seed':current['seed'],'kind':kind,'frame':state.get('frame'),'skip_streak':streak,
            'request':copy.deepcopy(original)})

    policy.request_filter=filter_request;policy.response_observer=observe
    base=cfg['base_config'];results=[]
    plan=[]
    profiles=list(PROFILES)
    for gi,game in enumerate(cfg['diagnostic_games']):
        for si,seed in enumerate(cfg['diagnostic_seeds']):
            offset=(gi+si)%len(profiles)
            for profile in profiles[offset:]+profiles[:offset]:
                index=base['eval_games'].index(game)*2+si
                plan.append((game,seed,profile,base['eval_sampling_seed']+index))
    dump(out/'plan.json',{'cases':plan,'mode':'realtime-unpaused-execution-aligned',
        'policy':712,'conditions':PROFILES,'order':'rotated across games/seeds',
        'evaluation_only':True,'original_time_budgets':True})
    for game,seed,profile,sampling_seed in plan:
        label=f'{profile}-{game}-{seed}'
        current.update(profile=profile,episode=label,game=game,seed=seed)
        seconds=base['eval_seconds_by_game'].get(game,base['eval_seconds'])
        ecfg={**base['rollout'],'seconds':seconds,'heldout_games':base['eval_games'],
            'train_games':base['train_games'],'train_seeds':[],
            'eval_seeds':cfg['diagnostic_seeds'],'sampling_seed':sampling_seed}
        policy.samples.clear();policy.calls.clear()
        episode,_,_=rollout.play_aligned_episode(policy,out,ecfg,game_id=game,seed=seed,label=label,learn=False)
        if episode['status']!='complete':raise ValueError('driver failed: '+label)
        episode['objective_score']=objective_score(episode,out/label,base)
        dump(out/label/'episode.json',episode)
        metric=episode_metrics(out/label)
        metric.update(profile=profile,sampling_seed=sampling_seed,seconds=seconds)
        results.append(metric);dump(out/'live-results.json',results)
        saved=[{**{k:v for k,v in c.items() if k!='request'},'request':public_request(c['request'],out)} for c in captures]
        dump(out/'frozen-inputs.json',saved)
        print('CONTEXT_LIVE_RESULT',json.dumps({k:metric.get(k) for k in ['game','seed','profile',
            'raw_score','started','model_calls','non_skip_steps','latency_mean_s','last_details']}),
            'model_skip',metric['action_audit']['categories'].get('model_skip',0),flush=True)
        policy.samples.clear();policy.calls.clear()
    policy.request_filter=None;policy.response_observer=None
    frozen=[]
    for capture in captures:
        for name,removed in profiles_factorial().items():
            adapted,audit=transform(capture['request'],removed)
            for draw in range(cfg.get('snapshot_draws',2)):
                seed=1900000+capture['case_id']*100+draw
                policy.torch.manual_seed(seed);policy.torch.cuda.manual_seed_all(seed)
                response=policy.complete(adapted)
                text=response['choices'][0]['message']['content']
                try:value=json.loads(text)
                except ValueError:value={'unparsed':text}
                record={**{k:v for k,v in capture.items() if k!='request'},'condition':name,'removed':list(removed),
                    'draw':draw,'sampling_seed':seed,'valid':response['choices'][0]['finish_reason']=='stop',
                    'choice':value,'skip':value.get('op')=='tool' and value.get('name')=='skip',
                    'request_sha256':request_sha(adapted),'intervention':audit}
                frozen.append(record)
                policy.samples.clear();policy.calls.clear()
            dump(out/'frozen-results.json',frozen)
        print('CONTEXT_FROZEN_RESULT',capture['case_id'],capture['game'],capture['kind'],flush=True)
    after=policy.digest()
    if before!=after:raise ValueError('read-only experiment changed weights')
    dump(out/'status.json',{'status':'complete','policy':712,'live_cases':len(results),'frozen_cases':len(captures),
        'frozen_draws':len(frozen),'weights_unchanged':True,'adapter_digest':before,'optimizer_created':False})


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--config',type=Path,required=True);parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    try:run(json.loads(args.config.read_text()),args.out)
    except BaseException as error:
        dump(args.out/'status.json',{'status':'failed','error':repr(error),'partial_results_retained':True})
        raise
