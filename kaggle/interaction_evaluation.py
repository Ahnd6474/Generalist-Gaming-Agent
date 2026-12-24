"""Frozen-policy A/B: independent serial games, compact baseline vs interaction."""
from __future__ import annotations
import argparse,hashlib,json,sys,time
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from pipeline_common import dump,episode_metrics


def interaction_metrics(folder):
    choices=Counter();statuses=Counter();origins=Counter();seen=set();errors=[]
    for line in (folder/'transitions.jsonl').read_text().splitlines():
        row=json.loads(line)
        origins[row.get('action',{}).get('meta',{}).get('source','unknown')]+=1
        for call in row.get('calls',[]):
            try:value=json.loads(call['response']['choices'][0]['message']['content'])
            except (ValueError,KeyError,TypeError):continue
            if isinstance(value,dict) and value.get('op')=='tool':choices[value.get('name','unknown')]+=1
        for event in row.get('trace',{}).get('events',[]):
            result=event.get('tool_result') or event.get('result') or {}
            if result.get('tool')=='run_skill':result=result.get('result',{})
            if result.get('status')=='tool_error':errors.append(result.get('error'))
            experiment=result.get('experiment_id')
            if experiment and result.get('status') not in {'pending','running'} and experiment not in seen:
                statuses[result.get('status','unknown')]+=1;seen.add(experiment)
    return {'model_tool_choices':dict(choices),'experiment_outcomes':dict(statuses),
        'physical_origins':dict(origins),'tool_errors':errors}


def run(cfg,out):
    from context_experiment import setup
    rollout,environment=setup(cfg)
    from frozen_policy import FrozenPolicy
    from context_feedback import compact_agent_class
    from skill_runtime import install_classes
    from offline_ocr import OCRProcess,prepare_input
    from game_pipeline import objective_score
    root=Path(cfg['input']).resolve()
    manifest=json.loads((root/'policy-loss-audit-input.json').read_text())
    for name,expected in manifest['files_sha256'].items():
        path=(root/name).resolve()
        if not path.is_relative_to(root) or hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
            raise ValueError('input integrity failed: '+name)
    # Validate all optional CPU assets and worker startup before allocating model.
    with ExitStack() as cleanup:
        bundle,site=prepare_input(cfg['input_root'],out/'perception-worker',manifest_sha256=cfg['perception_manifest_sha256'])
        ocr=cleanup.enter_context(OCRProcess(sys.executable,bundle,site_dir=site))
        policy=FrozenPolicy(cfg['model'],root/'policies/policy712',712)
        device=policy.torch.cuda.get_device_name(0)
        if 'RTX PRO 6000' not in device.upper():raise ValueError('requires authorized RTX Pro6000: '+device)
        before=policy.digest()
        environment.update(device=device,cuda=policy.torch.version.cuda,policy=712,
            independent_games=True,concurrency=1,ocr='isolated CPU ONNX worker')
        dump(out/'environment.json',environment)
        from ppo_preflight import request_from_row
        row=next(r for line in (root/'validation/validation.jsonl').read_text().splitlines()
            if (r:=json.loads(line)).get('role')=='main')
        request=request_from_row(row,root/'validation')
        policy.complete(request)
        policy.samples.clear();policy.calls.clear()
        # Exercise the EXACT nested schema with the real model before64 games.
        # Forcing this tool is a decoder preflight, not natural tool-selection evidence.
        import base64,copy
        from agent_runtime import payloads
        from skill_runtime import tool_cards,extend_request
        from structured_actions import validate_target
        from goal_skills import GoalSkills
        from scene_tools import SceneTools
        from gga.protocol import Observation
        public,images,_=payloads(request['messages'])
        observed=Observation(base64.b64decode(images[-1]['image_url']['url'].split(',',1)[1]),
            public.get('elapsed_s',0),info=public['game'],frame=public.get('frame',0))
        cards=tool_cards(public['game'],ocr=True,options=[],snapshots=[],experiments=[],tracks=[])
        probe=extend_request(request,cards,public_state={'option_count':0,'offline_ocr_available':True})
        probe['response_schema']['oneOf']=[b for b in probe['response_schema']['oneOf']
            if b['properties'].get('name',{}).get('enum')==['run_skill']]
        preflight=[]
        for draw in range(2):
            policy.torch.manual_seed(1939000+draw);policy.torch.cuda.manual_seed_all(1939000+draw)
            response=policy.complete(copy.deepcopy(probe))
            text=response['choices'][0]['message']['content']
            if response['choices'][0]['finish_reason']!='stop':raise ValueError('experiment preflight JSON truncated')
            value=json.loads(text);validate_target(value,probe['response_schema'])
            args=copy.deepcopy(value['args']);args['bindings']={p['slot']:p['track_id'] for p in args.get('bindings',[])}
            scene=SceneTools(ocr);scene.observe(observed)
            outcome,_=GoalSkills(scene).start(args,observed)
            preflight.append({'choice':value,'status':outcome['status'],'forced_tool':True,
                'executed_in_game':False,'native_success_claimed':False})
            dump(out/'experiment-preflight.json',preflight)
            print('INTERACTION_PREFLIGHT',json.dumps(preflight[-1]),flush=True)
            policy.samples.clear();policy.calls.clear()
        base=cfg['base_config'];seeds=cfg['interaction_seeds'];plan=[]
        for gi,game in enumerate(cfg['interaction_games']):
            for si,seed in enumerate(seeds):
                order=['compact_baseline','interaction'] if (gi+si)%2==0 else ['interaction','compact_baseline']
                for condition in order:
                    plan.append({'game':game,'seed':seed,'condition':condition,
                        'sampling_seed':1937000+gi*len(seeds)+si})
        dump(out/'plan.json',{'cases':plan,'policy':712,'unpaused':True,'concurrency':1,
            'scope':'known16 games, fresh seeds; not unseen-family generalization evidence',
            'candidate_changes':['generic experiment tools','no implicit game controllers','compact feedback in both conditions']})
        results=[]
        for case in plan:
            rollout.MotorDelegatingAgent=compact_agent_class() if case['condition']=='compact_baseline' else install_classes(ocr=ocr,preserve_controllers=False)[0]
            label=f"{case['condition']}-{case['game']}-{case['seed']}"
            seconds=base['eval_seconds_by_game'].get(case['game'],base['eval_seconds'])
            ecfg={**base['rollout'],'seconds':seconds,'heldout_games':base['eval_games'],
                'train_games':base['train_games'],'train_seeds':[],
                'eval_seeds':seeds,'sampling_seed':case['sampling_seed']}
            policy.samples.clear();policy.calls.clear();started=time.monotonic()
            episode,_,_=rollout.play_aligned_episode(policy,out,ecfg,game_id=case['game'],seed=case['seed'],label=label,learn=False)
            if episode['status']!='complete':raise RuntimeError('driver failed: '+label)
            episode['objective_score']=objective_score(episode,out/label,base)
            dump(out/label/'episode.json',episode)
            metric=episode_metrics(out/label)
            metric.update(case,wall_s=time.monotonic()-started,interaction=interaction_metrics(out/label))
            results.append(metric);dump(out/'live-results.json',results)
            print('INTERACTION_LIVE_RESULT',json.dumps({k:metric.get(k) for k in
                ('game','seed','condition','raw_score','started','model_calls','latency_mean_s','interaction')}),flush=True)
        if policy.digest()!=before:raise RuntimeError('read-only evaluation changed weights')
        dump(out/'status.json',{'status':'complete','policy':712,'weights_unchanged':True,
            'adapter_digest':before,'live_cases':len(results),'optimizer_created':False})


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--config',type=Path,required=True);parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    try:run(json.loads(args.config.read_text()),args.out)
    except BaseException as error:
        dump(args.out/'status.json',{'status':'failed','error':repr(error),'partial_results_retained':True});raise
