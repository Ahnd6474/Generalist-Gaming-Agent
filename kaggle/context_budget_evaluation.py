"""Frozen SFT944 replay after bounded-context/read-guard fixes. No optimizer."""
import argparse,json,sys,time
from pathlib import Path
from pipeline_common import dump,sha,episode_metrics,write_analysis,preflight


def verify_input(root,spec,runtime):
    """Kaggle may recursively unpack an uploaded ZIP, including its runtime."""
    root=Path(root).resolve();runtime=Path(runtime).resolve()
    for name,expected in spec['files_sha256'].items():
        path=(root/name).resolve()
        if not path.is_relative_to(root):raise ValueError('evaluation input escaped: '+name)
        if name=='trace-runtime.zip' and not path.is_file():
            # The runtime is verified file by file by preflight immediately
            # below. Pin its manifest here as the archive's equivalent input.
            manifest=runtime/'runtime-manifest.json'
            if sha(manifest)!=spec.get('runtime_manifest_sha256'):raise ValueError('unpacked evaluation runtime differs')
            continue
        if sha(path)!=expected:raise ValueError('evaluation input differs: '+name)


def run(cfg,out):
    from context_experiment import setup
    from frozen_policy import FrozenPolicy
    from eval_inference import EvaluationPolicyView
    from skill_runtime import install_classes
    from offline_ocr import OCRProcess,prepare_input
    from game_pipeline import objective_score
    from interaction_metrics import summarize
    if cfg.get('ppo_enabled') is not False:raise ValueError('this run must explicitly disable PPO')
    root=Path(cfg['input']).resolve();spec=json.loads((root/cfg.get('input_manifest','context-eval-input.json')).read_text())
    verify_input(root,spec,cfg['runtime'])
    before=json.loads((root/'before.json').read_text())['episodes']
    base=cfg['base_config'];full=[(g,s) for g in base['eval_games'] for s in base['eval_seeds']]
    if {(r['game'],r['seed']) for r in before}!=set(full) or len(before)!=len(full):raise ValueError('baseline cases differ')
    policy_info=json.loads((root/'policy944/policy.json').read_text())
    if policy_info['policy_version']!=944:raise ValueError('requires actual SFT944 weights')
    dump(out/'preflight.json',preflight(Path(cfg['runtime']),{**base,'initial_checkpoint':str(root/'policy944')}))
    rollout,environment=setup(cfg)
    bundle,site=prepare_input(cfg['input_root'],out/'perception-worker',manifest_sha256=cfg['perception_manifest_sha256'])
    with OCRProcess(sys.executable,bundle,site_dir=site) as ocr:
        rollout.MotorDelegatingAgent=install_classes(ocr=ocr,preserve_controllers=True)[0]
        policy=FrozenPolicy(cfg['model'],root/'policy944',944)
        if hasattr(policy,'optimizer'):raise ValueError('evaluation constructed an optimizer')
        device=policy.torch.cuda.get_device_name(0)
        if 'RTX PRO 6000' not in device.upper():raise ValueError('requires approved RTX Pro6000')
        digest=policy.digest();environment.update(device=device,policy_version=944,optimizer_created=False,
            ppo_enabled=False,independent_games=True,concurrency=1)
        dump(out/'environment.json',environment)
        # Warm the real decoder outside gameplay, without updating weights.
        from ppo_preflight import request_from_row
        data=Path(cfg['warmup_data']);row=json.loads((data/'train.jsonl').open().readline())
        EvaluationPolicyView(policy,1957000).complete(request_from_row(row,data))
        priority=['general_memory_v1','general_target_v1','external_2048_v2']
        cases=sorted(enumerate(full),key=lambda item:(priority.index(item[1][0]) if item[1][0] in priority else len(priority),item[0]))
        if cfg.get('evaluation_games'):
            selected=set(cfg['evaluation_games'])
            if not selected<=set(base['eval_games']):raise ValueError('unknown evaluation subset')
            cases=[item for item in cases if item[1][0] in selected]
            before=[r for r in before if r['game'] in selected]
        dump(out/'plan.json',{'cases':[{'game':g,'seed':s,'sampling_seed':base['eval_sampling_seed']+i} for i,(g,s) in cases],
            'policy':944,'fixed_weights':True,'training_executed':False,'ppo_enabled':False,'total_cases':len(cases)})
        results=[];reported=set()
        for index,(original_index,(game,seed)) in enumerate(cases):
            if time.time()>cfg['deadline_unix']:
                dump(out/'status.json',{'status':'paused','completed_cases':len(results),'training_executed':False});return
            label=f'bounded-{game}-{seed}';sampling_seed=base['eval_sampling_seed']+original_index
            view=EvaluationPolicyView(policy,sampling_seed)
            ecfg={**base['rollout'],'seconds':base['eval_seconds_by_game'].get(game,base['eval_seconds']),
                'heldout_games':base['eval_games'],'train_games':base['train_games'],'train_seeds':[],
                'eval_seeds':base['eval_seeds'],'sampling_seed':sampling_seed}
            episode,_,_=rollout.play_aligned_episode(view,out,ecfg,game_id=game,seed=seed,label=label,learn=False)
            if episode['status']!='complete':raise ValueError('native driver failed: '+label)
            episode['objective_score']=objective_score(episode,out/label,base);dump(out/label/'episode.json',episode)
            metric=episode_metrics(out/label);metric['interaction']=summarize(out/label);results.append(metric)
            dump(out/'live-results.json',results)
            dump(out/'status.json',{'status':'running','phase':'evaluation','completed_cases':len(results),
                'total_cases':len(cases),'policy_version':944,'training_executed':False,'ppo_enabled':False})
            print('CONTEXT_BUDGET_RESULT',json.dumps({k:metric.get(k) for k in ('game','seed','raw_score','started',
                'model_calls','fallback_steps','fallback_errors','interaction')},ensure_ascii=False),flush=True)
            # Report the four priority-game comparisons as soon as available.
            for focus in priority:
                current=[r for r in results if r['game']==focus]
                if focus not in reported and len(current)==len(base['eval_seeds']):
                    left=[r for r in before if r['game']==focus]
                    write_analysis(out/'priority'/focus,left,current,labels=tuple(cfg.get('comparison_labels',['원래 SFT 하네스','문맥·조회 교정'])))
                    reported.add(focus)
        if policy.digest()!=digest:raise ValueError('evaluation modified the fixed SFT policy')
        write_analysis(out,before,results,labels=tuple(cfg.get('comparison_labels',['원래 SFT 하네스','문맥·조회 교정'])))
        dump(out/'status.json',{'status':'complete','policy_version':944,'completed_cases':len(results),
            'weights_unchanged':True,'adapter_digest':digest,'optimizer_created':False,
            'training_executed':False,'ppo_enabled':False,'official_kaggle_score':False})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True);run(json.loads(a.config.read_text()),a.out)
