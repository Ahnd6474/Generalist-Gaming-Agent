"""Freeze corrected short PPO and fixed model-only Tower/Target success trials."""
import copy,hashlib,json,shutil,sys,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.prepare_critic_ppo import sha,dump
from scripts.notebook_source_archive import pack
OUT=ROOT/'.tools/guarded-outcome-ppo-v1'


def prepare():
    if (OUT/'launch-intent.json').exists():raise ValueError('submitted run is immutable')
    prior=ROOT/'.tools/outcome-cost-ppo-v2';old=json.loads((prior/'deployment.json').read_text());cfg=copy.deepcopy(old['config'])
    stage=OUT/'input';stage.mkdir(parents=True,exist_ok=True)
    shutil.copytree(prior/'input/checkpoint',stage/'checkpoint',dirs_exist_ok=True)
    initial_meta=json.loads((stage/'checkpoint/policy.json').read_text())
    if initial_meta['policy_version']!=200420:raise ValueError('restart exactly from policy200420')
    baseline=json.loads((prior/'output/before-ppo.json').read_text())
    expected={(g,s) for g in cfg['sequential_eval_games'] for s in cfg['repair_eval_seeds']}
    if {(r['game'],r['seed']) for r in baseline}!=expected or any(r['policy_version']!=200420 or r['status']!='complete' for r in baseline):raise ValueError('fixed200420 baseline mismatch')
    if any(r.get('environment_contract')!='tower-one-x-wave-v1' for r in baseline if r['game']=='general_tower_v2'):raise ValueError('Tower baseline must be verified1x')
    dump(stage/'baseline-prefix.json',baseline)
    cfg.update(advantage_mode='task-cost-state-value-v2',learning_rate=3e-7,ppo_epochs=1,effective_batches_per_epoch=2,
        training_rounds=2,episodes_per_game=2,critic_epochs=8,critic_learning_rate=3e-5,
        train_seed=9961000,sampling_seed=9963001,selected_policy=200420,initial_policy=200420,
        output_policy_versions=[210421,210422],
        initial_trainable_sha256=initial_meta['trainable_sha256'],baseline_prefix_sha256=sha(stage/'baseline-prefix.json'),
        allow_partial_baseline_reuse=False,reuse_prior_baseline=False,potential_version=0,max_seconds=39600,
        critic_quality={'min_train_episodes':2,'min_validation_episodes':2,'min_validation_calls':12,'max_zero_mse_ratio':.9,'split_seed':9969000},
        success_collection={'minimum_per_round':{'general_tower_v2':2,'general_target_v1':2},
            'extra_episodes_per_game':{'general_tower_v2':18,'general_target_v1':6},
            'seed':9965000,'sampling_seed':9967000,'cases':{}},
        cost_multipliers={g:.2 for g in cfg['train_games']},initial_cost_multipliers={g:.2 for g in cfg['train_games']})
    cfg['outcome_cost_reward'].update(version='task-cost-state-value-v2',start_failure=.18,tower_damage_scale=.2)
    cfg['train_seconds_by_game']['general_tower_v2']=150
    cfg['level_replay'].pop('fresh_probability',None)
    cfg['level_replay'].update(version='ranked-seen-success-replay-v2',mixture={'success':.5,'seen':.3,'unseen':.2},seed_evidence=[])
    # Only training-seed performance hints are reused, never historical PPO tensors.
    with zipfile.ZipFile(prior/'output/training-audit.zip') as z:
        manifest=json.loads(z.read('round-buffers/round-0000/manifest.json'));known_targets=[]
        for i,c in enumerate(manifest['header']['cases']):
            label=f'round-0-{i}-{c["game"]}-{c["seed"]}'
            credit=json.loads(z.read(label+'/call-value-credit.json'));rows=[json.loads(s) for s in z.read(label+'/transitions.jsonl').splitlines()]
            rs=[r for r in credit['calls'] if r['eligible']]
            calls={x['sample_id']:x for row in rows for x in row['calls']};ledger=credit['native_ledger']
            end=max(e['point'] for e in ledger['events']);life=ledger.get('bounded_lifecycle',{})
            revised=[]
            for r in rs:
                start=calls[r['sample_id']]['value_capture']['start']['point'];value=r['mc_return']
                if life and life['start_point'] is None and start<end:
                    value+=-cfg['outcome_cost_reward']['start_failure']-life['reward']
                if c['game']=='general_tower_v2':
                    value+=sum(e['components']['damage']*(cfg['outcome_cost_reward']['tower_damage_scale']-1) for e in ledger['events'] if e['point']>start)
                revised.append(abs(value)) # new cold/gated raw baseline is zero
            score=sum(revised)/max(1,len(revised))
            native=credit['native_ledger']['score_total']>0
            if c['seed'] in cfg['eval_seeds']:raise ValueError('evaluation evidence cannot enter replay')
            cfg['level_replay']['seed_evidence'].append(dict(game=c['game'],seed=c['seed'],priority=score,success=native,policy=200420,reward_version=cfg['advantage_mode']))
            if c['game']=='general_target_v1' and native:known_targets.append({k:c[k] for k in ['seed','sampling_seed']})
    cfg['success_collection']['cases']['general_target_v1']=known_targets
    tower_seeds=cfg['level_replay']['initial_levels']['general_tower_v2'][:18]
    cfg['success_collection']['cases']['general_tower_v2']=[{'seed':s} for s in tower_seeds]
    dump(stage/'level-replay-initial.json',cfg['level_replay'])
    dump(stage/'collection-provenance.json',{'source':'completed policy200420 first-round training seeds only',
        'policy':200420,'actor_weights_sha256':initial_meta['trainable_sha256'],'prior_training_audit_sha256':sha(prior/'output/training-audit.zip'),
        'target_success_hints':known_targets,'fixed_additional_trials_per_round':24,'all_failures_retained':True,
        'no_game_solving_controller':True,'evaluation_seeds_held_out':cfg['eval_seeds']})
    manifest={'schema':'gga-critic-ppo-input-v1','policy':200420,'policy_digest':initial_meta['trainable_sha256'],
        'files_sha256':{p.relative_to(stage).as_posix():sha(p) for p in stage.rglob('*') if p.is_file() and p.name!='critic-input-manifest.json'}}
    dump(stage/'critic-input-manifest.json',manifest);cfg['critic_input_sha256']=sha(stage/'critic-input-manifest.json')
    dataset='hyeonsoo15/gga-guarded-outcome-policy200420-v1';kernel='hyeonsoo15/gga-guarded-outcome-ppo'
    upload=OUT/'upload';upload.mkdir(exist_ok=True);archive=upload/'critic-ppo-input.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for p in stage.rglob('*'):
            if p.is_file():z.write(p,p.relative_to(stage).as_posix())
    dump(upload/'dataset-metadata.json',{'id':dataset,'title':'GGA Guarded Outcome Policy200420 V1','licenses':[{'name':'other'}],
        'description':'Private200420 checkpoint, fixed baseline and training seed evidence. All new PPO actions are model-owned fresh rollouts.'})
    nb=json.loads((prior/'deploy'/old['notebook_name']).read_text());sources={p.name:p.read_text(encoding='utf8') for p in (ROOT/'kaggle').glob('*.py')}
    for c in nb['cells']:
        code=''.join(c.get('source',[]));cid=c.get('id')
        if code.startswith('SOURCES = '):
            tail=code[code.index('for name,content in SOURCES.items():'):];c['source']=('SOURCES = '+repr(sources)+'\n'+tail).splitlines(keepends=True)
        elif cid=='branch-sft-setup-1':c['source']=code.replace('gga-outcome-ppo-results','gga-guarded-ppo-results').splitlines(keepends=True)
        elif cid=='branch-sft-config':
            start=code.index('from multigame_data import unpack');tail=code[start:]
            tail=tail[:tail.index("print('CALL_PPO_INPUT_READY'")]
            c['source']=('CFG='+repr(cfg)+'\nARCHIVE_SHA='+repr(sha(archive))+'\n'+tail+"print('CALL_PPO_INPUT_READY',{'policy':200420,'cases_per_round':98,'games_per_update':37,'epochs':1,'rounds':2,'success_gate':CFG['success_collection']['minimum_per_round']},flush=True)\n").splitlines(keepends=True)
        elif cid in {'branch-sft-smoke','branch-sft-run'}:c['source']=code.replace('outcome_cost_cycle.py','guarded_outcome_cycle.py').splitlines(keepends=True)
        if c['cell_type']=='code':compile(''.join(c['source']),cid or 'cell','exec');c.update(outputs=[],execution_count=None)
    nb['cells'][0]['source']=['# Corrected short PPO from policy200420\n',
        'Game-stratified critic gates; synchronized Phi/baseline; per-game costs; ranked seen/success replay. '
        '98 fixed model-only episodes per round, all trials retained; minimum2 verified Tower/Target progress seeds before updating. '
        '37games per Adam step;1epoch×2steps×2rounds; identical3-seed4-game evaluation; RTX PRO6000,Internet OFF,11h.\n']
    name='guarded_outcome_ppo.ipynb';dump(OUT/'deploy'/name,pack(nb));shutil.copyfile(OUT/'deploy'/name,ROOT/'kaggle'/name)
    meta=json.loads((prior/'deploy/kernel-metadata.json').read_text());meta.update(id=kernel,title='GGA Guarded Outcome PPO',code_file=name,
        dataset_sources=['hyeonsoo15/gga-ui-expansion-training-v1','hyeonsoo15/gga-ui-expansion-dependencies-v1',dataset])
    dump(OUT/'deploy/kernel-metadata.json',meta)
    for n,s in sources.items():
        p=OUT/'isolated-controller'/n;p.parent.mkdir(exist_ok=True,parents=True);p.write_text(s,encoding='utf8',newline='\n')
    local={**cfg,'runtime':str(ROOT/'.tools/ui-expansion-training-v1/game-runtime'),'critic_input':str(stage),
        'initial_checkpoint':str(stage/'checkpoint'),'retention_data':str(ROOT/'.tools/ui-expansion-training-v1/data')}
    dump(OUT/'startup-config.json',local)
    dump(OUT/'deployment.json',dict(kernel=kernel,dataset=dataset,notebook_name=name,config=cfg,profile='hyeonsoo15',
        notebook_sha256=sha(OUT/'deploy'/name),upload_directory=str(upload),human_archive_path=str(archive),human_archive_sha256=sha(archive),
        human_manifest_sha256=cfg['critic_input_sha256'],source_files_sha256={n:hashlib.sha256(s.encode()).hexdigest() for n,s in sources.items()},
        validate_embedded_sources=True,result_prefix='gga-guarded-ppo-results/',ppo_enabled=True,initial_policy=200420,
        required_datasets=meta['dataset_sources'],prepared_only=True,execution_mode='all_game_rounds',startup_worker='guarded_outcome_cycle.py'))
    print('GUARDED_PPO_PREPARED',{'cases_per_round':98,'notebook_bytes':(OUT/'deploy'/name).stat().st_size,'archive_bytes':archive.stat().st_size,'target_known_success_seeds':known_targets},flush=True)


if __name__=='__main__':prepare()
