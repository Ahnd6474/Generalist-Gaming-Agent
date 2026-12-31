"""Package a selected checkpoint and build an offline SFT-only Kaggle notebook."""
import argparse
import ast
import copy
import hashlib
import json
from pathlib import Path
import shutil
import zipfile

ROOT=Path(__file__).resolve().parents[1]
MODULES=['context_experiment.py','context_budget_evaluation.py','frozen_policy.py','branch_credit.py',
    'branch_rollout.py','branch_experiment.py','branch_timing.py','grounded_candidates.py','grounded_teacher.py',
    'failure_sampling.py','correction_data.py','grounded_collection.py','grounded_experiment.py',
    'collection_efficiency.py','record_mining.py','branch_diagnostics.py','branch_sft_cycle.py',
    'branch_reuse.py','training_clock.py','clock_validation.py','policy_continuation.py',
    'model_candidates.py','tool_curriculum.py','model_demonstrations.py']
FAILURE_GAMES=['general_laser_v1','independent_hextris_v1','general_pong_v1','general_target_v1',
               'diverse_catch_falling_v1','asteroid_capitalist']


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def code(text,identity):
    compile(text,identity,'exec')
    return {'cell_type':'code','id':identity,'metadata':{},'outputs':[],'execution_count':None,
            'source':text.splitlines(keepends=True)}


def configuration(selection):
    base=json.loads((ROOT/'.tools/ui-expansion-training-v1/config/sft-ui-expansion.template.json').read_text())
    retention=base['train_games']
    base.update(ppo_enabled=False,train_games=FAILURE_GAMES,retention_games=retention,heldout_games=['cavebots'],
        require_all_games=False,cycles=0,world_size=1,reference_kind='base',reference_checkpoint=None,
        initial_trainable_sha256=selection['selected']['trainable_sha256'],warmup_lr=2e-6,
        max_seconds=39600,evaluation_reserve_seconds=7800,sft_reserve_seconds=3600,
        branch_train_seeds=list(range(2781001,2781007)),branch_validation_seeds=[2783001,2783002],
        train_seeds=list(range(2781001,2781007)),selection_eval_seeds=selection['selection_eval_seeds'],
        eval_seeds=[2785001,2785002],eval_sampling_seed=2787000,sampling_seed=2789000,
        learning_rate=2e-6,minibatch_calls_per_rank=8,evaluation_inference_only=True,
        collection_budget={'max_validation_episodes':6,'max_validation_seconds':900},
        comparison_label='분기 교정 SFT 전후',before_label='선택한 시작 모델',
        collection_optimization={'candidates':4,'policy_draws':0,'paired_screening':True,
            'harvest_positive_suffixes':True,'positive_suffix_gain':.05,'save_controller_observations':True},
        dataset={'retention_per_game':8,'correction_replay':2,'sft_epochs':2,
            'train_gate':{'min_rows':96,'min_root_corrections':8,'min_rows_per_game':8,
                'min_seeds_per_game':1,'min_subagent_rows':8,'min_games':3},
            'validation_gate':{'min_rows':24,'min_root_corrections':1,'min_rows_per_game':4,
                'min_seeds_per_game':1,'min_subagent_rows':2,'min_games':2}},
        branch={'candidates':6,'policy_draws':2,'suffix_repeats':2,'nodes_per_episode':3,
            'horizon_steps':400,'horizon_seconds':30,'step_frames':4,'train_seconds':85,
            'call_frames':26,'discount_per_second':.99,'cost_cap':.001,'min_margin':1e-4,
            'cycles':1,'failure_sampling':True,'inference_only_suffix':True})
    base['rollout']['save_rollout_tensors']=False
    base['rollout']['runtime']['max_tokens']=192
    return base


def notebook(selection,manifest_sha,zip_sha):
    original=json.loads((ROOT/'kaggle/ui_expansion_flowkite.ipynb').read_text(encoding='utf-8'))
    cells=copy.deepcopy(original['cells'][:11])
    cells[0]['source']=['# 실패 분기 수집 → 성공 시연 복습 SFT → 전체 게임 실플레이 비교\n',
        '두 완료 평가에서 시작 모델을 선택하고 새 학습 시드에서 후보4~6개를 비교합니다. '
        '같은 상태 재현과 두 대응 반복을 통과한 교정만 사용합니다. PPO는 실행하지 않습니다. '
        '새 평가 시드의 전체38게임76판을 전후 비교합니다. Internet OFF / RTX Pro6000 / 최대11시간.\n']
    for index,c in enumerate(cells):
        if c['cell_type']!='code':continue
        text=''.join(c['source'])
        if 'SESSION_START=time.time()' in text:
            text=text.replace("'/kaggle/working/gga-ui-expansion-results'","'/kaggle/working/gga-branch-sft-results'")
        if text.startswith('SOURCES = '):
            sources=ast.literal_eval(text.splitlines()[0].split(' = ',1)[1])
            for name in [*sources,*MODULES]:sources[name]=(ROOT/'kaggle'/name).read_text(encoding='utf-8')
            text='SOURCES = '+repr(sources)+'\n'+text.split('\n',1)[1]
        cells[index]=code(text,'branch-sft-setup-'+str(index))
    setup="""
from multigame_data import unpack
from pipeline_common import sha,preflight,dump
markers=[p for p in INPUT_ROOT.rglob('round-input-manifest.json') if sha(p)==__MANIFEST__]
if not markers:
    archives=[p for p in INPUT_ROOT.rglob('branch-sft-input.zip') if sha(p)==__ZIP__]
    assert len(archives)==1,'Attach flowkite/gga-branch-sft-input-v1'
    round_root=unpack(archives[0],WORK/'branch-input')
    markers=[p for p in round_root.rglob('round-input-manifest.json') if sha(p)==__MANIFEST__]
assert len(markers)==1
ROUND_INPUT=markers[0].parent
proof=json.loads(markers[0].read_text())
for name,expected in proof['files_sha256'].items():
    path=(ROUND_INPUT/name).resolve()
    assert path.is_relative_to(ROUND_INPUT.resolve()) and path.is_file() and sha(path)==expected,name
SELECTION=json.loads((ROUND_INPUT/'selection.json').read_text())
assert SELECTION['all_checkpoint_files_verified']
CFG=__CONFIG__
CFG.update(model=str(Path(MODEL_DIR).resolve()),runtime=str(RUNTIME),input_root=str(DEPENDENCY_ROOT),
    initial_checkpoint=str(ROUND_INPUT/'selected-checkpoint'),initialization='checkpoint',
    model_revision='kaggle:qwen-lm/qwen-3-vl/Transformers/4b-thinking/1',
    retention_data=str(BUNDLE_ROOT/'data'),deadline_unix=SESSION_START+CFG['max_seconds'],
    session_deadline_unix=SESSION_START+CFG['max_seconds'],
    perception_manifest_sha256='f90a1d716be4275f5d97f4eda25ebf3bddb802e43ce6ca266f2cba3ba0015007')
CFG['collection_optimization']['cache_dir']=str(OUTPUT/'collection-cache')
from branch_sft_cycle import validate_config
validate_config(CFG)
from train_multigame import load_data
retention_source,_=load_data(Path(CFG['retention_data']))
assert set(r['game'] for r in retention_source)==set(CFG['retention_games'])
CONFIG=CONTROL/'branch-sft.json';CONFIG.write_text(json.dumps(CFG,indent=2))
dump(WORK/'selected-model.json',SELECTION)
print(json.dumps(preflight(RUNTIME,CFG),ensure_ascii=False,indent=2))
print('BRANCH_SFT_PLAN',json.dumps({'initial_policy':SELECTION['policy_version'],
    'initial_weights':CFG['initial_trainable_sha256'],'train_games':CFG['train_games'],
    'retention_games':len(CFG['retention_games']),'evaluation_games':len(CFG['eval_games']),
    'eval_seeds':CFG['eval_seeds'],'candidates':[4,6],'confirmation_repeats':2,
    'data_gates':CFG['dataset'],'ppo_enabled':False,'max_hours':11}),flush=True)
""".replace('__MANIFEST__',repr(manifest_sha)).replace('__ZIP__',repr(zip_sha)).replace('__CONFIG__',repr(configuration(selection)))
    cells.append(code(setup,'branch-sft-config'))
    cells.append(code("subprocess.run([sys.executable,str(CONTROL/'game_pipeline.py'),\n"
                      "    '--config',str(CONFIG),'--runtime',str(RUNTIME),\n"
                      "    '--out',str(WORK/'environment-check'),'--smoke'],check=True)\n",'branch-sft-smoke'))
    cells.append(code("""
cmd=[sys.executable,'-m','torch.distributed.run','--standalone','--nproc_per_node=1',
     str(CONTROL/'branch_sft_cycle.py'),'--config',str(CONFIG),'--out',str(OUTPUT)]
print('BRANCH_SFT_START',cmd,flush=True)
with Path('/kaggle/working/branch-sft-console.log').open('a') as log:
    proc=subprocess.Popen(cmd,cwd=CONTROL,env=os.environ.copy(),stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT,text=True,bufsize=1)
    try:
        for line in proc.stdout:print(line,end='');log.write(line);log.flush()
        result=proc.wait()
    except KeyboardInterrupt:
        proc.terminate();raise
if result:raise RuntimeError(f'branch SFT failed: {result}; partial data/checkpoints retained')
""",'branch-sft-run'))
    return {**original,'cells':cells}


def prepare(root):
    root=root.resolve()
    if not root.is_relative_to(ROOT/'.tools'):raise ValueError('project .tools output required')
    choice=json.loads((root/'selection.json').read_text())
    checkpoint=Path(choice['checkpoint']);proof=json.loads((checkpoint/'checkpoint.json').read_text())
    if sha(checkpoint/'checkpoint.json')!=choice['checkpoint_manifest_sha256']:raise ValueError('selected certificate changed')
    bundle=root/'input';bundle.mkdir(exist_ok=True)
    shutil.copyfile(root/'selection.json',bundle/'selection.json')
    for owner in ['dannyahn','flowkite']:
        target=bundle/'source-evaluations'/owner/'comparison.json';target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(root/'sources'/owner/'comparison.json',target)
    for name,expected in {**proof['files_sha256'],'checkpoint.json':choice['checkpoint_manifest_sha256']}.items():
        source=(checkpoint/name).resolve()
        if not source.is_relative_to(checkpoint.resolve()) or sha(source)!=expected:raise ValueError('selected checkpoint corrupt')
        target=bundle/'selected-checkpoint'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,target)
    manifest={'schema':'gga-branch-sft-input-v1','files_sha256':{p.relative_to(bundle).as_posix():sha(p)
              for p in bundle.rglob('*') if p.is_file() and p.name!='round-input-manifest.json'}}
    (bundle/'round-input-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    upload=root/'upload';upload.mkdir(exist_ok=True)
    archive=upload/'branch-sft-input.zip'
    reuse=False
    if archive.exists():
        with zipfile.ZipFile(archive) as z:
            reuse=json.loads(z.read('round-input-manifest.json'))==manifest
            if reuse:
                for name,expected in manifest['files_sha256'].items():
                    if hashlib.sha256(z.read(name)).hexdigest()!=expected:raise ValueError('staged input ZIP corrupt')
    if not reuse:
        if (root/'dataset-upload.json').exists():raise ValueError('uploaded input changed; use an explicit new Dataset version')
        with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
            for p in bundle.rglob('*'):
                if p.is_file():z.write(p,p.relative_to(bundle))
    metadata={'id':'flowkite/gga-branch-sft-input-v1','title':'GGA Failure Branch SFT Input V1',
        'licenses':[{'name':'other'}],
        'description':'Private selected checkpoint and complete source evaluation reports. '
                      'New branch SFT only; no PPO. Original model licenses retained.'}
    (upload/'dataset-metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    nb=notebook(choice,sha(bundle/'round-input-manifest.json'),sha(archive))
    deploy=root/'deploy';deploy.mkdir(exist_ok=True)
    (deploy/'branch-sft.ipynb').write_text(json.dumps(nb,ensure_ascii=False,indent=1)+'\n',encoding='utf-8')
    (ROOT/'kaggle/branch_sft_learning.ipynb').write_text(json.dumps(nb,ensure_ascii=False,indent=1)+'\n',encoding='utf-8')
    meta=json.loads((ROOT/'.tools/ui-expansion-flowkite-v1/deploy/kernel-metadata.json').read_text())
    meta.update(id='flowkite/gga-failure-branch-sft',title='GGA Failure Branch SFT',code_file='branch-sft.ipynb')
    meta['dataset_sources'].append(metadata['id'])
    (deploy/'kernel-metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
    result={'policy':choice['policy_version'],'selected_digest':choice['selected']['trainable_sha256'],
        'input_zip_sha256':sha(archive),'input_manifest_sha256':sha(bundle/'round-input-manifest.json'),
        'notebook_sha256':sha(deploy/'branch-sft.ipynb'),'kernel':meta['id'],'ppo_enabled':False}
    (root/'deployment.json').write_text(json.dumps(result,indent=2)+'\n')
    print('BRANCH_SFT_PREPARED',json.dumps(result))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,default=ROOT/'.tools/branch-sft-round-v1')
    args=parser.parse_args();prepare(args.root.resolve())
