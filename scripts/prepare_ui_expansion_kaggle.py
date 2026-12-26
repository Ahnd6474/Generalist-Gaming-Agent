"""Pin policy1110 and prepare offline before/SFT/after Kaggle deployments."""
import copy
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'.tools/ui-expansion-kaggle-v1'


def code(text):
    return {'cell_type':'code','metadata':{},'execution_count':None,'outputs':[],'source':text.splitlines(keepends=True)}


def prepare():
    from scripts.build_game_pipeline import CONTROLLERS
    # The immutable data ZIP retains its original preparation notebook. This
    # deployed code embeds the current controllers and supersedes that copy.
    original=json.loads((ROOT/'.tools/ui-expansion-training-v1/ui_expansion_learning.ipynb').read_text(encoding='utf-8'))
    old=json.loads((OUT/'previous-budget/gga-grounded-budget-continuation.ipynb').read_text(encoding='utf-8'))
    checkpoint=ROOT/'.tools/grounded-budget-v4/output/gga-grounded-budget-results/checkpoints/sft-final'
    local_cert=json.loads((checkpoint/'checkpoint.json').read_text())
    for name,digest in local_cert['files_sha256'].items():
        if hashlib.sha256((checkpoint/name).read_bytes()).hexdigest()!=digest:raise ValueError('local policy1110 checkpoint differs')
    policy=json.loads((checkpoint/'policy.json').read_text())
    if policy['policy_version']!=1110:raise ValueError('not policy1110')
    source_manifest=OUT/'source-checkpoint/verified-source-checkpoint.json'
    cert=json.loads(source_manifest.read_text())
    for name in ['policy.json','adapter/adapter_model.safetensors']:
        if cert['files_sha256'][name]!=local_cert['files_sha256'][name]:
            raise ValueError('Kaggle source policy1110 weights differ from recovered local policy')
    source_manifest_sha=hashlib.sha256(source_manifest.read_bytes()).hexdigest()
    perception_hash=hashlib.sha256((ROOT/'.tools/perception/linux-input/perception-input.json').read_bytes()).hexdigest()
    model='/kaggle/input/models/qwen-lm/qwen-3-vl/transformers/4b-thinking/1'
    cells=[]
    for cell in original['cells']:
        text=''.join(cell['source']);value=copy.deepcopy(cell)
        if cell['cell_type']=='code':value.update(execution_count=None,outputs=[])
        if cell['cell_type']=='code' and text.startswith('from pathlib import Path'):
            text='import time\nSESSION_START=time.time()\n'+text
            text=text.replace("USE_GPUS = 2", "USE_GPUS = 1")
            text=text.replace("MAX_SECONDS = 5*3600", "MAX_SECONDS = 11*3600")
            text=text.replace('MODEL_DIR = None', 'MODEL_DIR = '+repr(model))
            value=code(text+'\nCPU_PREFLIGHT_ONLY = False\n')
            cells.append(value)
            cells.append(code(''.join(old['cells'][2]['source'])))
            continue
        if cell['cell_type']=='code' and text.startswith('SOURCES = '):
            sources={n:(ROOT/'kaggle'/n).read_text(encoding='utf-8') for n in CONTROLLERS}
            value=code('SOURCES = '+repr(sources)+"\nfor name,content in SOURCES.items():\n    (CONTROL/name).write_text(content,encoding='utf-8')\nsys.path.insert(0,str(CONTROL))\n")
            cells.append(value);cells.append(code(''.join(old['cells'][4]['source'])))
            continue
        if cell['cell_type']=='code' and text.startswith('CFG = '):
            pin={"files_sha256":cert['files_sha256'],"policy_version":1110,
                 "policy_trainable_sha256":policy['trainable_sha256'],
                 "source_checkpoint_sha256":source_manifest_sha}
            setup="""
import hashlib
CHECKPOINT_PIN = __PIN__
expected_policy_sha=CHECKPOINT_PIN['files_sha256']['policy.json']
matches=[p.parent for p in INPUT_ROOT.rglob('policy.json')
         if (p.parent/'checkpoint.json').is_file() and hashlib.sha256(p.read_bytes()).hexdigest()==expected_policy_sha]
assert len(matches)==1, f'Expected exactly one complete policy1110 checkpoint: {matches}'
INITIAL_CHECKPOINT=matches[0]
assert hashlib.sha256((INITIAL_CHECKPOINT/'checkpoint.json').read_bytes()).hexdigest()==CHECKPOINT_PIN['source_checkpoint_sha256']
for name,expected in CHECKPOINT_PIN['files_sha256'].items():
    path=INITIAL_CHECKPOINT/name
    assert path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest()==expected, f'Policy1110 file mismatch: {name}'
assert json.loads((INITIAL_CHECKPOINT/'policy.json').read_text())['policy_version']==1110
perception=[p for p in INPUT_ROOT.rglob('perception-input.json')
            if hashlib.sha256(p.read_bytes()).hexdigest()==__PERCEPTION__]
assert len(perception)==1, 'Attach the verified gga-perception-offline-v1 Input'
CFG=json.loads((BUNDLE_ROOT/'config/sft-ui-expansion.template.json').read_text())
import torch
if CPU_PREFLIGHT_ONLY:
    NPROC=1
else:
    assert torch.cuda.is_available(), 'RTX Pro 6000 GPU required'
    NPROC=min(USE_GPUS,torch.cuda.device_count())
    assert NPROC==1
    gpu_name=torch.cuda.get_device_name(0)
    assert 'RTX PRO 6000' in gpu_name.upper(),gpu_name
    print('GPU',gpu_name,torch.ones(1,device='cuda:0').item())
CFG.update(model=str(Path(MODEL_DIR).resolve()),model_revision='kaggle:qwen-lm/qwen-3-vl/Transformers/4b-thinking/1',
           world_size=NPROC,cycles=0,max_seconds=MAX_SECONDS,session_deadline_unix=SESSION_START+MAX_SECONDS,
           training_stage='sft_eval',sft_data=str(SFT_DATA),warmup_epochs=SFT_EPOCHS,
           reference_kind='base',reference_checkpoint=None,initial_checkpoint=str(INITIAL_CHECKPOINT),
           initialization='checkpoint',evaluate_before_sft=True,evaluation_inference_only=True,
           input_root=str(INPUT_ROOT),perception_manifest_sha256=__PERCEPTION__,
           eval_seeds=[2675001,2675002],eval_sampling_seed=2679000,
           max_tokens=192,evaluation_reserve_seconds=7800)
CFG['rollout']['save_rollout_tensors']=False
CFG['rollout']['runtime']['max_tokens']=192
assert len(CFG['train_games'])==37 and len(CFG['eval_games'])==38
assert len(set(CFG['eval_games']))==38
if not CPU_PREFLIGHT_ONLY:
    from train_multigame import load_data
    training_rows,_=load_data(SFT_DATA)
    assert set(r['game'] for r in training_rows)==set(CFG['train_games'])
    assert not set(r.get('seed') for r in training_rows)&set(CFG['eval_seeds'])
CONFIG=CONTROL/'game_pipeline.json'
CONFIG.write_text(json.dumps(CFG,indent=2))
from pipeline_common import preflight
print(json.dumps(preflight(RUNTIME,CFG),ensure_ascii=False,indent=2))
SCRIPT=CONTROL/'game_pipeline.py'
ARGS=['--config',str(CONFIG),'--runtime',str(RUNTIME),'--out',str(OUTPUT)]
if RESUME_CHECKPOINT:ARGS+=['--resume',str(RESUME_CHECKPOINT)]
print('PLAN',{'initial_policy':1110,'train_games':37,'eval_games':38,'seeds':CFG['eval_seeds'],
              'before_episodes':76,'after_episodes':76,'epochs':SFT_EPOCHS,'ppo':False,
              'session_limit_hours':MAX_SECONDS/3600,'cpu_preflight_only':CPU_PREFLIGHT_ONLY})
""".replace('__PIN__',repr(pin)).replace('__PERCEPTION__',repr(perception_hash))
            value=code(setup)
        elif cell['cell_type']=='code' and text.startswith('SFT_DATA='):
            value=code(text.replace("if TRAINING_STAGE in {'sft_eval','sft_ppo'}:","if not CPU_PREFLIGHT_ONLY and TRAINING_STAGE in {'sft_eval','sft_ppo'}:"))
        elif cell['cell_type']=='code' and text.startswith('import shlex'):
            value=code("if CPU_PREFLIGHT_ONLY:\n    print('CPU_PREFLIGHT_COMPLETE: native environments checked; no model loading or training')\nelse:\n"+'\n'.join('    '+line for line in text.splitlines())+'\n')
        elif cell['cell_type']=='code' and text.startswith('from IPython.display'):
            value=code("from IPython.display import display,FileLink\nfor name in ['status.json','sft-progress.json','analysis.md']:\n    p=OUTPUT/name\n    if p.exists():print(name,p.read_text())\nfor name in ['analysis.html','comparison.json','pre-sft.json','sft-eval.json']:\n    p=OUTPUT/name\n    if p.exists():display(FileLink(str(p)))\n")
        elif cell['cell_type']=='markdown' and text.startswith('# UI 교정'):
            value['source']=("# 정책1110: 전체 게임 평가 → SFT → 같은 게임 재평가\n\n"
                "Internet OFF / RTX Pro 6000. 검증된 정책1110 adapter에서 시작하며 fresh 모델로 대체하지 않습니다. "
                "전체38게임×동일2시드, 동일 실시간 예산·샘플링·하네스로 학습 전후152판을 비교합니다. "
                "37게임의 전체 지도 자료를 함께 SFT2epoch 학습하고 PPO는 실행하지 않습니다. "
                "최대11시간, 마지막 평가용2시간10분을 확보하며 체크포인트와 중단 위치를 보존합니다. "
                "점수 판독 실패를0점으로 바꾸지 않습니다. 공식 Kaggle 점수가 아닙니다.\n").splitlines(keepends=True)
        cells.append(value)
    nb={**original,'cells':cells}
    for index,cell in enumerate(cells):
        cell['id']='ui-policy1110-'+str(index)
        if cell['cell_type']=='code':compile(''.join(cell['source']),str(index),'exec')
    metadata=json.loads((OUT/'previous-budget/kernel-metadata.json').read_text())
    metadata.pop('id_no',None)
    metadata.update(id='dannyahn/gga-ui-expansion-policy1110-sft',title='GGA UI Expansion Policy1110 SFT',
        code_file='ui-expansion-policy1110.ipynb',enable_gpu=True,enable_internet=False,
        dataset_sources=['dannyahn/gga-ui-expansion-training-v1','dannyahn/bitsandbytes','dannyahn/gga-data',
            'dannyahn/gga-grounded-resume-387257053','dannyahn/gga-loss-audit-wheels-v1','dannyahn/gga-perception-offline-v1','dannyahn/playwright'],
        machine_shape='NvidiaRtxPro6000')
    for variant in ['deploy','cpu-preflight']:
        folder=OUT/variant;folder.mkdir(parents=True,exist_ok=True)
        version=copy.deepcopy(nb);meta=copy.deepcopy(metadata)
        if variant=='cpu-preflight':
            meta.update(id='dannyahn/gga-ui-expansion-cpu-preflight',title='GGA UI Expansion CPU Preflight',enable_gpu=False)
            meta.pop('machine_shape',None)
            for cell in version['cells']:
                cell['source']=[line.replace('CPU_PREFLIGHT_ONLY = False','CPU_PREFLIGHT_ONLY = True') for line in cell['source']]
        (folder/'ui-expansion-policy1110.ipynb').write_text(json.dumps(version,ensure_ascii=False,indent=1)+'\n',encoding='utf-8')
        (folder/'kernel-metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
    (ROOT/'kaggle/ui_expansion_learning.ipynb').write_text(json.dumps(nb,ensure_ascii=False,indent=1)+'\n',encoding='utf-8')
    # Keep the legacy template's embedded code current while preserving its
    # separate user settings and all non-source cells.
    legacy_path=ROOT/'kaggle/game_learning_pipeline.ipynb'
    legacy=json.loads(legacy_path.read_text(encoding='utf-8'))
    embedded=next(c for c in cells if ''.join(c['source']).startswith('SOURCES = '))
    for cell in legacy['cells']:
        if ''.join(cell['source']).startswith('SOURCES = '):
            cell['source']=copy.deepcopy(embedded['source']);cell.update(outputs=[],execution_count=None)
    legacy_path.write_text(json.dumps(legacy,ensure_ascii=False,indent=1)+'\n',encoding='utf-8')
    plan={'kernel':metadata['id'],'dataset':'dannyahn/gga-ui-expansion-training-v1','initial_policy':1110,
          'checkpoint_files_sha256':cert['files_sha256'],'eval_games':38,'train_games':37,'eval_seeds':[2675001,2675002],
          'before_episodes':76,'after_episodes':76,'epochs':2,'max_seconds':39600,'evaluation_reserve_seconds':7800,
          'gpu':'RTX Pro 6000','internet':False,'ppo':False,'training_started':False}
    (OUT/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    print(json.dumps({k:v for k,v in plan.items() if k!='checkpoint_files_sha256'}))


if __name__=='__main__':prepare()
