"""Prepare the authorized11-hour offline SFT->PPO Kaggle session."""
from __future__ import annotations

import json
import hashlib
from pathlib import Path

from scripts.build_game_pipeline import CONTROLLERS,ROOT


def prepare(refresh=False):
    root=ROOT/'.tools/kaggle-gga-v1'
    deploy=root/'deploy-v4-longtrain'
    deploy.mkdir(exist_ok=True)
    if any(deploy.iterdir()) and not refresh:raise FileExistsError('deployment already contains files')
    nb=json.loads((root/'deploy-v3/gga-v1.ipynb').read_text(encoding='utf-8'))
    nb['cells'][0]['source']=['# GGA V1 · 정책258에서11시간 SFT + PPO\n',
        '\nQwen3-VL-4B-Thinking / RTX Pro 6000 / Internet OFF. 기존 정책258에서 시작합니다.\n',
        '15게임의 검증된 지도 자료를 모두 방문해1epoch SFT하고,15게임×4후보의 실제 플레이 PPO로 이어갑니다. 마지막 약45분은 전체16게임 평가에 배정합니다.\n',
        'Cavebots와 평가 시드는 학습에 넣지 않습니다. off_line·Blarglike의 지도 자료는 시작 동작만입니다. 고정 reference는 실제 정책258입니다.\n']
    for cell in nb['cells']:
        text=''.join(cell['source'])
        text=text.replace('gga-v3-evaluation','gga-v4-longtrain').replace('gga-harness-v3-eval','gga-longtrain-results')
        text=text.replace('REFERENCE71','REFERENCE_CHECKPOINT')
        if text.startswith('from pathlib import Path'):
            text='import time\nSESSION_START=time.time()\n'+text
            substitutions={"TRAINING_STAGE = 'evaluate'":"TRAINING_STAGE = 'sft_ppo'",
                'SFT_EPOCHS = 0':'SFT_EPOCHS = 1','MAX_SECONDS = 4200':'MAX_SECONDS = 10*3600+45*60',
                'CYCLES = 1':'CYCLES = 12',"REFERENCE_KIND = 'base'":"REFERENCE_KIND = 'checkpoint'"}
            for old,new in substitutions.items():
                if old not in text:raise ValueError('deployment setup differs: '+old)
                text=text.replace(old,new)
        elif text.startswith('SOURCES ='):
            sources={n:(ROOT/'kaggle'/n).read_text(encoding='utf-8') for n in CONTROLLERS}
            text='SOURCES = '+repr(sources)+"\nfor name, content in SOURCES.items():\n    (CONTROL/name).write_text(content,encoding='utf-8')\nsys.path.insert(0,str(CONTROL))\n"
        elif text.startswith('EXPECTED_EVAL_ARCHIVE_SHA='):
            text+='\nREFERENCE_CHECKPOINT=INITIAL_CHECKPOINT # verified actual policy258\n'
        elif text.startswith('CFG ='):
            begin=text.index('CFG.update(evaluation_subset=')
            end=text.index('assert file_sha',begin)
            text=text[:begin]+'''CFG.update(agent_harness='tool_contract_v4',structured_decoding=True,max_tokens=192,
           model_revision='kaggle:'+BUNDLE['base_model_source'],evaluation_reserve_seconds=45*60,
           train_seed=1885000,sampling_seed=1887000,warmup_lr=1e-5,learning_rate=1e-6,
           reference_kind='checkpoint',reference_checkpoint=str(INITIAL_CHECKPOINT),
           reference_policy_version=258,
           reference_sha256=BUNDLE['files_sha256']['policy258/adapter/adapter_model.safetensors'],
           sft_replay_target=384,sft_replay_targets={'off_line':64,'blarglike':64},
           keep_recent_checkpoints=3,prune_consumed_rollout_tensors=True,
           evaluation_every_cycles=2,evaluate_on_pause=True,track_best_checkpoint=True,
           structured_ppo_preflight=True,max_update_calls_per_episode=8,
           session_deadline_unix=SESSION_START+11*3600-5*60)
'''+text[end:]
        elif text.startswith('SFT_DATA='):
            text=text.replace('add_replays=True','add_replays=False')
        elif cell['cell_type']=='markdown':
            if '## 평가 전용 실행' in text:text='## 지도 자료\n\n기존 정답과 새 학습 시드의 검증된 시연을 함께 사용합니다. off_line·Blarglike는 시작 동작만 지도합니다.\n'
            if '## 既存' in text or '## 기존 정책258' in text:
                text='## SFT → 실제 플레이 PPO → 전체 평가\n\nSFT 후 before 평가는 PPO의 기준입니다.2cycle마다 평가하고, 세션 마지막에도 전체16게임을 평가합니다. 원본 정책258은 Input에 보존합니다.\n'
        cell['source']=text.splitlines(keepends=True)
    # Remove the evaluation-only comparison that assumed every version stays258.
    nb['cells']=[c for c in nb['cells'] if not ''.join(c['source']).startswith('\nfrom collections import Counter\nbefore=')]
    data_proof=json.loads((ROOT/'.tools/longtrain-data-v1/preparation-final.json').read_text())
    selection='''
from multigame_data import find_data,unpack
from pipeline_common import sha as file_sha
inputs=list(INPUT_ROOT.rglob('longtrain-input.json'))
assert len(inputs)==1,f'long-training Input candidates: {inputs}'
TRAIN_DATA_ROOT=inputs[0].parent
roots=find_data(TRAIN_DATA_ROOT)
if not roots:
    archives=list(TRAIN_DATA_ROOT.rglob('longtrain-data.zip'))
    assert len(archives)==1
    assert file_sha(archives[0])==LONGTRAIN_EXPECTED['archive_sha256']
    TRAIN_DATA_ROOT=unpack(archives[0],WORK/'teacher-cache')
    roots=find_data(TRAIN_DATA_ROOT)
assert len(roots)==1 and file_sha(roots[0]/'manifest.json')==LONGTRAIN_EXPECTED['data_sha256']
DATA_INPUTS=[roots[0]]
ADD_TOOL_REPLAYS=False
print('VERIFIED_LONGTRAIN_DATA',LONGTRAIN_EXPECTED['rows'],'rows',len(LONGTRAIN_EXPECTED['games']),'games')
'''
    index=next(i for i,c in enumerate(nb['cells']) if ''.join(c['source']).startswith("SFT_DATA="))
    nb['cells'].insert(index,{'cell_type':'code','execution_count':None,'outputs':[],'metadata':{},
        'source':('LONGTRAIN_EXPECTED='+repr(data_proof)+'\n'+selection).splitlines(keepends=True)})
    packing='''
# Package only this output's resumable state, never credentials/base model/input caches.
import zipfile,hashlib,time
from pipeline_common import sha as file_sha
state=json.loads((OUTPUT/'status.json').read_text())
latest=json.loads((OUTPUT/'latest.json').read_text())
files=[p for p in OUTPUT.rglob('*') if p.is_file() and not p.is_symlink() and not p.name.endswith(('.partial','.lock'))]
resume=WORK.parent/'gga-longtrain-resume.zip'
temporary=resume.with_suffix('.zip.partial')
with zipfile.ZipFile(temporary,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
    for path in files:z.write(path,path.relative_to(OUTPUT).as_posix())
temporary.replace(resume)
session={'schema':'gga-longtrain-session-v1','state':state,'latest':latest,
         'archive':resume.name,'archive_sha256':file_sha(resume),'archive_bytes':resume.stat().st_size,
         'checkpoint':latest['checkpoint'],'resume_requires_original_inputs':True,
         'requested_wall_hours':11,'official_kaggle_score':False}
(WORK.parent/'gga-longtrain-session.json').write_text(json.dumps(session,indent=2)+'\\n')
print('RESUMABLE_SESSION_SAVED',json.dumps(session))
'''
    nb['cells'].append({'cell_type':'code','execution_count':None,'outputs':[],'metadata':{},'source':packing.splitlines(keepends=True)})
    for i,c in enumerate(nb['cells']):
        c['id']='gga-v4-longtrain-'+str(i)
        if c['cell_type']=='code':compile(''.join(c['source']),'longtrain cell '+str(i),'exec')
    output=deploy/'gga-v1.ipynb'
    output.write_text(json.dumps(nb,ensure_ascii=False,indent=1)+'\n',encoding='utf-8')
    metadata=json.loads((root/'published-v3/kernel-metadata.json').read_text())
    metadata.update(is_private=True,enable_internet=False,enable_gpu=True,machine_shape='NvidiaRtxPro6000')
    metadata['dataset_sources']=[*metadata['dataset_sources'],'dannyahn/gga-longtrain-data-v1/1']
    (deploy/'kernel-metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    proof={'notebook_sha256':hashlib.sha256(output.read_bytes()).hexdigest(),'requested_wall_hours':11,
           'sft_epochs':1,'initial_policy':258,'fixed_reference':258,'ppo_games':15,'candidates_per_game':4,
           'ppo_clip':.2,'ppo_epochs':2,'kl_beta':.02,'target_old_kl':.02,
           'teacher_rows':data_proof['rows'],'internet':False,'private':True,
           'base_model':'Qwen3-VL-4B-Thinking','final_evaluation_minutes':45,
           'controller_sha256':{n:hashlib.sha256(s.encode()).hexdigest() for n,s in sources.items()}}
    (root/'v4-longtrain-preparation.json').write_text(json.dumps(proof,indent=2)+'\n')
    return proof


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--refresh',action='store_true');args=p.parse_args()
    print(json.dumps(prepare(refresh=args.refresh),indent=2))
