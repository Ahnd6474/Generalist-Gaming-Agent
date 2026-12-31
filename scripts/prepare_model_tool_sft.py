"""Pin model-generated tool interventions without changing the old deployment."""
import ast
import copy
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
PRIOR=ROOT/'.tools/branch-sft-recovery-v1'
OUT=ROOT/'.tools/model-tool-branch-v1'
KERNEL='flowkite/gga-model-tool-branch-sft'
CHANGED=['model_candidates.py','tool_curriculum.py','grounded_collection.py','branch_sft_cycle.py',
         'branch_rollout.py','policy_continuation.py','collection_efficiency.py','branch_reuse.py','model_demonstrations.py']


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def build(out=OUT,*,reuse_certificate=None,kernel=KERNEL,efficient=False):
    out=Path(out).resolve()
    if not out.is_relative_to(ROOT/'.tools'):raise ValueError('project .tools required')
    original=json.loads((PRIOR/'deployment.json').read_text(encoding='utf-8'))
    old=original['config'];cfg=copy.deepcopy(old)
    cfg['train_games']+=['general_memory_v1','general_maze_v1']
    cfg['collection_optimization'].update(candidate_mode='model-diverse',candidates=6,policy_draws=0,
        candidate_retry_budget=2,candidate_max_tokens=192,tool_curriculum=True,paired_screening=False)
    cfg['branch'].update(candidates=6,nodes_per_episode=2,horizon_seconds=40,train_seconds=105)
    cfg['collection_budget'].update(max_validation_episodes=8,max_validation_seconds=1800)
    cfg['dataset']['train_gate'].update(min_tool_chains=4,min_tool_chain_games=2)
    cfg['dataset']['validation_gate'].update(min_tool_chains=1,min_tool_chain_games=1)
    cfg['comparison_label']='모델 생성 후보·도구 행동열 SFT 전후'
    cfg['collector_protocol']='model-diverse-candidates-v1/public-tool-chain-v1'
    if reuse_certificate:
        cfg.update(reuse_certificate=reuse_certificate,reuse_archive_sha256=reuse_certificate['reuse_archive_sha256'],
                   reuse_source_identity=reuse_certificate['source'])
        cfg['collection_optimization'].update(abort_invalid_baseline=True,exclude_information_free_queries=True)
    if efficient:
        cfg.update(sft_supervision_mode='verified-demonstrations-and-paired-corrections',
            validation_collection='model-demonstrations',
            validation_demonstration_games=['general_target_v1','general_memory_v1','diverse_catch_falling_v1','general_pong_v1'],
            validation_demonstration_phases=['observe','delegate'],validation_demonstration_seconds=60,
            validation_demonstration_wall_seconds=1200,demonstration_min_gain=.05)
        cfg['collection_budget']['min_new_root_corrections']=0
        cfg['collection_optimization'].update(candidates=4,candidate_plan='compact-diverse',
            paired_screening=True,stream_positive_suffixes=True)
        cfg['dataset']['train_gate']['min_root_corrections']=2
        cfg['dataset']['validation_gate']['min_root_corrections']=0
    import sys
    sys.path.insert(0,str(ROOT/'kaggle'))
    from branch_sft_cycle import validate_config
    validate_config(cfg)
    nb=json.loads((PRIOR/'deploy/branch-recovery.ipynb').read_text(encoding='utf-8'))
    if sha(PRIOR/'deploy/branch-recovery.ipynb')!=original['notebook_sha256']:raise ValueError('pinned previous notebook differs')
    for cell in nb['cells']:
        if cell['cell_type']!='code':continue
        text=''.join(cell['source'])
        if text.startswith('SOURCES = '):
            sources=ast.literal_eval(text.splitlines()[0].split(' = ',1)[1])
            for name in CHANGED:sources[name]=(ROOT/'kaggle'/name).read_text(encoding='utf-8')
            text='SOURCES = '+repr(sources)+'\n'+text.split('\n',1)[1]
        if cell.get('id')=='branch-sft-config':
            anchor='CFG='+repr(old)
            if text.count(anchor)!=1:raise ValueError('pinned config anchor differs')
            text=text.replace(anchor,'CFG='+repr(cfg))
        text=text.replace('/kaggle/working/gga-branch-recovery-results','/kaggle/working/gga-model-tool-results')
        compile(text,cell.get('id','cell'),'exec');cell['source']=text.splitlines(keepends=True)
        cell['outputs']=[];cell['execution_count']=None
    nb['cells'][0]['source']=['# 모델 후보 → 공개 결과 기반 도구 행동열 → SFT → 실제 38게임 평가\n',
        '정책1110이 공개 화면을 보고 직접 후보를 만듭니다. 직접 입력 기준안과 관찰·실험·검증·메모·실행 대안을 비교합니다. '
        '후속 플레이도 같은 동결 모델이 담당하고 수집 전용 순서 안내를 사용합니다. 그 안내는 SFT 입력과 평가에서 제거합니다. '
        '실제 입력 확인·공개 결과와 native 성과가 있는 자료만 학습하며 도구 횟수에는 보상을 주지 않습니다. '
        '8종 집중 교정·37종 성공 시연 복습·38종×2시드 평가입니다. PPO는 실행하지 않습니다. RTX Pro6000 / Internet OFF / 최대11시간.\n']
    if efficient:nb['cells'][0]['source']+=['\n효율화 구성: 보존한 점수 진행 시연과 대응 비교 교정 정답을 출처별로 구분해 SFT합니다. '
        '검증은 독립 시드의 같은 모델 플레이로 수집하며 후보별12회 비교를 요구하지 않습니다. '
        '강한 분기 정답 수를 부풀리지 않으며, 실제38게임 평가는 수집 안내 없이 실행합니다.\n']
    deploy=out/'deploy';deploy.mkdir(parents=True,exist_ok=True)
    target=deploy/'model-tool-sft.ipynb'
    target.write_text(json.dumps(nb,ensure_ascii=False,indent=1)+'\n',encoding='utf-8')
    (ROOT/'kaggle/model_tool_branch_sft.ipynb').write_bytes(target.read_bytes())
    meta=json.loads((PRIOR/'deploy/kernel-metadata.json').read_text())
    meta.update(id=kernel,title='GGA Efficient Model SFT' if efficient else 'GGA Model Tool Replay SFT' if kernel!=KERNEL else 'GGA Model Tool Branch SFT',code_file=target.name)
    if reuse_certificate:
        prior_dataset=old['reuse_certificate']['snapshot_dataset']
        meta['dataset_sources']=[d for d in meta['dataset_sources'] if d!=prior_dataset]
        meta['dataset_sources'].append(reuse_certificate['snapshot_dataset'])
    (deploy/'kernel-metadata.json').write_text(json.dumps(meta,indent=2)+'\n',encoding='utf-8')
    report={'kernel':kernel,'notebook_sha256':sha(target),'config':cfg,
            'source_files_sha256':{n:sha(ROOT/'kaggle'/n) for n in CHANGED},
            'preserved_prior_notebook_sha256':original['notebook_sha256'],'ppo_enabled':False,
            'candidate_origin':'same frozen model, capability-conditioned; off-policy SFT only',
            'human_demonstrations_collected':0}
    (out/'deployment.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print('MODEL_TOOL_SFT_PREPARED',kernel,report['notebook_sha256'])
    return report


if __name__=='__main__':
    import sys
    sys.path[:0]=[str(ROOT/'kaggle'),str(ROOT)]
    build()
