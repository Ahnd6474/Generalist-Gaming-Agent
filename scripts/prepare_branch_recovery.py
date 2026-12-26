"""Build a pinned-output continuation: capped validation, repaired proposals, SFT."""
import argparse
import ast
import copy
import hashlib
import json
from pathlib import Path
import zipfile

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'.tools/branch-sft-round-v1'
OUT=ROOT/'.tools/branch-sft-recovery-v1'
KERNEL='flowkite/gga-branch-recovery-sft'
SOURCE_KERNEL='flowkite/gga-failure-branch-sft/2'
CHANGED={'branch_sft_cycle.py','grounded_collection.py','grounded_candidates.py','branch_timing.py',
         'branch_rollout.py','branch_diagnostics.py','branch_reuse.py','training_clock.py','clock_validation.py',
         'policy_continuation.py','collection_efficiency.py'}


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def source_config():
    nb=json.loads((SOURCE/'deploy/branch-sft.ipynb').read_text(encoding='utf-8'))
    cell=next(c for c in nb['cells'] if c.get('id')=='branch-sft-config')
    tree=ast.parse(''.join(cell['source']))
    cfg=next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign)
             and any(isinstance(t,ast.Name) and t.id=='CFG' for t in n.targets))
    return nb,cfg


def build(certificate,*,out=OUT,publish=True):
    out=Path(out).resolve()
    if not out.is_relative_to(ROOT/'.tools'):raise ValueError('project tools output required')
    out.mkdir(parents=True,exist_ok=True)
    nb,base=source_config();cfg=copy.deepcopy(base)
    cfg.update(reuse_before_evaluation=True,reuse_source_identity=SOURCE_KERNEL,reuse_certificate=certificate,
        collection_budget={'max_validation_episodes':6,'max_validation_seconds':900,'min_new_root_corrections':4})
    if certificate.get('reuse_archive_sha256'):cfg['reuse_archive_sha256']=certificate['reuse_archive_sha256']
    cfg['branch_train_seeds']=list(range(2781001,2781013))
    cfg['train_seeds']=list(cfg['branch_train_seeds'])
    cfg['collection_optimization'].update(candidates=4,policy_draws=0,continuation='policy',training_clock_rate=3,
        fast_clock_verified_games=['independent_hextris_v1','general_pong_v1','general_target_v1','diverse_catch_falling_v1'])
    for cell in nb['cells']:
        if cell['cell_type']!='code':continue
        text=''.join(cell['source'])
        if text.startswith('SOURCES = '):
            sources=ast.literal_eval(text.splitlines()[0].split(' = ',1)[1])
            for name in CHANGED:sources[name]=(ROOT/'kaggle'/name).read_text(encoding='utf-8')
            text='SOURCES = '+repr(sources)+'\n'+text.split('\n',1)[1]
        if cell.get('id')=='branch-sft-config':
            text=text.replace('CFG='+repr(base),'CFG='+repr(cfg))
            anchor="CONFIG=CONTROL/'branch-sft.json';CONFIG.write_text(json.dumps(CFG,indent=2))"
            replacement="""prior=[p.parent for p in INPUT_ROOT.rglob('before.json')
       if sha(p)==CFG['reuse_certificate']['files_sha256']['before.json']
       and (p.parent/'correction-train.json').is_file()]
if not prior and CFG.get('reuse_archive_sha256'):
    archives=[p for p in INPUT_ROOT.rglob('branch-policy-reuse.zip') if sha(p)==CFG['reuse_archive_sha256']]
    assert len(archives)==1,'Attach verified branch record snapshot'
    prior_root=unpack(archives[0],WORK/'prior-branch-records')
    prior=[p.parent for p in prior_root.rglob('before.json')
           if sha(p)==CFG['reuse_certificate']['files_sha256']['before.json']]
assert len(prior)==1,'Attach pinned flowkite/gga-failure-branch-sft/2 outputs'
CFG['reuse_collection']=str(prior[0])
for name,expected in CFG['reuse_certificate']['files_sha256'].items():
    assert sha(prior[0]/name)==expected,'Prior output differs: '+name
CONFIG=CONTROL/'branch-sft.json';CONFIG.write_text(json.dumps(CFG,indent=2))"""
            if text.count(anchor)!=1:raise ValueError('configuration anchor changed')
            text=text.replace(anchor,replacement)
        text=text.replace('/kaggle/working/gga-branch-sft-results','/kaggle/working/gga-branch-recovery-results')
        compile(text,cell.get('id','cell'),'exec');cell['source']=text.splitlines(keepends=True)
        cell['outputs']=[];cell['execution_count']=None
    nb['cells'][0]['source']=['# 기존 분기 기록 재사용 → 후보·예산 교정 → SFT → 전체 게임 비교\n',
        '정책1110의 사실 궤적·76판 기준 평가를 재사용합니다. 후보 이후에도 같은 동결 모델이 직접 플레이합니다. '
        '과거 규칙 교사 기반 분기 정답은 새 학습·검증 정답 수에서 제외합니다. '
        '검증은 통과 즉시 중단하고 최대6에피소드·15분입니다. '
        '학습용 가속은 정확한 화면·점수 검사를 통과한 게임에만 적용합니다. '
        '같은 문맥의 두 대응 개선 검증과 기존 품질 문턱을 유지합니다. PPO는 보류합니다.\n']
    deploy=out/'deploy';deploy.mkdir(exist_ok=True)
    (deploy/'branch-recovery.ipynb').write_text(json.dumps(nb,ensure_ascii=False,indent=1)+'\n',encoding='utf-8')
    if publish:(ROOT/'kaggle/branch_recovery_sft.ipynb').write_text(json.dumps(nb,ensure_ascii=False,indent=1)+'\n',encoding='utf-8')
    meta=json.loads((SOURCE/'deploy/kernel-metadata.json').read_text())
    meta.update(id=KERNEL,title='GGA Branch Recovery SFT',code_file='branch-recovery.ipynb',kernel_sources=[SOURCE_KERNEL])
    if certificate.get('snapshot_dataset'):
        meta['kernel_sources']=[]
        meta['dataset_sources'].append(certificate['snapshot_dataset'])
    (deploy/'kernel-metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
    result={'kernel':KERNEL,'source':SOURCE_KERNEL,'notebook_sha256':sha(deploy/'branch-recovery.ipynb'),
        'source_files_sha256':{name:sha(ROOT/'kaggle'/name) for name in sorted(CHANGED)},
        'config':cfg,'ppo_enabled':False}
    (out/'deployment.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print('BRANCH_RECOVERY_PREPARED',json.dumps({k:v for k,v in result.items() if k not in {'config','source_files_sha256'}}))
    return result


def retrieve_certificate(api):
    from scripts.fetch_ui_training_result import fetch
    out=OUT/'source';out.mkdir(parents=True,exist_ok=True)
    state=json.loads(str(api.kernels_status(SOURCE_KERNEL)))
    cancel=OUT/'source-cancel-receipt.json'
    stopped=state.get('status') in {'CANCEL_ACKNOWLEDGED','CANCELLED','CANCELED','ERROR'}
    if state.get('status')!='COMPLETE' and not (cancel.is_file() and stopped):
        raise RuntimeError('source output not published; retain running source')
    names=['before.json','correction-train.json','correction-validation.json','collection-summary.json','status.json','environment.json']
    for name in names:
        fetch(api,'flowkite',2,name,out/name,slug='gga-failure-branch-sft',prefix='gga-branch-sft-results/')
    _,cfg=source_config()
    certificate={'source':SOURCE_KERNEL,'initial_trainable_sha256':cfg['initial_trainable_sha256'],
        'eval_seeds':cfg['eval_seeds'],'files_sha256':{name:sha(out/name) for name in names},
        'source_config_sha256':hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest(),
        'before_evaluation_scope':'same requested RTX Pro6000, pinned runtime, evaluation harness, seeds and sampling; separate session wall latency can differ'}
    (out/'reuse-certificate.json').write_text(json.dumps(certificate,indent=2)+'\n')
    return certificate


def snapshot_from_backup():
    """Repackage only preserved JSON prefixes/labels; retain the full ZIP too."""
    proof=json.loads((OUT/'source-backup.json').read_text())
    archive=Path(proof['archive']).resolve()
    if not archive.is_relative_to(OUT.resolve()) or sha(archive)!=proof['sha256'] or not proof['zip_crc_verified']:
        raise ValueError('source backup differs from verified archive')
    _,cfg=source_config();out=OUT/'source';out.mkdir(exist_ok=True)
    required=['before.json','correction-train.json','correction-validation.json','collection-summary.json','status.json','environment.json']
    selected=[]
    with zipfile.ZipFile(archive) as source:
        prefix='gga-branch-sft-results/'
        for name in source.namelist():
            if not name.startswith(prefix):continue
            relative=name[len(prefix):]
            if relative not in required and not (relative.startswith('collection/') and relative.endswith('/factual.json')):continue
            target=(out/relative).resolve()
            if not target.is_relative_to(out.resolve()):raise ValueError('unsafe archived prefix path')
            target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(source.read(name));selected.append(relative)
    if not set(required)<=set(selected):raise ValueError('missing required preserved reports')
    facts=[name for name in selected if name.endswith('/factual.json')]
    if len(facts)!=proof['factual_records']:raise ValueError('preserved factual count differs')
    before=json.loads((out/'before.json').read_text())
    expected={(game,seed) for game in cfg['eval_games'] for seed in cfg['eval_seeds']}
    if len(before)!=len(expected) or {(r['game'],r['seed']) for r in before}!=expected:
        raise ValueError('preserved before evaluation is incomplete')
    weights=cfg['initial_trainable_sha256']
    for name in facts:
        item=json.loads((out/name).read_text())
        if item['version']!=1110 or item.get('source','policy')!='policy':raise ValueError('wrong factual policy')
        parts=name.split('/')
        if len(parts)!=5 or parts[1] not in {'train','validation'} or parts[2] not in cfg['train_games']:
            raise ValueError('unexpected preserved factual path')
        seeds=cfg['branch_train_seeds'] if parts[1]=='train' else cfg['branch_validation_seeds']
        allowed={base+cfg['train_games'].index(parts[2])*100 for base in seeds}
        if item['game']!=parts[2] or item['seed']!=int(parts[3]) or item['seed'] not in allowed:
            raise ValueError('preserved factual path/seed mismatch')
    upload=OUT/'reuse-upload';upload.mkdir(exist_ok=True)
    portable=upload/'branch-policy-reuse.zip'
    with zipfile.ZipFile(portable,'w',zipfile.ZIP_DEFLATED,compresslevel=1) as destination:
        for name in sorted(selected):destination.write(out/name,name)
    dataset='flowkite/gga-policy-branch-reuse-v1'
    metadata={'id':dataset,'title':'GGA Policy Branch Reuse V1','licenses':[{'name':'other'}],
        'description':'Private preserved policy1110 factual trajectories and before evaluation from session388064506. Legacy teacher labels are preserved but excluded from new policy labels.'}
    (upload/'dataset-metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    certificate={'source':SOURCE_KERNEL,'session_id':388064506,'initial_trainable_sha256':weights,
        'eval_seeds':cfg['eval_seeds'],'files_sha256':{name:sha(out/name) for name in sorted(selected)},
        'snapshot_dataset':dataset,'reuse_archive_sha256':sha(portable),'factual_records':len(facts),
        'source_backup_sha256':proof['sha256'],'backup_scope':proof.get('scope','complete source output archive'),
        'before_evaluation_scope':'same policy/runtime/evaluation seeds; separate session latency can vary'}
    (out/'reuse-certificate.json').write_text(json.dumps(certificate,indent=2)+'\n')
    print('SOURCE_SNAPSHOT_READY',json.dumps({'factual_records':len(facts),'files':len(selected),'zip_bytes':portable.stat().st_size}),flush=True)
    return certificate


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--retrieve',action='store_true');args=p.parse_args()
    if args.retrieve:
        from scripts.kaggle_identity import api_for
        cert=retrieve_certificate(api_for('flowkite'))
    else:cert=json.loads((OUT/'source/reuse-certificate.json').read_text())
    build(cert)
