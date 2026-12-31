"""Freeze policy1110, complete real-time repairs and private native MSE labels."""
import ast
import copy
import hashlib
import json
from pathlib import Path
import shutil
import sys
import zipfile

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from human_play.paths import configure_runtime
configure_runtime()
from human_sft_data import sha,inside,lines
from pipeline_common import dump

OUT=ROOT/'.tools/realtime-repair-sft-v1';COLLECTION=OUT/'collection'
BASE=ROOT/'.tools/goal-chain-sft-v1'
KERNEL='flowkite/gga-realtime-native-mse-sft';DATASET='flowkite/gga-realtime-native-mse-input-v1'
CHANGED=['game_outcome_cycle.py','goal_chain_data.py','goal_chain_metrics.py','realtime_repair_harness.py',
    'realtime_repair_cycle.py','realtime_repair_data.py','realtime_repair_metrics.py','restored_point_head.py','target_motion_mse.py']


def curate_correction_holdout(stage):
    """Keep collection immutable; exclude held-out rows sharing any train pixels."""
    from collections import Counter
    root=stage/'correction';spec=json.loads((root/'manifest.json').read_text())
    train=lines(root/'train.jsonl');validation=lines(root/'validation.jsonl')
    def images(row):
        return {spec['files_sha256'][p['path']] for m in row['messages'] if isinstance(m['content'],list)
            for p in m['content'] if p['type']=='image'}
    retention=json.loads((ROOT/'.tools/ui-expansion-training-v1/data/manifest.json').read_text())
    training=set().union(*(images(r) for r in train))
    training.update(d for name,d in retention['files_sha256'].items() if name.startswith('images/'))
    removed=[r for r in validation if images(r)&training]
    kept=[r for r in validation if not images(r)&training]
    if not kept or {r['game'] for r in kept}!={r['game'] for r in validation}:raise ValueError('holdout curation removes game coverage')
    audit=stage/'holdout-curation';audit.mkdir(exist_ok=True)
    dump(audit/'source-manifest.json',spec)
    dump(audit/'excluded-rows.json',{'reason':'any screenshot SHA shared with correction/retention training',
        'rows':removed,'not_used_for_training_or_validation':True})
    (root/'validation.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in kept),encoding='utf-8')
    spec['validation_rows']=len(kept);spec['validation_games']=dict(Counter(r['game'] for r in kept))
    spec['files_sha256']['validation.jsonl']=sha(root/'validation.jsonl')
    spec['validation_overlap_excluded']=len(removed)
    dump(root/'manifest.json',spec)
    return {'excluded':len(removed),'kept':len(kept)}


def add_head_data(stage):
    root=stage/'head-data';root.mkdir();(root/'images').mkdir();result={}
    for split in ['train','validation']:
        selected=[]
        for source in [BASE/'input/correction',stage/'correction']:
            for row in lines(source/(split+'.jsonl')):
                proof=row.get('execution_proof',{});target=row['target']
                if row['game']!='general_tower_v2' or target.get('name')!='click' or proof.get('physical_tool')!='click':continue
                if proof['native_after']['details']['towers']<=proof['native_before']['details']['towers']:continue
                if any(target['args'][k]!=proof['physical_params'][k] for k in ['x','y']):continue
                value=copy.deepcopy(row);value['head_placement_verified']=True
                for m in value['messages']:
                    if not isinstance(m['content'],list):continue
                    for part in m['content']:
                        if part['type']=='image':
                            src=inside(source,part['path']);dest=root/part['path']
                            if not dest.exists():shutil.copyfile(src,dest)
                            elif sha(src)!=sha(dest):raise ValueError('head image path collision')
                selected.append(value)
        result[split]=selected
    def images(row):return {part['path'] for m in row['messages'] if isinstance(m['content'],list) for part in m['content'] if part['type']=='image'}
    training=set().union(*(images(r) for r in result['train']))
    result['validation']=[r for r in result['validation'] if not images(r)&training]
    for split,rows in result.items():(root/(split+'.jsonl')).write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf-8')
    dump(root/'manifest.json',{'schema':'gga-real-placement-mse-v1','rows':len(result['train']),
        'validation_rows':len(result['validation']),'labels':'actually executed successful placement xy, continuous normalized coordinates'})


def prepare():
    if (OUT/'deployment.json').exists():raise FileExistsError('preserve pinned deployment')
    spec=json.loads((COLLECTION/'manifest.json').read_text());episodes=spec['episodes']
    expected={('general_tower_v2','train'):8,('general_tower_v2','validation'):4,('general_target_v1','train'):12,('general_target_v1','validation'):4}
    for key,n in expected.items():
        rows=[e for e in episodes if (e['game'],e['split'])==key]
        if len(rows)!=n:raise ValueError('planned episodes incomplete: '+str(key))
        if key[0]=='general_tower_v2' and not all(e['accepted'] for e in rows):raise ValueError('Tower repair goal failed')
        if key[0]=='general_target_v1' and not all(e['full_target_round'] and e['final']['state']=='terminal' and e['round_duration_s']>=28.5 for e in rows):raise ValueError('Target full real-time30s round missing')
        if key[0]=='general_target_v1' and sum(e['accepted'] for e in rows)<n//2:raise ValueError('insufficient verified Target correction episodes')
    lock=json.loads((COLLECTION/'collection-lock.json').read_text())
    for key,name in [('collector_sha256','scripts/collect_realtime_repairs.py'),('teacher_sha256','kaggle/realtime_repair_teacher.py'),
        ('harness_sha256','kaggle/realtime_repair_harness.py'),('native_labels_sha256','kaggle/target_native_labels.py')]:
        if sha(ROOT/name)!=lock[key]:raise ValueError('collected source is not current pinned revision')
    stage=OUT/'input';stage.mkdir();correction=stage/'correction';correction.mkdir()
    for name,digest in spec['files_sha256'].items():
        src=inside(COLLECTION,name)
        if sha(src)!=digest:raise ValueError('collected correction changed')
        dest=correction/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(src,dest)
    shutil.copyfile(COLLECTION/'manifest.json',correction/'manifest.json');shutil.copyfile(COLLECTION/'collection-lock.json',stage/'collection-lock.json')
    curate_correction_holdout(stage)
    for name in ['selected-checkpoint','loss-validation']:shutil.copytree(BASE/'input'/name,stage/name)
    selection=json.loads((BASE/'selection.json').read_text());dump(stage/'selection.json',selection);dump(OUT/'selection.json',selection)
    cert=json.loads((stage/'selected-checkpoint/checkpoint.json').read_text())
    for name,digest in cert['files_sha256'].items():
        if sha(inside(stage/'selected-checkpoint',name))!=digest:raise ValueError('initial checkpoint file differs')
    initial=json.loads((stage/'selected-checkpoint/policy.json').read_text())
    if initial['policy_version']!=1110 or initial['trainable_sha256']!=selection['trainable_sha256']:raise ValueError('policy1110 initialization differs')
    add_head_data(stage)
    from scripts.build_target_motion_labels import build
    motion=build(COLLECTION,stage/'motion-data')
    if motion['rows']<128 or motion['validation_rows']<32:raise ValueError('dense native target MSE data insufficient')
    members={p.relative_to(stage).as_posix():sha(p) for p in stage.rglob('*') if p.is_file()}
    dump(stage/'outcome-input-manifest.json',{'schema':'gga-outcome-sft-input-v1','files_sha256':members,'ppo_enabled':False,
        'initial_policy':1110,'native_labels_only_in_training_targets':True,'source':'unpaused repairs + continuous native target truth'})
    upload=OUT/'upload';upload.mkdir();archive=upload/'realtime-repair-input.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for p in stage.rglob('*'):
            if p.is_file():z.write(p,p.relative_to(stage).as_posix())
    with zipfile.ZipFile(archive) as z:
        if z.testzip():raise ValueError('archive CRC failed')
        for name,digest in members.items():
            if hashlib.sha256(z.read(name)).hexdigest()!=digest:raise ValueError('archive member changed')
    dump(upload/'dataset-metadata.json',{'id':DATASET,'title':'GGA Realtime Native MSE Input v1','licenses':[{'name':'other'}],
        'resources':[{'path':archive.name,'description':'Complete live30s Target, Tower tap/wave repairs, policy1110 and private native MSE targets.'}]})
    prior=json.loads((BASE/'deployment.json').read_text());cfg=copy.deepcopy(prior['config'])
    cfg.update(human_manifest_sha256=sha(correction/'manifest.json'),outcome_input_manifest_sha256=sha(stage/'outcome-input-manifest.json'),
        retention_per_game=12,human_sft_epochs=1,learning_rate=3e-6,warmup_lr=3e-6,max_seconds=14400,evaluation_reserve_seconds=5100,
        eval_seeds=[3425101],eval_sampling_seed=3427000,focus_eval_seeds=[3425201,3425202,3425203,3425204,3425205],
        focus_eval_sampling_seed=3428000,sampling_seed=3429000,validation_seed=3424000,ppo_enabled=False,
        point_pixels=262144,point_epochs=150,point_train_limit=128,point_validation_limit=48,
        motion_epochs=60,motion_train_limit=4096,comparison_label='실시간 입력 교정·native 좌표 MSE SFT 전후')
    nb=json.loads((BASE/'deploy'/prior['notebook_name']).read_text());cell=next(c for c in nb['cells'] if ''.join(c.get('source',[])).startswith('SOURCES = '))
    old=''.join(cell['source']);sources=ast.literal_eval(old.splitlines()[0].split(' = ',1)[1])
    for name in CHANGED:sources[name]=(ROOT/'kaggle'/name).read_text(encoding='utf-8')
    # The private native-reader module and teacher assets are deliberately not
    # embedded in the policy/evaluation controller.
    if 'target_native_labels.py' in sources:raise ValueError('native training reader in evaluation controller')
    cell['source']=('SOURCES = '+repr(sources)+'\n'+old.split('\n',1)[1]).splitlines(keepends=True)
    config=next(c for c in nb['cells'] if c.get('id')=='branch-sft-config');old=''.join(config['source'])
    suffix=old.split('\n',2)[2].replace("rglob('goal-chain-input.zip')","rglob('realtime-repair-input.zip')")
    suffix=suffix.replace("'retention_per_game':8","'retention_per_game':CFG['retention_per_game']")
    config['source']=('CFG='+repr(cfg)+'\nARCHIVE_SHA='+repr(sha(archive))+'\n'+suffix).splitlines(keepends=True)
    for c in nb['cells']:
        if c['cell_type']!='code':continue
        text=''.join(c['source']).replace('/kaggle/working/gga-goal-chain-results','/kaggle/working/gga-realtime-repair-results')
        if c.get('id')=='branch-sft-run':text=text.replace("CONTROL/'goal_chain_cycle.py'","CONTROL/'realtime_repair_cycle.py'")
        compile(text,c.get('id','cell'),'exec');c.update(source=text.splitlines(keepends=True),outputs=[],execution_count=None)
    nb['cells'][0]['source']=['# 실시간 Tower 입력 교정·Target native MSE\n',
        '정책1110 / 실제30초 Target / Tower 탭·웨이브 / JSON SFT+연속 좌표 MSE / 전후96판 / 두 평가에 동일 수정 하네스 / PPO 보류 / RTX Pro6000 / Internet OFF / 최대4시간.\n']
    deploy=OUT/'deploy';deploy.mkdir();notebook=deploy/'realtime-repair-sft.ipynb';dump(notebook,nb);shutil.copyfile(notebook,ROOT/'kaggle/realtime_repair_sft.ipynb')
    metadata=json.loads((BASE/'deploy/kernel-metadata.json').read_text());metadata.update(id=KERNEL,title='GGA Realtime Native MSE SFT',code_file=notebook.name)
    metadata['dataset_sources']=['flowkite/gga-ui-expansion-training-v1','flowkite/gga-ui-expansion-dependencies-v1',DATASET];dump(deploy/'kernel-metadata.json',metadata)
    controller=OUT/'isolated-controller';controller.mkdir()
    for name,text in sources.items():
        p=controller/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(text,encoding='utf-8',newline='\n')
    dump(OUT/'startup-config.json',{**cfg,'runtime':str(ROOT/'.tools/ui-expansion-training-v1/game-runtime'),
        'retention_data':str(ROOT/'.tools/ui-expansion-training-v1/data'),'outcome_input':str(stage),'initial_checkpoint':str(stage/'selected-checkpoint')})
    d={**prior,'kernel':KERNEL,'dataset':DATASET,'notebook_name':notebook.name,'config':cfg,'notebook_sha256':sha(notebook),
        'upload_directory':str(upload),'human_archive_path':str(archive),'human_archive_sha256':sha(archive),
        'human_manifest_sha256':cfg['human_manifest_sha256'],'input_manifest_sha256':cfg['outcome_input_manifest_sha256'],
        'source_files_sha256':{n:hashlib.sha256(s.encode()).hexdigest() for n,s in sources.items()},
        'result_prefix':'gga-realtime-repair-results/','extra_result_files':prior['extra_result_files']+
            ['point-head-training.json','target-motion-mse-training.json','repair-control-analysis.json']}
    dump(OUT/'deployment.json',d);print('REALTIME_NATIVE_MSE_PREPARED',len(members),'files',archive.stat().st_size,'bytes',flush=True)


if __name__=='__main__':prepare()
