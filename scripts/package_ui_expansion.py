"""Build an all-game offline bundle with repaired UI and independent successes."""
from __future__ import annotations
import argparse
import json
import shutil
from collections import Counter
from pathlib import Path
import sys
import zipfile

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'kaggle'),str(ROOT/'scripts'),str(ROOT)]
from collect_diverse_demonstrations import dump, digest as sha
from scripts.prepare_ui_expansion import STORE
from collect_ui_expansion import accepted
from curate_collection_round import verify_episode, thin


def make_notebook(out):
    from scripts.build_game_pipeline import CONTROLLERS
    nb=json.loads((ROOT/'kaggle/game_learning_pipeline.ipynb').read_text(encoding='utf-8'))
    def source(cell,text):cell['source']=text.splitlines(keepends=True)
    for cell in nb['cells']:
        if cell['cell_type']=='code':cell.update(outputs=[],execution_count=None)
        text=''.join(cell['source'])
        if cell['cell_type']=='code' and text.startswith('SOURCES = '):
            sources={n:(ROOT/'kaggle'/n).read_text(encoding='utf-8') for n in CONTROLLERS}
            source(cell,'SOURCES = '+repr(sources)+"\nfor name, content in SOURCES.items():\n    (CONTROL/name).write_text(content,encoding='utf-8')\nsys.path.insert(0,str(CONTROL))\n")
        elif cell['cell_type']=='code' and text.startswith('from pathlib import Path'):
            source(cell,text.replace("OUTPUT = Path('/kaggle/working/gga-sft-results')", "OUTPUT = Path('/kaggle/working/gga-ui-expansion-results')")+"\nBUNDLE_INPUT = None # ZIP or unpacked ui-expansion-training bundle; auto-detect if unique\n")
        elif cell['cell_type']=='code' and 'if RUNTIME_INPUT is None:' in text:
            marker='if RUNTIME_INPUT is None:'
            setup="""
# Resolve this complete bundle before the legacy runtime/data discovery.
if BUNDLE_INPUT is None:
    folders=[p.parent.parent for p in INPUT_ROOT.rglob('sft-ui-expansion.template.json')
             if p.parent.name=='config' and (p.parent.parent/'data/manifest.json').exists()]
    archives=[]
    if not folders:
        for p in INPUT_ROOT.rglob('*.zip'):
            if not p.name.startswith('ui-expansion-training'): continue
            with zipfile.ZipFile(p) as z:
                if 'config/sft-ui-expansion.template.json' in z.namelist(): archives.append(p)
    options=folders or archives
    assert len(options)==1,f'UI expansion bundle candidates: {options}; set BUNDLE_INPUT'
    BUNDLE_INPUT=options[0]
BUNDLE_INPUT=Path(BUNDLE_INPUT)
BUNDLE_ROOT=unpack(BUNDLE_INPUT,WORK/'ui-bundle-cache') if BUNDLE_INPUT.is_file() else BUNDLE_INPUT.resolve()
RUNTIME_INPUT=BUNDLE_ROOT/'game-runtime'
DATA_INPUTS=[BUNDLE_ROOT/'data']
"""
            text=text.replace(marker,setup+'\n'+marker,1)
            text=text.replace("v.get('model_type')=='qwen3_5'", "v.get('model_type')=='qwen3_vl'")
            source(cell,text)
        elif cell['cell_type']=='code' and text.startswith('CFG = '):
            suffix=text[text.index('\nimport torch'):]
            source(cell,"CFG = json.loads((BUNDLE_ROOT/'config/sft-ui-expansion.template.json').read_text())"+suffix)
        elif cell['cell_type']=='markdown' and text.startswith('# 전체 게임:'):
            source(cell,"# UI 교정 + 전체 게임 SFT → 실제 플레이 평가\n\n"
                   "ui-expansion-training ZIP 또는 펼친 폴더를 Input에 연결합니다. 기존 전체 게임과 Diegeist·Phaser 시연을 함께 학습합니다. "
                   "Painter v2의 이전 좌표 정답은 제외하고 전체 캔버스가 보이는 v3 시연을 사용합니다.\n\n"
                   "Internet OFF / RTX Pro 6000. 연결한 로컬 Qwen3-VL-4B-Thinking 모델을 사용합니다. "
                   "정책1110에서 이어가려면 실제 adapter 경로를 INITIAL_CHECKPOINT에 지정하세요. 없으면 fresh/base SFT이며 재개라고 표시하지 않습니다. "
                   "GPU 학습은 이 노트북 실행 시 시작하며 PPO는 기본 꺼져 있습니다.\n")
        elif cell['cell_type']=='markdown':
            text=text.replace('기존 bundle의7게임을 함께 SFT합니다. 추가 bundle도 합칩니다.', '확장 bundle의 모든 게임을 함께 SFT합니다. 별도 검증 시드의 정답은 학습에 넣지 않습니다.')
            text=text.replace('16게임의 초기 화면과 native 점수 판독기를 확인합니다.', '확장 설정의 모든 평가 게임에서 초기 화면과 native 점수 판독기를 확인합니다.')
            source(cell,text)
    dest=ROOT/'kaggle/ui_expansion_learning.ipynb'
    text=json.dumps(nb,ensure_ascii=False,indent=1)+'\n'
    dest.write_text(text,encoding='utf-8');(out/'ui_expansion_learning.ipynb').write_text(text,encoding='utf-8')
    # Syntax-check every executable notebook cell without loading GPU libraries.
    for index,cell in enumerate(nb['cells']):
        if cell['cell_type']=='code':compile(''.join(cell['source']),f'notebook-cell-{index}','exec')


def package(a):
    from train_multigame import load_data
    from interaction_supervision import prepare_rows
    from pipeline_common import preflight
    from training.registry import get_game
    if a.out.exists() or a.out.with_suffix('.zip').exists():raise FileExistsError('use fresh bundle path')
    base=a.base.resolve();collections=[p.resolve() for p in a.collections];out=a.out.resolve()
    check=json.loads((a.browser_check/'report.json').read_text(encoding='utf-8'))
    if not check['complete'] or check['passed']!=check['total']:raise ValueError('browser check failed/incomplete')
    catalog=json.loads((STORE.parent/'curriculum.json').read_text());old_painter='diverse_pixel_painter_v2'
    audits=[];new=[];target_games=[g['id'] for g in catalog['games']]
    for collection in collections:
        lock=json.loads((collection/'collection-lock.json').read_text())
        for name,digest in lock['source_sha256'].items():
            if sha(collection/'provenance'/name)!=digest:raise ValueError('collector provenance changed')
        manifest=json.loads((collection/'manifest.json').read_text())
        for name,digest in manifest['files_sha256'].items():
            path=(collection/name).resolve()
            if not path.is_relative_to(collection) or sha(path)!=digest:raise ValueError('collection integrity failed')
        files=sorted((collection/'episodes').glob('*.json'))
        if len(files)!=len(lock['games'])*(lock['train_seeds']+lock['validation_seeds']):raise ValueError('collection incomplete')
        for file in files:
            e=json.loads(file.read_text(encoding='utf-8'));s=e['summary']
            good=verify_episode(e,collection,accepted)
            if good and s.get('teacher_success_ready') is not True:raise ValueError('success lacked controlled inputs')
            audits.append({**s,'curation_accepted':good,'sha256':sha(file),'source':collection.name})
            if good:new.extend((r,collection,'new') for r in e['rows'] if r['target'].get('name') not in {'skip','release_inputs'})
    # Identical initial menus can occur across different seeds. Retain one
    # context, with training taking precedence, rather than leaking it into val.
    new.sort(key=lambda v:(v[0]['split']!='train',v[0]['game'],v[0]['seed'],v[0]['source_step']))
    dedup=[];seen_new=set();duplicate_contexts=Counter()
    for item in new:
        row=item[0];key=(row['game'],row['id'])
        if key in seen_new:duplicate_contexts[row['split']]+=1;continue
        seen_new.add(key);dedup.append(item)
    new=dedup
    for gid in target_games:
        for split in ['train','validation']:
            if not any(r['game']==gid and r['split']==split for r,_,_ in new):raise ValueError('no verified examples: '+gid+' '+split)
    # Cap each game/split while retaining rare input types and endpoints. The
    # full successful and rejected episodes stay in sources/ for later sampling.
    selected=[]
    for gid in target_games:
        for split in ['train','validation']:
            values=[r for r,_,_ in new if r['game']==gid and r['split']==split]
            lookup={(r['game'],r['id']):(r,root,kind) for r,root,kind in new}
            selected.extend(lookup[(r['game'],r['id'])] for r in thin(values,a.cap_per_game))
    retained,base_hash=load_data(base/'data')
    selected.extend((r,base/'data','retention') for r in retained if r['game']!=old_painter)
    selected.extend((json.loads(line),base/'data','retention') for line in (base/'data/validation.jsonl').read_text(encoding='utf-8').splitlines() if json.loads(line)['game']!=old_painter)
    seen=set();rows=[];rejected=[]
    data=out/'data';(data/'images').mkdir(parents=True)
    for row,root,kind in selected:
        key=(row['game'],row['id'])
        if key in seen:raise ValueError('duplicate public context across collected/retained splits')
        seen.add(key)
        converted=prepare_rows([row],root=root,rejected=rejected)
        if len(converted)!=1:raise ValueError('SFT schema rejected: '+str(rejected[-1:]))
        value=converted[0]
        for message in value['messages']:
            if not isinstance(message['content'],list):continue
            for part in message['content']:
                if part.get('type')!='image':continue
                image=(root/part['path']).resolve()
                if not image.is_relative_to(root.resolve()):raise ValueError('image traversal')
                name='images/'+sha(image)+'.jpg'
                if not (data/name).exists():shutil.copyfile(image,data/name)
                part['path']=name
        rows.append(value)
    train_seeds={(r['game'],r.get('seed')) for r in rows if r['split']=='train'}
    if any((r['game'],r.get('seed')) in train_seeds for r in rows if r['split']=='validation'):raise ValueError('seed leakage')
    counts=Counter(r['game'] for r in rows if r['split']=='train');val=Counter(r['game'] for r in rows if r['split']=='validation')
    for split in ['train','validation']:
        (data/(split+'.jsonl')).write_text(''.join(json.dumps(r,ensure_ascii=False,separators=(',',':'))+'\n' for r in rows if r['split']==split),encoding='utf-8')
    dump(data/'manifest.json',{'schema':'gga-rendered-sft-v2','rows':sum(counts.values()),'games':dict(counts),
         'validation_rows':sum(val.values()),'validation_games':dict(val),'retention_manifest_sha256':base_hash,
         'replaced_games':catalog['replaces'],'scope':'Retained labels plus executed bounded public-state expert successes; no neural training or score claim.',
         'files_sha256':{p.relative_to(data).as_posix():sha(p) for p in sorted(data.rglob('*')) if p.is_file()}})
    load_data(data)
    runtime=out/'game-runtime';cert=json.loads((base/'game-runtime/runtime-manifest.json').read_text())
    for name,digest in cert['files_sha256'].items():
        src=base/'game-runtime'/name
        if sha(src)!=digest:raise ValueError('base runtime changed')
        if name.startswith('data/games/'+old_painter+'/'):continue
        dest=runtime/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(src,dest)
    for directory in ['training','submission','generalist-gaming-agent/gga']:
        for src in (ROOT/directory).rglob('*.py'):
            dst=runtime/src.relative_to(ROOT);dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(src,dst)
    for spec in catalog['games']:
        get_game(spec['id'],STORE);shutil.copytree(STORE/spec['id'],runtime/'data/games'/spec['id'])
    cfg=json.loads((base/'config/sft-genre.template.json').read_text())
    for key in ['train_games','eval_games']:
        cfg[key]=[g for g in cfg[key] if g!=old_painter]+[s['id'] for s in catalog['games']]
    cfg.update(sft_data='/kaggle/working/gga-cycle/bootstrap-data',sft_replay_targets={g:min(128,2*n) for g,n in counts.items()})
    if set(cfg['train_games'])!=set(counts):raise ValueError('SFT games differ from training environments')
    cert.update(available_games=cfg['eval_games'],train_games=cfg['train_games'])
    cert['sources']=[s for s in cert['sources'] if s.get('game')!=old_painter]+[{"source":s['source'],"game":s['id']} for s in catalog['games']]
    cert['files_sha256']={p.relative_to(runtime).as_posix():sha(p) for p in sorted(runtime.rglob('*')) if p.is_file() and p.name!='runtime-manifest.json' and '__pycache__' not in p.parts}
    dump(runtime/'runtime-manifest.json',cert)
    proof=preflight(runtime,cfg)
    dump(out/'config/sft-ui-expansion.template.json',cfg)
    dump(out/'config/curriculum.json',catalog)
    dump(out/'audit/episodes.json',audits);shutil.copytree(a.browser_check,out/'audit/browser')
    for collection in collections:shutil.copytree(collection,out/'sources'/collection.name)
    shutil.copytree(ROOT/'.tools/ui-teacher-assets-v1',out/'sources/static-sprites')
    for name in ['prepare_ui_expansion.py','build_ui_teacher_assets.py','collect_ui_expansion.py','check_ui_expansion.py','package_ui_expansion.py']:
        dest=out/'sources/build'/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/'scripts'/name,dest)
    for dirname in ['diversity-ui-audit-v2','diversity-ui-audit-v3']:
        shutil.copytree(ROOT/'.tools'/dirname,out/'audit'/dirname,ignore=shutil.ignore_patterns('candidate-play','candidates'))
    summary={'training_rows':sum(counts.values()),'training_games':len(counts),'validation_rows':sum(val.values()),'validation_games':len(val),
        'per_game_rows':dict(counts),'per_validation_game_rows':dict(val),'executable_games':len(cfg['eval_games']),
        'new_games':target_games,'accepted_episodes':sum(x['curation_accepted'] for x in audits),'attempted_episodes':len(audits),
        'duplicate_contexts_removed':dict(duplicate_contexts),
        'replaced_games':catalog['replaces'],'runtime_preflight':proof,'neural_training_started':False,'official_kaggle_score':False}
    dump(out/'coverage.json',summary)
    make_notebook(out)
    (out/'README.md').write_text('''# UI repairs / independent-game SFT bundle

Upload this ZIP or its complete contents. Open ui_expansion_learning.ipynb.
It locates this bundle, uses all configured games together, and keeps validation labels out of training.
Internet OFF; dependencies/browser/local Qwen3-VL-4B-Thinking model are separate Inputs.
Set INITIAL_CHECKPOINT to the actual matching policy1110 adapter to continue from it.
Without it the notebook starts fresh/base SFT. PPO is off by default.
See coverage.json, audit/episodes.json and sources/*/episodes for scope and failed trials.
Diegeist: two kills while alive. Phaser: three stars while alive plus controlled movement.
These are successful bounded segments, not complete game wins. CPU scripted teachers, not model scores.
Painter v2 coordinate labels/assets are excluded in favor of the full-canvas v3 viewport.
GPL source and MIT/CC-BY notices are included with the corresponding game assets.
''',encoding='utf-8')
    dump(out/'bundle-manifest.json',{'schema':'gga-ui-expansion-training-v1','files_sha256':{p.relative_to(out).as_posix():sha(p) for p in sorted(out.rglob('*')) if p.is_file()}})
    archive=out.with_suffix('.zip')
    with zipfile.ZipFile(archive.with_suffix('.zip.partial'),'w',zipfile.ZIP_DEFLATED) as z:
        for path in sorted(out.rglob('*')):
            if path.is_file():z.write(path,path.relative_to(out).as_posix())
    archive.with_suffix('.zip.partial').replace(archive)
    with zipfile.ZipFile(archive) as z:
        if z.testzip():raise ValueError('ZIP CRC failed')
    dump(out.parent/(out.name+'-package.json'),{'path':str(archive.relative_to(ROOT)),'bytes':archive.stat().st_size,'sha256':sha(archive)})
    print('UI_EXPANSION_BUNDLE',json.dumps(summary),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base',type=Path,default=ROOT/'.tools/genre-training-v1')
    p.add_argument('--collections',nargs='+',type=Path,default=[ROOT/'.tools/ui-expansion-demonstrations-v1',ROOT/'.tools/ui-expansion-painter-v2'])
    p.add_argument('--browser-check',type=Path,default=ROOT/'.tools/ui-expansion-browser-v2')
    p.add_argument('--out',type=Path,default=ROOT/'.tools/ui-expansion-training-v1')
    p.add_argument('--cap-per-game',type=int,default=256)
    package(p.parse_args())


if __name__=='__main__':main()
