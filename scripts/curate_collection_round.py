"""Audit native outcomes, cap repetitive labels and package an offline SFT round.

Failed trials remain in the collection audit. This tool never re-labels their
actions as success, and keeps validation examples out of the training JSONL.
"""
from __future__ import annotations
import argparse,copy,hashlib,json,shutil,sys,zipfile
from collections import Counter,defaultdict
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'kaggle'),str(ROOT/'scripts'),str(ROOT)]


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')


def verify_episode(episode,root,gate):
    """Reject unexecuted, misaligned, or unavailable-state success supervision."""
    s=episode['summary'];gid=s['game'];steps=episode['audit_steps']
    if not s.get('accepted') or s.get('runtime_fallbacks',0) or not gate(gid,s.get('final',{})):
        return False
    if not steps or steps[-1]['after']!=s['final']:
        raise ValueError('episode final outcome differs from executed trace')
    if any(step['execution'].get('ok') is not True or step['trace'].get('status')=='fallback' for step in steps):
        raise ValueError('success episode includes rejected input or fallback')
    if any(step['after'].get('state') in {'loading','unavailable'}
           or step['after'].get('details',{}).get('observer_failures',0)>0 for step in steps):
        raise ValueError('native reader unavailable or discontinuous')
    for r in episode['rows']:
        if r['game']!=gid or r['seed']!=s['seed'] or r['split']!=s['split'] or not r.get('native_event_verified') or r.get('ppo_eligible') is not False:
            raise ValueError('row provenance inconsistent')
        if r['verification']!={'initial':s['initial'],'final':s['final']}:
            raise ValueError('row outcome provenance differs')
        candidates=[step for step in steps if step['step']==r['source_step']
                    and step['trace'].get('status')=='complete' and step['trace'].get('events')]
        if len(candidates)!=1:raise ValueError('row does not map to exactly one completed trace step')
        step=candidates[0];target=r['target'];events=step['trace']['events']
        operation='act' if target.get('name') in {'press_key','click','move','sequence','drag'} else 'tool'
        if not any(e.get('operation')==operation for e in events):raise ValueError('target operation absent from actual trace')
        if operation=='act':
            action=step['action'];args=target['args']
            if action['tool']!=target['name'] or any(action['params'].get(k)!=v for k,v in args.items()):
                raise ValueError('teacher input differs from actually executed action')
        elif not any(e.get('tool_call',{}).get('name')==target['name'] and e.get('tool_call',{}).get('args')==target['args'] for e in events):
            raise ValueError('tool target not observed in actual trace')
        images=[p['path'] for m in r['messages'] if isinstance(m['content'],list) for p in m['content'] if p.get('type')=='image']
        evidence=r.get('public_evidence',{}).get('image_sha256')
        if not images or evidence is None or sha(root/images[-1])!=evidence:
            raise ValueError('target screenshot differs from teacher public evidence')
    return True


def thin(rows,cap):
    """Retain rare action types and trajectory endpoints before uniform context sampling."""
    if len(rows)<=cap:return rows
    rows=sorted(rows,key=lambda r:(r.get('source_episode',''),r.get('source_step',0),r['id']))
    groups=defaultdict(list)
    for i,r in enumerate(rows):
        target=r['target'];groups[(target.get('name',target.get('op')),target.get('args',{}).get('key'))].append(i)
    selected={0,len(rows)-1}
    for values in groups.values():
        selected.update([values[0],values[-1]])
    if len(selected)>cap:raise ValueError('cap cannot preserve action categories')
    rest=[i for i in range(len(rows)) if i not in selected]
    slots=cap-len(selected)
    for k in range(slots):
        selected.add(rest[min(len(rest)-1,int((k+.5)*len(rest)/slots))])
    # Fill any integer-quantization collisions deterministically.
    for i in rest:
        if len(selected)>=cap:break
        selected.add(i)
    return [rows[i] for i in sorted(selected)]


def main():
    from train_multigame import load_data
    from interaction_supervision import prepare_rows
    from collect_missing_demonstrations import accepted as missing_gate
    from collect_expansion_demonstrations import accepted as extra_gate
    from pipeline_common import preflight
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base',type=Path,default=ROOT/'.tools/diversity-training-v2')
    p.add_argument('--collections',nargs='+',type=Path,default=[ROOT/'.tools/missing-demonstrations-v1',ROOT/'.tools/missing-demonstrations-v2',ROOT/'.tools/expansion-demonstrations-v1',ROOT/'.tools/expansion-golf-v2'])
    p.add_argument('--out',type=Path,default=ROOT/'.tools/genre-training-v1')
    p.add_argument('--cap-per-new-game',type=int,default=128)
    a=p.parse_args()
    if a.out.exists():raise FileExistsError('use a new output directory')
    records=[];audit=[];source_certs=[];base_rows,base_sha=load_data(a.base/'data')
    for r in base_rows:records.append((r,a.base/'data','retention'))
    validation=[]
    for line in (a.base/'data/validation.jsonl').read_text(encoding='utf-8').splitlines():validation.append((json.loads(line),a.base/'data','retention'))
    tax=json.loads((ROOT/'config/game_taxonomy.json').read_text(encoding='utf-8'));missing=set(tax['success_collection_targets'])
    for root in a.collections:
        lock=json.loads((root/'collection-lock.json').read_text(encoding='utf-8'))
        expected=len(lock['games'])*(lock['train_seeds']+lock['validation_seeds'])
        files=list((root/'episodes').glob('*.json'))
        if len(files)!=expected:raise ValueError(f'collection incomplete: {root} ({len(files)}/{expected})')
        for name,expected_sha in lock['source_sha256'].items():
            if sha(root/'provenance'/name)!=expected_sha:raise ValueError('archived source differs')
        manifest=json.loads((root/'manifest.json').read_text(encoding='utf-8'))
        for name,expected_sha in manifest['files_sha256'].items():
            path=(root/name).resolve()
            if not path.is_relative_to(root.resolve()) or sha(path)!=expected_sha:raise ValueError('source data SHA differs: '+name)
        source_certs.append({'path':str(root.relative_to(ROOT)),'manifest_sha256':sha(root/'manifest.json'),'lock_sha256':sha(root/'collection-lock.json')})
        for path in sorted(files):
            episode=json.loads(path.read_text(encoding='utf-8'));s=episode['summary'];gid=s['game']
            gate=missing_gate if gid in missing else extra_gate
            passed=verify_episode(episode,root,gate)
            audit.append({**s,'episode_sha256':sha(path),'source':str(root.relative_to(ROOT)),'curation_accepted':passed})
            if not passed:
                if episode['rows']:raise ValueError('non-passing episode contains success labels')
                continue
            for r in episode['rows']:
                if r['game']!=gid or r['seed']!=s['seed'] or r['split']!=s['split'] or not r.get('native_event_verified') or r.get('ppo_eligible') is not False:
                    raise ValueError('row provenance inconsistent')
                if r['target'].get('name') in {'skip','release_inputs'}:continue
                item=(r,root,'new')
                (records if r['split']=='train' else validation).append(item)
    print('CURATION_NATIVE_VERIFIED',json.dumps({'episodes':len(audit),'accepted':sum(e['curation_accepted'] for e in audit)}),flush=True)
    # Exact public-context IDs are retained from collection, not regenerated from
    # frame counters or source filenames. Training wins duplicate split conflicts.
    seen=set();dedup=[];duplicates=Counter()
    for item in records+validation:
        r,root,kind=item;key=(r['game'],r['id'])
        if key in seen:duplicates[r['split']]+=1;continue
        seen.add(key);dedup.append(item)
    groups=defaultdict(list);lookup={}
    for r,root,kind in dedup:
        lookup[(r['game'],r['id'])]=(r,root,kind)
        groups[(r['split'],r['game'],kind)].append(r)
    selected=[];thinning=[]
    for (split,gid,kind),values in groups.items():
        kept=thin(values,a.cap_per_new_game) if kind=='new' else values
        thinning.append({'split':split,'game':gid,'source_kind':kind,'before':len(values),'after':len(kept)})
        selected.extend(lookup[(r['game'],r['id'])] for r in kept)
    train_seeds={r.get('seed') for r,_,_ in selected if r['split']=='train'}
    if any(r.get('seed') in train_seeds for r,_,_ in selected if r['split']=='validation'):raise ValueError('seed leakage')
    new_train={r['game'] for r,_,kind in selected if kind=='new' and r['split']=='train'}
    if not missing<=new_train:raise ValueError('still missing successful demonstrations: '+str(sorted(missing-new_train)))
    data=a.out/'data';(data/'images').mkdir(parents=True)
    converted=[];rejected=[]
    for r,root,kind in selected:
        if r['split']=='train':
            prepared=prepare_rows([r],root=root,rejected=rejected)
            if len(prepared)!=1:raise ValueError('SFT contract rejected: '+str(rejected[-1:]))
            row=prepared[0]
        else:row=copy.deepcopy(r)
        for m in row['messages']:
            if not isinstance(m['content'],list):continue
            for part in m['content']:
                if part.get('type')!='image':continue
                src=(root/part['path']).resolve()
                if not src.is_relative_to(root.resolve()):raise ValueError('image traversal')
                name='images/'+sha(src)+'.jpg'
                if not (data/name).exists():shutil.copyfile(src,data/name)
                part['path']=name
        converted.append(row)
    for split in ['train','validation']:
        (data/(split+'.jsonl')).write_text(''.join(json.dumps(r,ensure_ascii=False,separators=(',',':'))+'\n' for r in converted if r['split']==split),encoding='utf-8')
    counts=Counter(r['game'] for r in converted if r['split']=='train')
    val_counts=Counter(r['game'] for r in converted if r['split']=='validation')
    dump(data/'manifest.json',{'schema':'gga-rendered-sft-v2','rows':sum(counts.values()),'games':dict(counts),'validation_rows':sum(val_counts.values()),
        'validation_games':dict(val_counts),'sources':source_certs,'retention_manifest_sha256':base_sha,
        'scope':'retention plus real native-verified finite wins or declared positive task segments; not learned-policy evaluation',
        'files_sha256':{f.relative_to(data).as_posix():sha(f) for f in sorted(data.rglob('*')) if f.is_file()}})
    load_data(data)
    print('CURATION_SFT_VERIFIED',json.dumps({'rows':sum(counts.values()),'games':len(counts),'validation_rows':sum(val_counts.values())}),flush=True)
    runtime=a.out/'game-runtime';base_cert=json.loads((a.base/'game-runtime/runtime-manifest.json').read_text())
    for name,h in base_cert['files_sha256'].items():
        src=a.base/'game-runtime'/name
        if sha(src)!=h:raise ValueError('base runtime differs')
        dst=runtime/name;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(src,dst)
    for folder in ['training','submission','generalist-gaming-agent/gga']:
        for src in (ROOT/folder).rglob('*.py'):
            dst=runtime/src.relative_to(ROOT);dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(src,dst)
    store=ROOT/'external_games/diversity-v2/games';catalog=json.loads((store.parent/'expansion-curriculum.json').read_text())
    from training.registry import get_game
    for spec in catalog['games']:
        get_game(spec['id'],store);shutil.copytree(store/spec['id'],runtime/'data/games'/spec['id'])
    cfg=json.loads((a.base/'config/sft-diversity.template.json').read_text())
    cfg['train_games'] += [s['id'] for s in catalog['games']];cfg['eval_games'] += [s['id'] for s in catalog['games']]
    cfg.update(sft_data='/kaggle/working/gga-genre-data',sft_replay_targets={g:min(128,2*n) for g,n in counts.items()})
    cfg['eval_seconds_by_game'].update(diverse_bowling_v2=240,diverse_mini_golf_v2=120)
    cert={**base_cert,'available_games':cfg['eval_games'],'train_games':cfg['train_games']}
    cert['sources'] += [{'source':s['source'],'game':s['id']} for s in catalog['games']]
    cert['files_sha256']={f.relative_to(runtime).as_posix():sha(f) for f in sorted(runtime.rglob('*')) if f.is_file() and f.name!='runtime-manifest.json' and '__pycache__' not in f.parts}
    dump(runtime/'runtime-manifest.json',cert);runtime_proof=preflight(runtime,cfg)
    print('CURATION_RUNTIME_VERIFIED',json.dumps({'environments':len(cfg['eval_games'])}),flush=True)
    dump(a.out/'config/sft-genre.template.json',cfg)
    dump(a.out/'audit/episodes.json',audit);dump(a.out/'audit/thinning.json',thinning)
    summary={'training_rows':sum(counts.values()),'training_games':len(counts),'validation_rows':sum(val_counts.values()),
        'validation_games':len(val_counts),'per_game_rows':dict(counts),'per_validation_game_rows':dict(val_counts),
        'original_missing_games_now_covered':sorted(missing),'new_success_games':sorted(new_train),'new_runtime_games':[r['id'] for r in catalog['games']],
        'executable_games':len(cfg['eval_games']),'train_environments':len(cfg['train_games']),'heldout_games':['cavebots'],
        'missing_sft_games':sorted(set(cfg['train_games'])-counts.keys()),'failed_or_excluded_episodes':sum(not e['curation_accepted'] for e in audit),
        'accepted_episodes':sum(e['curation_accepted'] for e in audit),'duplicate_contexts_removed':dict(duplicates),
        'teacher_scope':'scripted visible-state controllers; some use rendered DOM text/geometry; not purely screenshot-model teachers',
        'controller_waits_are_sft_targets':False,'neural_training_started':False,'official_kaggle_score':False,'runtime_preflight':runtime_proof}
    dump(a.out/'coverage.json',summary)
    for root in a.collections:
        dst=a.out/'sources'/root.name;shutil.copytree(root/'provenance',dst/'provenance')
        for name in ['collection-lock.json','manifest.json']:shutil.copyfile(root/name,dst/name)
        shutil.copytree(root/'episodes',dst/'episodes')
        if (root/'audit-images').exists():shutil.copytree(root/'audit-images',dst/'audit-images')
    shutil.copyfile(ROOT/'.tools/collection-v3/expansion-check.json',a.out/'audit/expansion-browser-check.json')
    for name in ['game_taxonomy.json','genre_expansion_games.json','expansion_sources.lock.json']:
        shutil.copyfile(ROOT/'config'/name,a.out/'config'/name)
    (a.out/'README.md').write_text('# Genre expansion SFT data\n\nSee coverage.json and audit/episodes.json.\nThe model/checkpoint paths in config/sft-genre.template.json must be filled with the actual matching Qwen3-VL-4B-Thinking / policy1110 files.\nThe existing notebook embedded15-game config must be replaced with this expanded config before launch.\nTraining was not launched. PPO is not enabled.\n',encoding='utf-8')
    dump(a.out/'bundle-manifest.json',{'schema':'gga-genre-training-bundle-v1',
        'files_sha256':{f.relative_to(a.out).as_posix():sha(f) for f in sorted(a.out.rglob('*')) if f.is_file()}})
    archive=a.out.with_suffix('.zip')
    if archive.exists():raise FileExistsError(archive)
    with zipfile.ZipFile(archive.with_suffix('.zip.partial'),'w',zipfile.ZIP_DEFLATED) as z:
        for path in sorted(a.out.rglob('*')):
            if path.is_file():z.write(path,path.relative_to(a.out).as_posix())
    archive.with_suffix('.zip.partial').replace(archive)
    with zipfile.ZipFile(archive) as z:
        if z.testzip():raise ValueError('archive CRC failed')
    dump(a.out.parent/(a.out.name+'-package.json'),{'path':str(archive.relative_to(ROOT)),'bytes':archive.stat().st_size,'sha256':sha(archive)})
    print(json.dumps({k:v for k,v in summary.items() if not isinstance(v,(dict,list))}),flush=True)


if __name__=='__main__':main()
