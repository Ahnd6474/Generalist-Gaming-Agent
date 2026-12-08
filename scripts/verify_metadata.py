"""Compare provider counters/references with exhaustively read local content."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import numpy as np
from collect import DATA,atomic_json,stamp

def main():
    snapshot=json.loads((DATA/'audit/snapshot.json').read_text(encoding='utf-8'))['files']
    results={}
    for row in snapshot:
        p=DATA/'audit/results'/(row['id']+'.json')
        if p.exists():results[row['path']]=json.loads(p.read_text(encoding='utf-8'))
    checks=[];repairs=[];problems=[]
    for row in snapshot:
        source=DATA/row['path']
        if source.suffix!='.npz':continue
        meta=source.with_suffix('.json');original=json.loads(meta.read_text(encoding='utf-8'))
        with np.load(source,allow_pickle=False) as d,np.load(DATA/'audit/masks'/(row['id']+'.npz'),allow_pickle=False) as mask:
            ep=d['ep_id'];goal=d['goal'];starts=np.r_[True,ep[1:]!=ep[:-1]]
            actual=dict(episodes=int(np.unique(ep).size),frames=int(len(ep)),steps=int(mask['valid_transition'].sum()),
                bytes=source.stat().st_size,reward_total=float(np.sum(d['rewards'],dtype=np.float64)),
                goal_frames={str(k):int(v) for k,v in zip(*np.unique(goal,return_counts=True))},
                goal_episodes={str(k):int(v) for k,v in zip(*np.unique(goal[starts],return_counts=True))})
        differences={k:dict(provider=original.get(k),actual=v) for k,v in actual.items() if original.get(k)!=v}
        checks.append(dict(path=row['path'],fields_checked=list(actual),differences=differences))
        if differences:
            corrected=DATA/'curated/metadata/small_worlds'/source.parent.name/meta.name
            atomic_json(corrected,{**original,**actual,'original_metadata':str(meta.relative_to(DATA))})
            repairs.append(dict(source=str(meta.relative_to(DATA)).replace('\\','/'),corrected=str(corrected.relative_to(DATA)),
                corrected_sha256=hashlib.sha256(corrected.read_bytes()).hexdigest(),differences=differences))
    mini=DATA/'raw/huggingface/gavinlaw__miniwob-qwen3vl4b-rollouts';shards=0;episodes=0
    for meta in mini.rglob('manifest.json'):
        data=json.loads(meta.read_text(encoding='utf-8'))
        for name,expected in data.items():
            if not name.endswith('.tar'):continue
            rel=(meta.parent/name).relative_to(DATA).as_posix();actual=results.get(rel)
            if not actual or actual['status']=='error':problems.append(dict(path=rel,error='Not exhaustively read'));continue
            for key,value in [('sha256',actual['sha256']),('size',actual['size']),('episodes',actual['stats']['records'])]:
                if expected.get(key)!=value:problems.append(dict(path=rel,field=key,provider=expected.get(key),actual=value))
            shards+=1;episodes+=actual['stats']['records']
    coin=DATA/'raw/huggingface/p-doom__coinrun-dataset'
    meta=json.loads((coin/'metadata.json').read_text(encoding='utf-8')) if (coin/'metadata.json').exists() else {'episode_metadata_train':[], 'num_episodes_train':0}
    provider={Path(x['path']).name:x for x in meta['episode_metadata_train']};local=[]
    for row in snapshot:
        if row['source']!='p-doom/coinrun-dataset' or not row['path'].endswith('.array_record'):continue
        result=results.get(row['path']);expected=provider.get(Path(row['path']).name,{})
        if not result or result['status']=='error':problems.append(dict(path=row['path'],error='ArrayRecord not validated'));continue
        count=result['stats']['records'];frames=result['stats']['frames_checked']
        local.append(dict(path=row['path'],sha256=result['sha256'],sequence_records=count,frames=frames,avg_sequence_length=frames/count,
            provider_original_path=expected.get('path'),provider_num_chunks=expected.get('num_chunks')))
        if count!=expected.get('num_chunks'):problems.append(dict(path=row['path'],field='num_chunks',actual=count,provider=expected.get('num_chunks')))
    atomic_json(DATA/'curated/metadata/coinrun_local.json',dict(validated_local_files=local,
        provider_reported_train_episodes=meta['num_episodes_train'],provider_listed_train_chunks=sum(x['num_chunks'] for x in meta['episode_metadata_train']),
        note='Sequence/chunk count is not assumed to equal the provider episode count. Paths are project data-relative. Counts cover only audited local files.'))
    report=dict(updated_utc=stamp(),small_worlds_shards_checked=len(checks),small_worlds_checks=checks,
        miniwob_manifest_shards_checked=shards,miniwob_manifest_episodes=episodes,
        coinrun_sequence_files_checked=len(local),metadata_repairs=repairs,problems=problems)
    atomic_json(DATA/'audit/metadata_verification.json',report)
    print(json.dumps({k:v for k,v in report.items() if k not in ['small_worlds_checks','metadata_repairs']}))
    if problems:raise SystemExit(1)

if __name__=='__main__':main()
