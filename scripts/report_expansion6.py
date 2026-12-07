"""Account for sixth expansion against its online manifest backup (venv Python)."""
import json
import shutil
import sqlite3
from collections import Counter
from pathlib import Path
import pyarrow.parquet as pq
from collect import DATA, STATE, ROOT, connect, atomic_json, stamp

def main():
    backup=Path((STATE/'expansion6_backup.txt').read_text(encoding='utf-8').strip())
    old=sqlite3.connect(backup/'manifest.sqlite3');old.row_factory=sqlite3.Row
    c=connect(); rows=c.execute('SELECT * FROM files').fetchall()
    current={r['id']:r for r in rows};previous=old.execute('SELECT * FROM files').fetchall()
    preserved=0
    for r in previous:
        assert r['id'] in current
        now=current[r['id']]
        if r['status']=='complete':
            assert now['status']=='complete' and now['sha256']==r['sha256']
            assert (DATA/now['path']).stat().st_size==r['bytes'];preserved+=1
    ids={r['id'] for r in previous};added=[r for r in rows if r['id'] not in ids]
    total=lambda seq:sum(r['expected_size'] if r['expected_size'] is not None else r['bytes'] for r in seq)
    sources={}
    for name in sorted({r['source'] for r in added}):
        group=[r for r in added if r['source']==name]
        sources[name]=dict(files=len(group),complete=sum(r['status']=='complete' for r in group),
            planned_bytes=total(group),completed_bytes=sum(r['bytes'] for r in group if r['status']=='complete'))
    parquet=[]
    for r in added:
        if r['status']!='complete' or not r['path'].endswith('.parquet'):continue
        assert r['sha256']==r['expected_sha256']
        p=pq.ParquetFile(DATA/r['path']);info=dict(path=r['path'],rows=p.metadata.num_rows,schema=str(p.schema_arrow),sha256=r['sha256'])
        if r['source'].startswith('saital/'):
            bad=0; tasks=set();episodes=set()
            for batch in p.iter_batches(batch_size=512):
                for row in batch.to_pylist():
                    messages=row.get('messages');meta=row.get('metadata') or {}
                    bad+=not(bool(messages) and all(isinstance(m.get('content'),str) and m.get('role') in ('system','user','assistant','tool') for m in messages))
                    tasks.add(meta.get('task_name'));episodes.add(meta.get('episode_id'))
            info.update(invalid_message_rows=bad,tasks=len(tasks),episodes=len(episodes),has_images=False,split=r['split'])
            assert bad==0
        else:
            from inspect_samples import inspect_procgen
            info['content_sample_validation']=inspect_procgen(DATA/r['path'])
        parquet.append(info)
    free=shutil.disk_usage(DATA).free;downloaded=sum(r['bytes'] for r in rows)
    config=json.loads((ROOT/'config/sources.json').read_text(encoding='utf-8'))
    report=dict(updated_utc=stamp(),backup=str(backup),prior_file_ids_preserved=len(previous),
        prior_completed_hashes_and_sizes_preserved=preserved,preservation_scope='Manifest SHA256 and actual file size, not full rehash of old files.',
        total_files=len(rows),planned_bytes=total(rows),counts=dict(Counter(r['status'] for r in rows)),
        completed_bytes=sum(r['bytes'] for r in rows if r['status']=='complete'),downloaded_including_partial_bytes=downloaded,
        added_files=len(added),added_planned_bytes=total(added),added_complete=sum(r['status']=='complete' for r in added),
        added_completed_bytes=sum(r['bytes'] for r in added if r['status']=='complete'),added_sources=sources,
        github_repositories=len(config['github']),hf_datasets=len(config['huggingface']),
        free_bytes=free,projected_free_after_queue_bytes=free-(total(rows)-downloaded),
        budget_gb=config['budget_gb'],reserve_free_gb=config['reserve_free_gb'],parquet_validation=parquet,
        errors=[dict(path=r['path'],status=r['status'],error=r['error']) for r in rows if r['error']])
    for name in ['miniwob_validation','official_action_validation']:
        path=STATE/(name+'.json')
        if path.exists():report[name]=json.loads(path.read_text(encoding='utf-8'))
    atomic_json(STATE/'expansion6_report.json',report)
    print(json.dumps({k:v for k,v in report.items() if k not in ('parquet_validation','miniwob_validation','official_action_validation')},indent=2))

if __name__=='__main__':main()
