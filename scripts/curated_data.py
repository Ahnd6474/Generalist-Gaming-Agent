"""Consume audit overlays; refuse unaudited/error files by default.

All indexes are zero-based original row numbers. An exclusion never shifts the
source indexes. This loader does not map native actions to GGA semantics.
"""
import gzip
import json
from pathlib import Path
import pyarrow as pa
import pyarrow.parquet as pq
from collect import DATA
from audit_all import current_result

def load_policy(overlay):
    blocked=set();ranges=[];fixes={}
    if not overlay:return blocked,ranges,fixes
    with gzip.open(DATA/overlay,'rt',encoding='utf-8') as f:
        for line in f:
            x=json.loads(line);key=x['record']
            if x['operation']=='replace_field' and isinstance(key,int):fixes.setdefault(key,{})[x['field']]=x['replacement']
            elif isinstance(key,int):blocked.add(key)
            elif isinstance(key,list) and len(key)==2:ranges.append(tuple(key))
    return blocked,ranges,fixes

def apply_policy(row,index,policy):
    blocked,ranges,fixes=policy
    if index in blocked or any(a<=index<b for a,b in ranges):return None
    if index in fixes:row={**row,**fixes[index]}
    return row

def iter_records(entry,required_split='train'):
    if entry['status'] not in ('pass','filtered'):raise ValueError('File has not passed exhaustive audit')
    if entry.get('split')!=required_split:raise ValueError('Source split differs from requested split; evaluation data is not mixed into training')
    if entry.get('duplicate_of'):raise ValueError('Exact duplicate file excluded by catalog')
    checked=current_result({**entry,'path':entry.get('original_path',entry['path'])})
    if checked is None or checked['status'] not in ('pass','filtered'):
        raise ValueError('Source changed since audit; revalidate before training')
    path=DATA/entry['path'];policy=load_policy(entry.get('overlay'));i=0
    if path.suffix=='.jsonl':
        with path.open(encoding='utf-8-sig') as f:
            for i,line in enumerate(f):
                if not line.strip() or apply_policy({},i,policy) is None:continue
                yield i,apply_policy(json.loads(line),i,policy)
        return
    if path.suffix=='.parquet':
        long_episodes=entry.get('source')=='jat-project/jat-dataset' and '/babyai-' not in entry['path']
        batches=pq.ParquetFile(path).iter_batches(batch_size=1 if long_episodes else 16)
    elif path.suffix=='.arrow':
        mapping=pa.memory_map(str(path),'r')
        try:batches=iter(pa.ipc.open_stream(mapping))
        except pa.ArrowInvalid:
            mapping.seek(0);reader=pa.ipc.open_file(mapping);batches=(reader.get_batch(j) for j in range(reader.num_record_batches))
    else:raise ValueError('Use NPZ mask or curated image index for this format')
    for batch in batches:
        for row in batch.to_pylist():
            fixed=apply_policy(row,i,policy)
            if fixed is not None:yield i,fixed
            i+=1

def load_gga_candidate(record):
    """Return a validated single-frame image/action pair, not a full Observation."""
    if record['validation']!='full_image_decode_and_official_static_action_checks':raise ValueError('Unvalidated candidate')
    return (DATA/record['image']['path']).read_bytes(),record['action']
