"""Publish current audited source selections and exact repair provenance."""
import json
import gzip
from pathlib import Path
from collect import DATA,atomic_json,stamp
from audit_all import current_result

def row_unit(row):
    source=row['source'];suffix=Path(row['path']).suffix
    if suffix=='.npz':return 'frame'
    if suffix=='.array_record':return 'sequence_chunk'
    if source=='jat-project/jat-dataset':return 'episode'
    if suffix=='.tar':return 'episode'
    if source=='EpicPinkPenguin/procgen':return 'timestep'
    if source in ('asgaardlab/GameplayCaptions','Bingsu/Gameplay_Images'):return 'image_record'
    return 'record'

def main():
    audit=DATA/'audit';snapshot=json.loads((audit/'snapshot.json').read_text(encoding='utf-8'))['files']
    repair_path=audit/'archive_repairs.json'
    repairs=json.loads(repair_path.read_text(encoding='utf-8')) if repair_path.exists() else {'repairs':[],'errors':[]}
    repaired={r['source']:r for r in repairs['repairs']}
    metadata_path=audit/'metadata_verification.json'
    metadata=json.loads(metadata_path.read_text(encoding='utf-8')) if metadata_path.exists() else {'metadata_repairs':[]}
    metadata_fixes={r['source']:r for r in metadata['metadata_repairs']}
    png_path=audit/'png_profile_repairs.json'
    png=json.loads(png_path.read_text(encoding='utf-8')) if png_path.exists() else {}
    dest=DATA/'curated/catalog.jsonl';dest.parent.mkdir(parents=True,exist_ok=True);temp=dest.with_suffix('.jsonl.part')
    counts={};by_digest={};duplicate_groups=[];primary_sources={}
    for row in snapshot:
        if Path(row['path']).suffix not in ('.parquet','.arrow','.npz','.array_record','.tar'):continue
        digest=row.get('expected_sha256') or row.get('sha256')
        if digest:by_digest.setdefault(digest,[]).append(row)
    duplicates={}
    for digest,group in by_digest.items():
        if len(group)<2:continue
        # Keep evaluation copies in preference to training copies when byte-for-byte
        # duplicates cross a split boundary. This is file-level exact dedup only.
        group.sort(key=lambda r:(r.get('split') not in ('test','val','validation','probe_ledge'),r['path']))
        for row in group[1:]:duplicates[row['id']]=group[0]['path']
        duplicate_groups.append(dict(sha256=digest,paths=[r['path'] for r in group],splits=sorted({r.get('split','unknown') for r in group})))
    with temp.open('w',encoding='utf-8') as f:
        for row in snapshot:
            result=current_result(row) or {'status':'not_audited','stats':{}}
            status=result['status'];fix=repaired.get(row['path'])
            entry=dict(id=row['id'],source=row['source'],revision=row.get('revision'),license=row.get('license'),source_url=row.get('url'),path=row['path'],sha256=row.get('expected_sha256') or row.get('sha256'),
                split=row.get('split'),purpose=row.get('purpose'),status=status,stats=result['stats'],
                record_unit=row_unit(row),usable_unit='transition' if Path(row['path']).suffix=='.npz' else row_unit(row),
                overlay=result.get('overlay'),official_gga_compatible=False,
                training_use='native_format_with_overlay' if status in ('pass','filtered') else 'excluded')
            suffix=Path(row['path']).suffix
            if status in ('pass','filtered') and suffix in ('.parquet','.arrow'):
                intervals=[]
                with gzip.open(DATA/result['overlay'],'rt',encoding='utf-8') as changes:
                    for line in changes:
                        issue=json.loads(line);idx=issue['record']
                        if issue['operation']!='exclude':continue
                        if isinstance(idx,int):intervals.append((idx,idx+1))
                        elif isinstance(idx,list) and len(idx)==2:intervals.append(tuple(idx))
                merged=[]
                for a,b in sorted(intervals):
                    if merged and a<=merged[-1][1]:merged[-1]=(merged[-1][0],max(b,merged[-1][1]))
                    else:merged.append((a,b))
                entry['excluded_original_rows']=sum(b-a for a,b in merged)
                entry['usable_native_rows']=result['stats'].get('records',0)-entry['excluded_original_rows']
            elif status in ('pass','filtered') and suffix in ('.npz','.array_record'):
                entry['usable_native_rows']=result['stats'].get('action_steps' if suffix=='.npz' else 'records',0)
            if row.get('split') in ('test','val','validation','probe_ledge'):entry['training_use']='evaluation_only'
            elif row.get('split')=='source_defined':entry['training_use']='unassigned_source_split'
            if row['id'] in duplicates:entry['duplicate_of']=duplicates[row['id']];entry['training_use']='excluded_exact_duplicate'
            if Path(row['path']).suffix in ('.md','.json','.html','') or row['path'].startswith('raw/github/') or row['source']=='kaggle-official':entry['training_use']='metadata_or_environment_not_demonstration'
            if fix:
                entry['original_path']=entry['path'];entry['path']=fix['corrected'];entry['sha256']=fix['corrected_sha256'];entry['archive_repair']='verified_lfs_objects_and_portable_names'
            if row['path'] in metadata_fixes:
                fix=metadata_fixes[row['path']];entry['original_path']=entry['path'];entry['path']=fix['corrected'];entry['sha256']=fix['corrected_sha256'];entry['metadata_repair']='counters_recomputed_from_local_content'
            if Path(row['path']).suffix=='.npz':entry['transition_mask']='audit/masks/'+row['id']+'.npz'
            if Path(row['path']).suffix=='.tar':entry['training_use']='use_curated_miniwob_records_only'
            if row['path'].startswith('raw/github/') and status=='filtered' and not entry.get('archive_repair'):entry['training_use']='environment_requires_asset_review'
            if row['path']==png.get('source'):
                entry['asset_overlay']='audit/png_profile_repairs.json'
                entry['materialized_environments']={r['game']:r.get('directory') for r in png['environments']}
                entry['excluded_environment_prefixes']=[r['excluded_environment'] for r in png['excluded_assets']]
                entry['training_use']='use_materialized_environments_and_respect_exclusions'
            if status not in ('pass','filtered'):entry['training_use']='excluded'
            if entry.get('duplicate_of'):entry['usable_native_rows']=0
            if suffix in ('.parquet','.arrow','.npz','.array_record','.tar'):
                group=row['source']
                if group=='jat-project/jat-dataset':group+=':BabyAI' if '/babyai-' in row['path'] else ':Atari'
                summary=primary_sources.setdefault(group,dict(files=0,audited_files=0,raw_records=0,excluded_rows=0,usable_native_rows=0,train_rows=0,evaluation_rows=0,action_steps=0,record_unit=entry['record_unit'],usable_unit=entry['usable_unit']))
                summary['files']+=1
                if status in ('pass','filtered'):
                    summary['audited_files']+=1;summary['raw_records']+=result['stats'].get('records',0)
                    summary['action_steps']+=result['stats'].get('action_steps',0)
                    summary['excluded_rows']+=entry.get('excluded_original_rows',0)
                    usable=entry.get('usable_native_rows',0);summary['usable_native_rows']+=usable
                    if row.get('split')=='train':summary['train_rows']+=usable
                    elif row.get('split') in ('validation','val','test','probe_ledge'):summary['evaluation_rows']+=usable
            counts[status]=counts.get(status,0)+1;f.write(json.dumps(entry,ensure_ascii=False)+'\n')
    temp.replace(dest)
    summary=dict(updated_utc=stamp(),files=len(snapshot),counts=counts,catalog=str(dest),
        repaired_archives=len(repaired),remaining_archive_repair_errors=repairs.get('errors',[]),
        repaired_metadata_files=len(metadata_fixes),
        repaired_png_profile_checksums=len(png.get('replacements',[])),excluded_empty_assets=len(png.get('excluded_assets',[])),
        primary_source_summary=primary_sources,
        exact_file_duplicate_groups=duplicate_groups,
        note='Only completed audit entries are eligible; use curated_data.py to apply row replacements/exclusions. Native sources are not universal GGA action labels.')
    mini=DATA/'curated/miniwob/validation.json'
    if mini.exists():summary['miniwob']=json.loads(mini.read_text(encoding='utf-8'))
    atomic_json(DATA/'curated/validation_summary.json',summary)
    print(json.dumps({k:v for k,v in summary.items() if k!='miniwob'}))

if __name__=='__main__':main()
