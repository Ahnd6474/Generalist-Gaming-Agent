"""Publish an honest coverage/repair summary without hiding original defects."""
from collections import Counter
import gzip
import json
from pathlib import Path
from audit_all import current_result
from collect import DATA,connect,atomic_json,stamp


def main():
    audit=DATA/'audit'
    snapshot=json.loads((audit/'snapshot.json').read_text(encoding='utf-8'))['files']
    catalog={x['id']:x for line in (DATA/'curated/catalog.jsonl').read_text(encoding='utf-8').splitlines() for x in [json.loads(line)]}
    archive=json.loads((audit/'archive_repairs.json').read_text(encoding='utf-8'))
    archive_fixes={x['source']:x for x in archive['repairs']}
    png=json.loads((audit/'png_profile_repairs.json').read_text(encoding='utf-8'))
    png_fixes={x['member'] for x in png['replacements']}
    png_exclusions={x['member'] for x in png['excluded_assets']}
    dispositions=Counter();unresolved=[];pending=[];errors=[]
    for row in snapshot:
        result=current_result(row)
        if result is None:pending.append(row['path']);continue
        if result['status']=='error':errors.append({'path':row['path'],'error':result['error']});continue
        with gzip.open(DATA/result['overlay'],'rt',encoding='utf-8') as f:
            for line in f:
                issue=json.loads(line);key=issue['record'];resolution=None
                fix=archive_fixes.get(row['path'])
                if fix:
                    if key in fix['renamed_members']:resolution='portable_archive_name'
                    elif any(x['member']==key for x in fix['lfs_objects']):resolution='restored_pinned_lfs_file'
                if row['path']==png['source']:
                    if key in png_fixes:resolution='repaired_png_profile_crc'
                    elif key in png_exclusions:resolution='excluded_environment_with_empty_asset'
                suffix=Path(row['path']).suffix
                entry=catalog[row['id']]
                if suffix in ('.parquet','.arrow','.jsonl') and (isinstance(key,int) or isinstance(key,list)) and entry.get('overlay')==result['overlay']:
                    if issue['operation']=='exclude':resolution='excluded_native_row'
                    elif issue['operation']=='replace_field':resolution='repaired_native_field'
                if suffix=='.npz' and entry.get('transition_mask'):resolution='excluded_invalid_transition'
                if suffix=='.tar' and entry['training_use']=='use_curated_miniwob_records_only' and issue['code'] in ('missing_source_screenshot','unverified_image_alignment','source_execution_error'):
                    resolution='raw_rollout_excluded_use_verified_candidates'
                if resolution:dispositions[resolution]+=1
                else:unresolved.append({'path':row['path'],**issue})
    c=connect();counts={r['status']:r['n'] for r in c.execute('SELECT status,COUNT(*) AS n FROM files GROUP BY status')}
    captured={r['id'] for r in snapshot}
    newer=[r['path'] for r in c.execute("SELECT id,path FROM files WHERE status='complete'") if r['id'] not in captured];c.close()
    metadata=json.loads((audit/'metadata_verification.json').read_text(encoding='utf-8'))
    verified=json.loads((DATA/'curated/verification.json').read_text(encoding='utf-8'))
    result=dict(updated_utc=stamp(),snapshot_files=len(snapshot),snapshot_bytes=sum(r['bytes'] for r in snapshot),
        fully_audited_files=len(snapshot)-len(pending)-len(errors),pending_files=pending,source_errors=errors,
        issue_dispositions=dict(dispositions),unresolved_issues=unresolved,archive_repair_errors=archive['errors'],
        metadata_problems=metadata['problems'],derived_verification=verified,
        snapshot_audit_and_repairs_complete=not(pending or errors or unresolved or archive['errors'] or metadata['problems']),
        completed_downloads_outside_snapshot=newer,collector_status_counts=counts,
        limits=['Native datasets retain native actions; they are not all converted to GGA.',
                'GGA candidates passed schema/static checks, not live held-state/timing execution.',
                'Provider success/reward and semantic label accuracy were not independently adjudicated.',
                'Exact file and MiniWoB candidate duplicates checked; no global semantic/near-duplicate guarantee.',
                'All structured training records and training images checked; environment games were not executed.'])
    atomic_json(audit/'completion_summary.json',result)
    print(json.dumps({k:v for k,v in result.items() if k not in ('pending_files','derived_verification','limits','completed_downloads_outside_snapshot')}))
    if unresolved or errors or archive['errors'] or metadata['problems']:raise SystemExit(1)


if __name__=='__main__':main()
