"""Verify every published corrected candidate and recovered archive object."""
import gzip
import hashlib
import json
import sqlite3
import zipfile
import numpy as np
from PIL import Image
from collect import DATA,ROOT,atomic_json,stamp

def main():
    db=sqlite3.connect(DATA/'processed/miniwob/index.sqlite3')
    validation=json.loads((DATA/'curated/miniwob/validation.json').read_text(encoding='utf-8'))
    record_file=DATA/'curated/miniwob/records.jsonl.gz'
    record_sha=hashlib.sha256(record_file.read_bytes()).hexdigest()
    assert record_sha==validation['record_sha256'],'Curated records changed since publication'
    images={};keys=set();records=0
    with gzip.open(record_file,'rt',encoding='utf-8') as f:
        for line in f:
            row=json.loads(line);im=row['image'];path=DATA/im['path']
            if im['path'] not in images:
                raw=path.read_bytes();assert hashlib.sha256(raw).hexdigest()==im['sha256']
                with Image.open(path) as img:
                    img.load();assert img.format=='JPEG';dims=img.size
                images[im['path']]=dims
            assert images[im['path']]==(im['width'],im['height'])
            action=row['action'];assert action['tool'] in ('click','move','press_key')
            if action['tool'] in ('click','move'):
                assert 0<=action['params']['x']<im['width'] and 0<=action['params']['y']<im['height']
            else:assert isinstance(action['params']['key'],str)
            original=db.execute('SELECT gga_candidate,compatibility FROM steps WHERE episode_id=? AND step=?',(row['episode_id'],row['step'])).fetchone()
            assert original and json.loads(original[0])==action and original[1]=='official_static_valid'
            key=json.dumps([im['source_png_sha256'],row['task'],row['goal'],action],sort_keys=True)
            assert key not in keys;keys.add(key);records+=1
            assert row['provenance']['split']=='source_defined'
    assert records==validation['accepted_records'],'Published candidate count mismatch'
    assert validation['input_records']==records+validation['exact_duplicates']+validation['image_failures']
    report=json.loads((DATA/'audit/archive_repairs.json').read_text(encoding='utf-8'));objects=archives=0
    for repair in report['repairs']:
        path=DATA/repair['corrected'];assert hashlib.sha256(path.read_bytes()).hexdigest()==repair['corrected_sha256']
        with zipfile.ZipFile(path) as z:
            assert z.testzip() is None
            for job in repair['lfs_objects']:
                raw=z.read(job['member']);assert len(raw)==job['size'] and hashlib.sha256(raw).hexdigest()==job['sha256'];objects+=1
            for old,new in repair['renamed_members'].items():assert old not in z.namelist() and new in z.namelist()
        archives+=1
    masks=transitions=context=0
    snapshot=json.loads((DATA/'audit/snapshot.json').read_text(encoding='utf-8'))['files']
    for row in snapshot:
        if not row['path'].endswith('.npz'):continue
        with np.load(DATA/row['path'],allow_pickle=False) as original,np.load(DATA/'audit/masks'/(row['id']+'.npz'),allow_pickle=False) as mask:
            a=original['actions'];terminal=original['terminal'];ep=original['ep_id']
            expected=np.isin(a,np.arange(6)) & ~terminal & np.isfinite(original['rewards']) & np.isfinite(original['action_vecs']).all(axis=1)
            expected[:-1]&=ep[:-1]==ep[1:];expected[-1]=False
            assert mask['valid_transition'].dtype==np.dtype('bool')
            assert np.array_equal(mask['valid_transition'],expected)
            masks+=1;transitions+=int(expected.sum());context+=int((~expected).sum())
    result=dict(updated_utc=stamp(),candidate_records_verified=records,unique_jpegs_verified=len(images),
        curated_record_sha256_verified=record_sha,candidate_counts_matched=True,
        exact_duplicates_remaining=0,corrected_archives_verified=archives,pinned_lfs_objects_verified=objects,
        transition_masks_verified=masks,native_transitions_kept=transitions,non_action_context_frames=context,
        scope='Every published candidate, every JPEG, every corrected ZIP and recovered LFS object. Static action consistency; no game execution.')
    png_path=DATA/'audit/png_profile_repairs.json'
    if png_path.exists() and json.loads(png_path.read_text(encoding='utf-8')).get('source'):
        from repair_png_profiles import repair_iccp_crc
        png=json.loads(png_path.read_text(encoding='utf-8'));assets=environment_files=0
        with zipfile.ZipFile(DATA/png['source']) as archive:
            for replacement in png['replacements']:
                original=archive.read(replacement['member']);fixed,chunks,pixel_sha=repair_iccp_crc(original)
                assert hashlib.sha256(original).hexdigest()==replacement['source_sha256']
                published=(DATA/replacement['path']).read_bytes()
                assert published==fixed and hashlib.sha256(published).hexdigest()==replacement['sha256']
                assert pixel_sha==replacement['unchanged_compressed_pixel_stream_sha256'];assets+=1
            for empty in png['excluded_assets']:assert archive.getinfo(empty['member']).file_size==0
        for environment in png['environments']:
            for item in environment['files']:
                assert hashlib.sha256((DATA/item['path']).read_bytes()).hexdigest()==item['sha256'];environment_files+=1
        result.update(repaired_png_assets_verified=assets,materialized_environment_files_verified=environment_files,empty_assets_explicitly_excluded=len(png['excluded_assets']))
    official=DATA/'audit/official_asset_restore.json'
    if official.exists():
        assets=json.loads(official.read_text(encoding='utf-8'))
        for item in assets['verified_files']:
            raw=(ROOT/item['path']).read_bytes()
            assert len(raw)==item['bytes'] and hashlib.sha256(raw).hexdigest()==item['sha256']
        result['restored_official_assets_verified']=len(assets['verified_files'])
    atomic_json(DATA/'curated/verification.json',result);print(json.dumps(result))

if __name__=='__main__':main()
