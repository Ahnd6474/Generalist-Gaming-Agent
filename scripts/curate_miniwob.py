"""Decode every exported candidate, serialize JPEG, and exclude exact duplicates.

This remains an external GUI candidate dataset, not official game trajectories.
Source split and task context stay intact; no held state or timing is fabricated.
"""
import gzip
import hashlib
import io
import json
import os
from pathlib import PurePosixPath
import sqlite3
import tarfile
from PIL import Image, ImageFile
from collect import DATA,atomic_json,stamp

ImageFile.LOAD_TRUNCATED_IMAGES=False

def main():
    out=DATA/'curated/miniwob';out.mkdir(parents=True,exist_ok=True)
    source=DATA/'processed/miniwob/successful_schema_candidates.jsonl.gz'
    target=out/'records.jsonl.gz';temp=out/'records.jsonl.gz.part'
    issues=out/'excluded.jsonl.gz';issues_temp=out/'excluded.jsonl.gz.part'
    c=sqlite3.connect(out/'progress.sqlite3');c.execute('PRAGMA journal_mode=WAL')
    c.execute('CREATE TABLE IF NOT EXISTS images(sha TEXT PRIMARY KEY,path TEXT,width INTEGER,height INTEGER,jpeg_sha TEXT)');c.commit()
    archive=None;archive_name=None;members={};seen={};stats=dict(input_records=0,accepted_records=0,exact_duplicates=0,image_failures=0,images_reencoded=0)
    with gzip.open(source,'rt',encoding='utf-8') as src,gzip.open(temp,'wt',encoding='utf-8') as dst,gzip.open(issues_temp,'wt',encoding='utf-8') as rejected:
        for line in src:
            item=json.loads(line);stats['input_records']+=1;image=item['image']
            if image['archive']!=archive_name:
                if archive:archive.close()
                archive_name=image['archive'];archive=tarfile.open(DATA/archive_name,'r:')
                members={m.name:m for m in archive.getmembers() if m.isfile()}
            try:
                raw=archive.extractfile(members[image['member']]).read()
                digest=hashlib.sha256(raw).hexdigest()
                entry=c.execute('SELECT path,width,height,jpeg_sha FROM images WHERE sha=?',(digest,)).fetchone()
                if entry and (DATA/entry[0]).exists():
                    jpg=DATA/entry[0]
                    if hashlib.sha256(jpg.read_bytes()).hexdigest()!=entry[3]:entry=None
                else:entry=None
                if entry is None:
                    with Image.open(io.BytesIO(raw)) as im:
                        im.load()
                        if im.size!=(image['width'],image['height']):raise ValueError('Image/index dimensions disagree')
                        rgb=im.convert('RGB');jpeg=io.BytesIO();rgb.save(jpeg,format='JPEG',quality=95,subsampling=0)
                    encoded=jpeg.getvalue()
                    with Image.open(io.BytesIO(encoded)) as check:
                        check.load()
                        if check.format!='JPEG' or check.size!=(image['width'],image['height']):raise ValueError('JPEG roundtrip mismatch')
                    jpg=out/'images'/digest[:2]/(digest+'.jpg');jpg.parent.mkdir(parents=True,exist_ok=True)
                    part=jpg.with_suffix('.jpg.part');part.write_bytes(encoded);part.replace(jpg)
                    entry=(str(jpg.relative_to(DATA)),image['width'],image['height'],hashlib.sha256(encoded).hexdigest())
                    with c:c.execute('INSERT OR REPLACE INTO images VALUES(?,?,?,?,?)',(digest,*entry))
                    stats['images_reencoded']+=1
                key=hashlib.sha256(json.dumps([digest,item['task'],item['goal'],item['action']],sort_keys=True,ensure_ascii=False).encode()).hexdigest()
                if key in seen:
                    stats['exact_duplicates']+=1;rejected.write(json.dumps(dict(episode_id=item['episode_id'],step=item['step'],reason='exact_image_goal_task_action_duplicate',duplicate_of=seen[key]))+'\n');continue
                seen[key]=dict(episode_id=item['episode_id'],step=item['step'])
                item['source_image']=image
                item['image']=dict(path=entry[0],width=entry[1],height=entry[2],format='JPEG',sha256=entry[3],source_png_sha256=digest)
                item['validation']='full_image_decode_and_official_static_action_checks'
                item['limitations']=['No GGA real-time or held-state validation','source_defined split; not an official training split']
                dst.write(json.dumps(item,ensure_ascii=False)+'\n');stats['accepted_records']+=1
            except Exception as exc:
                stats['image_failures']+=1;rejected.write(json.dumps(dict(episode_id=item['episode_id'],step=item['step'],reason=str(exc)))+'\n')
            if stats['input_records']%1000==0:
                atomic_json(out/'progress.json',dict(updated_utc=stamp(),**stats));print(json.dumps(stats),flush=True)
    if archive:archive.close()
    c.close();temp.replace(target);issues_temp.replace(issues)
    atomic_json(out/'validation.json',dict(updated_utc=stamp(),**stats,records=str(target),
        source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        exact_dedup_key='source PNG SHA256 + task + goal + mapped action',
        scope='Every input candidate decoded or verified via persistent decoded-image cache; every JPEG checked. Original files preserved. JPEG is a lossy format conversion, no resize.',
        record_sha256=hashlib.sha256(target.read_bytes()).hexdigest()))
    print(json.dumps(stats),flush=True)

if __name__=='__main__':main()
