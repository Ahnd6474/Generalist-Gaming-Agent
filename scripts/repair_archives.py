"""Recover pinned Git LFS objects and portable archive names into derived ZIPs."""
import concurrent.futures
import hashlib
import io
import json
import os
from pathlib import Path,PurePosixPath
import re
import shutil
import time
import urllib.parse
import urllib.request
import zipfile
from PIL import Image
from collect import DATA,STATE,atomic_json,connect,stamp

LFS=re.compile(rb'^version https://git-lfs.github.com/spec/v1\r?\noid sha256:([0-9a-f]{64})\r?\nsize ([0-9]+)\r?\n?$')

def fetch(job):
    target=DATA/'audit/lfs_objects'/job['sha256'];target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists() and target.stat().st_size==job['size'] and hashlib.sha256(target.read_bytes()).hexdigest()==job['sha256']:return target
    partial=target.with_suffix('.part')
    for attempt in range(3):
        try:
            with urllib.request.urlopen(urllib.request.Request(job['url'],headers={'User-Agent':'GGA-data-audit/1.0'}),timeout=90) as response,partial.open('wb') as f:
                digest=hashlib.sha256();size=0
                while True:
                    block=response.read(1024*1024)
                    if not block:break
                    size+=len(block)
                    if size>job['size']:raise ValueError('LFS object exceeds pinned size')
                    digest.update(block);f.write(block)
                f.flush();os.fsync(f.fileno())
            if size!=job['size'] or digest.hexdigest()!=job['sha256']:raise ValueError('LFS hash/size mismatch')
            partial.replace(target);return target
        except Exception:
            if attempt==2:raise
            time.sleep(1+attempt)

def main():
    c=connect();rows=[dict(r) for r in c.execute("SELECT * FROM files WHERE status='complete' AND path LIKE 'raw/github/%.zip'")]
    previous_path=DATA/'audit/archive_repairs.json'
    previous=json.loads(previous_path.read_text(encoding='utf-8')) if previous_path.exists() else {'repairs':[]}
    cached={r['source']:r for r in previous['repairs']}
    report=dict(started_utc=stamp(),archives_scanned=0,repairs=[],errors=[])
    for row in rows:
        replacements={};names={};jobs=[]
        with zipfile.ZipFile(DATA/row['path']) as z:
            for member in z.infolist():
                parts=PurePosixPath(member.filename).parts
                if member.file_size<512 and not member.is_dir():
                    match=LFS.fullmatch(z.read(member))
                    if match:
                        rel='/'.join(parts[1:]);sha=match[1].decode();size=int(match[2])
                        jobs.append(dict(member=member.filename,sha256=sha,size=size,url='https://media.githubusercontent.com/media/'+row['source']+'/'+row['revision']+'/'+urllib.parse.quote(rel,safe='/')))
                if ':' in member.filename and not member.filename.startswith('/') and '..' not in parts:
                    names[member.filename]=member.filename.replace(':','_')
            report['archives_scanned']+=1
            if not jobs and not names:continue
            existing=cached.get(row['path'])
            if existing and existing['source_sha256']==row['sha256']:
                corrected=DATA/existing['corrected']
                if corrected.exists() and hashlib.sha256(corrected.read_bytes()).hexdigest()==existing['corrected_sha256']:
                    report['repairs'].append(existing);continue
            # Count the pending collector bytes before allocating repair copies.
            pending=c.execute("SELECT SUM(MAX(0,COALESCE(expected_size,bytes)-bytes)) FROM files WHERE status!='complete'").fetchone()[0] or 0
            needed=sum(j['size'] for j in jobs)*2+row['bytes']
            if shutil.disk_usage(DATA).free-pending-needed<50_000_000_000:
                report['errors'].append(dict(path=row['path'],error='Repair would consume reserved space'));continue
            print(json.dumps(dict(repairing=row['path'],lfs_objects=len(jobs),renames=len(names))),flush=True)
            try:
                with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
                    for job,target in zip(jobs,pool.map(fetch,jobs)):replacements[job['member']]=target
                dest=DATA/'curated/github'/(row['source'].replace('/','__')+'-'+row['revision']+'.zip')
                dest.parent.mkdir(parents=True,exist_ok=True);temp=dest.with_suffix('.zip.part');seen=set()
                with zipfile.ZipFile(temp,'w',compression=zipfile.ZIP_DEFLATED) as out:
                    for member in z.infolist():
                        new=names.get(member.filename,member.filename)
                        if new in seen:raise ValueError('Renamed archive member collision')
                        seen.add(new)
                        if member.filename in replacements:
                            content=replacements[member.filename].read_bytes()
                            if Path(new).suffix.lower() in ('.png','.jpg','.jpeg','.webp'):
                                with Image.open(io.BytesIO(content)) as im:im.load()
                            out.writestr(new,content)
                        else:
                            with z.open(member) as src,out.open(new,'w') as dst:shutil.copyfileobj(src,dst)
                with zipfile.ZipFile(temp) as check:
                    if check.testzip():raise ValueError('Corrected archive CRC failed')
                temp.replace(dest)
                report['repairs'].append(dict(source=row['path'],source_sha256=row['sha256'],corrected=str(dest.relative_to(DATA)),
                    corrected_sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),lfs_objects=jobs,renamed_members=names,crc='passed'))
            except Exception as exc:report['errors'].append(dict(path=row['path'],error=str(exc)))
            atomic_json(DATA/'audit/archive_repairs.json',report)
    report['finished_utc']=stamp();atomic_json(DATA/'audit/archive_repairs.json',report)
    print(json.dumps(dict(archives_scanned=report['archives_scanned'],repaired=len(report['repairs']),errors=report['errors'])),flush=True)

if __name__=='__main__':main()
