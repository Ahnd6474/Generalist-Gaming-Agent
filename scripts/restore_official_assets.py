"""Restore missing local harness assets from the verified official ZIP only."""
import hashlib
import json
import os
from pathlib import PurePosixPath
import zipfile
from collect import ROOT,DATA,atomic_json,stamp

OFFICIAL_SHA256='4389ccac9f11cadcd38c4a4cfd1fd742e86c602c0cd0381c607087a9e32301bb'

def digest_file(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
    return h.hexdigest()

def parse_manifest(text):
    result={}
    for line in text.splitlines():
        if not line.strip():continue
        digest,name=line.split(None,1)
        if name in result:raise ValueError('Duplicate asset hash entry')
        result[name]=digest
    return result

def main():
    source=DATA/'official/generalist-gaming-agent.zip'
    if digest_file(source)!=OFFICIAL_SHA256:raise ValueError('Official ZIP fingerprint differs from reviewed source')
    harness=ROOT/'generalist-gaming-agent';target=(harness/'assets').resolve()
    expected=parse_manifest((harness/'assets.sha256').read_text(encoding='utf-8'))
    report=dict(updated_utc=stamp(),source=str(source.relative_to(DATA)),source_sha256=OFFICIAL_SHA256,
        restored_files=0,already_valid_files=0,verified_files=[],executed=False)
    with zipfile.ZipFile(source) as z:
        if parse_manifest(z.read('assets.sha256').decode('utf-8'))!=expected:
            raise ValueError('Harness and official asset manifests differ')
        members={m.filename for m in z.infolist() if m.filename.startswith('assets/') and not m.is_dir()}
        if members!={'assets/'+name for name in expected}:raise ValueError('Asset manifest coverage mismatch')
        for name,expected_hash in expected.items():
            rel=PurePosixPath(name);path=target.joinpath(*rel.parts).resolve()
            if rel.is_absolute() or '..' in rel.parts or any(':' in s for s in rel.parts) or not path.is_relative_to(target):
                raise ValueError('Unsafe official asset path')
            raw=z.read('assets/'+name)
            if hashlib.sha256(raw).hexdigest()!=expected_hash:raise ValueError('Official asset hash mismatch: '+name)
            if path.exists():
                if digest_file(path)!=expected_hash:raise ValueError('Preserving externally modified asset: '+name)
                report['already_valid_files']+=1
            else:
                path.parent.mkdir(parents=True,exist_ok=True);temporary=path.with_suffix(path.suffix+'.restore.part')
                with temporary.open('wb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
                temporary.replace(path);report['restored_files']+=1
            if digest_file(path)!=expected_hash:raise ValueError('Restored asset verification failed')
            report['verified_files'].append(dict(path=str(path.relative_to(ROOT)),sha256=expected_hash,bytes=len(raw)))
    atomic_json(DATA/'audit/official_asset_restore.json',report)
    print(json.dumps(dict(restored=report['restored_files'],already_valid=report['already_valid_files'],verified=len(report['verified_files']))))

if __name__=='__main__':main()
