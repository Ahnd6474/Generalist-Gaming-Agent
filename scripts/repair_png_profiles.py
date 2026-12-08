"""Repair only proven iCCP CRC defects; keep pixel/profile bytes unchanged."""
import gzip
import hashlib
import io
import json
import os
from pathlib import Path,PurePosixPath
import struct
import zipfile
import zlib
import cv2
import numpy as np
from PIL import Image,ImageCms
from collect import DATA,atomic_json,stamp
from audit_all import safe_member

def write_bytes_atomic(path,content):
    path.parent.mkdir(parents=True,exist_ok=True);temporary=path.with_suffix(path.suffix+'.part')
    with temporary.open('wb') as f:f.write(content);f.flush();os.fsync(f.fileno())
    temporary.replace(path)

def repair_iccp_crc(raw):
    if raw[:8]!=b'\x89PNG\r\n\x1a\n':raise ValueError('Not a PNG')
    fixed=bytearray(raw);offset=8;repaired=[];pixels=hashlib.sha256()
    while offset<len(raw):
        if offset+12>len(raw):raise ValueError('Truncated PNG chunk')
        n=struct.unpack('>I',raw[offset:offset+4])[0];kind=raw[offset+4:offset+8];end=offset+8+n
        if end+4>len(raw):raise ValueError('Truncated PNG payload')
        payload=raw[offset+8:end];crc=zlib.crc32(kind+payload)&0xffffffff
        old=struct.unpack('>I',raw[end:end+4])[0]
        if kind==b'IDAT':pixels.update(payload)
        if crc!=old:
            if kind!=b'iCCP':raise ValueError('Refuse to guess a repair for '+repr(kind))
            name,compressed=payload.split(b'\0',1)
            if not 1<=len(name)<=79 or compressed[:1]!=b'\0':raise ValueError('Invalid ICC compression metadata')
            decoder=zlib.decompressobj();profile=decoder.decompress(compressed[1:],4*1024*1024)
            if not decoder.eof or decoder.unused_data or len(profile)<128:raise ValueError('Invalid ICC payload')
            if struct.unpack('>I',profile[:4])[0]!=len(profile) or profile[36:40]!=b'acsp':raise ValueError('Invalid ICC header')
            ImageCms.ImageCmsProfile(io.BytesIO(profile))
            fixed[end:end+4]=struct.pack('>I',crc)
            repaired.append(dict(chunk='iCCP',crc_offset=end,old_crc=old,new_crc=crc,profile_sha256=hashlib.sha256(profile).hexdigest()))
        offset=end+4
    output=bytes(fixed)
    with Image.open(io.BytesIO(output)) as im:im.load()
    # The only modified bytes are CRC fields; IDAT and ICC payloads are intact.
    allowed={i for item in repaired for i in range(item['crc_offset'],item['crc_offset']+4)}
    assert all(a==b or i in allowed for i,(a,b) in enumerate(zip(raw,output)))
    return output,repaired,pixels.hexdigest()

def main():
    cv2.setNumThreads(1);result=None
    for p in (DATA/'audit/results').glob('*.json'):
        candidate=json.loads(p.read_text(encoding='utf-8'))
        if candidate['source']=='kunjgit/GameZone':result=candidate;break
    if result is None:
        if os.environ.get('GGA_PORTABLE_AUDIT')=='1':
            atomic_json(DATA/'audit/png_profile_repairs.json',dict(source=None,replacements=[],excluded_assets=[],environments=[]))
            return
        raise ValueError('GameZone has not finished its audit')
    report=dict(updated_utc=stamp(),source=result['path'],source_sha256=result['sha256'],replacements=[],excluded_assets=[],environments=[])
    with gzip.open(DATA/result['overlay'],'rt',encoding='utf-8') as f:issues=[json.loads(line) for line in f]
    with zipfile.ZipFile(DATA/result['path']) as archive:
        root=archive.namelist()[0].split('/')[0];fixes={};games=set()
        for issue in issues:
            member=issue['record'];raw=archive.read(member)
            if not raw:
                parts=PurePosixPath(member).parts
                report['excluded_assets'].append(dict(member=member,reason='empty_source_asset_no_reconstruction_evidence',excluded_environment='/'.join(parts[:3])+'/'))
                continue
            fixed,chunks,pixel_sha=repair_iccp_crc(raw)
            if not chunks:raise ValueError('No demonstrated CRC repair for '+member)
            native=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_UNCHANGED)
            if native is None:raise ValueError('Independent decoder cannot recover original pixels')
            if native.ndim==2:rgba=cv2.cvtColor(native,cv2.COLOR_GRAY2RGBA)
            else:rgba=cv2.cvtColor(native,cv2.COLOR_BGRA2RGBA if native.shape[2]==4 else cv2.COLOR_BGR2RGBA)
            with Image.open(io.BytesIO(fixed)) as im:assert np.array_equal(rgba,np.asarray(im.convert('RGBA')))
            relative=PurePosixPath(member).relative_to(root)
            if not safe_member(relative.as_posix()):raise ValueError('Unsafe asset path')
            dest=DATA/'curated/github_assets/kunjgit__GameZone'/Path(*relative.parts);write_bytes_atomic(dest,fixed)
            fixes[member]=dest;games.add(relative.parts[1])
            report['replacements'].append(dict(member=member,path=str(dest.relative_to(DATA)),
                source_sha256=hashlib.sha256(raw).hexdigest(),sha256=hashlib.sha256(fixed).hexdigest(),repairs=chunks,
                unchanged_compressed_pixel_stream_sha256=pixel_sha,independent_decoded_pixels_equal=True))
        for game in sorted(games):
            prefix=root+'/Games/'+game+'/'
            dest=DATA/'curated/environments'/root/game;files=[]
            for member in archive.infolist():
                if member.is_dir() or not member.filename.startswith(prefix):continue
                relative=member.filename[len(prefix):]
                if not safe_member(relative):raise ValueError('Unsafe environment path')
                content=fixes[member.filename].read_bytes() if member.filename in fixes else archive.read(member)
                output=dest/Path(*PurePosixPath(relative).parts);output.parent.mkdir(parents=True,exist_ok=True)
                if output.exists() and output.read_bytes()!=content:raise ValueError('Derived environment changed outside pipeline: '+str(output))
                if not output.exists():write_bytes_atomic(output,content)
                if output.suffix.lower() in ('.png','.jpg','.jpeg','.webp'):
                    with Image.open(output) as im:im.load()
                files.append(dict(path=str(output.relative_to(DATA)),sha256=hashlib.sha256(content).hexdigest()))
            provenance=dict(source=result['path'],source_sha256=result['sha256'],game=game,directory=str(dest.relative_to(DATA)),files=files,executed=False)
            atomic_json(dest/'DATA_PROVENANCE.json',provenance);report['environments'].append(provenance)
    atomic_json(DATA/'audit/png_profile_repairs.json',report)
    print(json.dumps(dict(repaired_images=len(report['replacements']),excluded_empty_assets=len(report['excluded_assets']),materialized_environments=len(report['environments']))))

if __name__=='__main__':main()
