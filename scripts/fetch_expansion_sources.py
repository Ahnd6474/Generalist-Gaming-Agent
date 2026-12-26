"""Fetch only the SHA-pinned small source allowlist for the style expansion."""
from __future__ import annotations
import argparse,hashlib,json,urllib.request
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--lock',type=Path,default=ROOT/'config/expansion_sources.lock.json')
    p.add_argument('--out',type=Path,default=ROOT/'external_games/independent-v2')
    a=p.parse_args();lock=json.loads(a.lock.read_text(encoding='utf-8'));downloaded=0;verified=0
    for spec in lock['sources']:
        name=spec['repo'].split('/')[-1];root=(a.out/name/'upstream').resolve()
        if len(spec['files_sha256'])>100:raise ValueError('source allowlist too large')
        for entry,expected in spec['files_sha256'].items():
            dest=(root/entry).resolve()
            if not dest.is_relative_to(root) or dest.suffix.lower() in {'.mp3','.ogg','.wav','.flac','.m4a'} or 'audio' in entry.lower():
                raise ValueError('disallowed source path')
            if dest.exists():raw=dest.read_bytes()
            else:
                url=f"https://raw.githubusercontent.com/{spec['repo']}/{spec['commit']}/{entry}"
                with urllib.request.urlopen(url,timeout=30) as response:raw=response.read(2*1024*1024+1)
                if len(raw)>2*1024*1024:raise ValueError('source file exceeds cap')
            if hashlib.sha256(raw).hexdigest()!=expected:raise ValueError('source SHA differs: '+entry)
            if not dest.exists():
                dest.parent.mkdir(parents=True,exist_ok=True);tmp=dest.with_suffix(dest.suffix+'.partial');tmp.write_bytes(raw);tmp.replace(dest);downloaded+=len(raw)
            verified+=1
        manifest=a.out/name/'source-manifest.json';manifest.parent.mkdir(parents=True,exist_ok=True)
        manifest.write_text(json.dumps(spec,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'verified_files':verified,'downloaded_bytes':downloaded,'audio_downloaded':False}))


if __name__=='__main__':main()
