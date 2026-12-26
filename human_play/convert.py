"""Convert saved human sessions in bulk; dataset auditing is deliberately deferred."""
import argparse
from pathlib import Path
from datetime import datetime,timezone
import uuid

from human_play.paths import ROOT,HOME,configure_runtime
configure_runtime()
from human_play.recording import convert_plays


def main():
    p=argparse.ArgumentParser();p.add_argument('source',type=Path,nargs='*');p.add_argument('--out',type=Path)
    p.add_argument('--no-zip',action='store_true');p.add_argument('--annotations',type=Path,default=HOME/'annotations')
    a=p.parse_args();sessions=[]
    for source in a.source or [HOME/'recordings']:
        if (source/'session.json').is_file():sessions.append(source)
        else:sessions.extend(sorted(p.parent for p in source.glob('*/session.json')))
    if not sessions:raise ValueError('저장한 session.json이 있는 기록 폴더를 지정해 주세요.')
    if a.out is None:a.out=HOME/'converted'/('batch-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')+'-'+uuid.uuid4().hex[:6])
    if not a.out.resolve().is_relative_to(ROOT):raise ValueError('project output required')
    result=convert_plays(sessions,a.out,make_zip=not a.no_zip,annotations=a.annotations)
    print(f'CONVERTED rows={result["rows"]}, sessions={len(sessions)}, audit=deferred, out={a.out.resolve()}')


if __name__=='__main__':main()
