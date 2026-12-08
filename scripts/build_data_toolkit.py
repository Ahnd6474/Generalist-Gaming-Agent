"""Build the self-contained pipeline and stage the replacement data directory."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile
from data_toolkit import TOOLS

ROOT=Path(__file__).resolve().parents[1]


def main():
    from portable_collect import load_manifest
    rows,_=load_manifest(ROOT/'config/collection.lock.json')
    output=ROOT/'dist';work=ROOT/'.tools/toolkit-build';work.mkdir(parents=True,exist_ok=True)
    command=[sys.executable,'-m','PyInstaller','--noconfirm','--onedir','--console','--noupx',
             '--name','GGA-Toolkit-Windows-x64','--distpath',str(output),'--workpath',str(work/'work'),
             '--specpath',str(work),'--add-data',str(ROOT/'config/collection.lock.json')+';.',
             '--add-data',str(ROOT/'config/reviewed_protocol')+';reviewed_protocol']
    for tool in TOOLS:command+=['--hidden-import',tool]
    command+=[str(ROOT/'scripts/data_toolkit.py')]
    subprocess.run(command,check=True,cwd=ROOT)
    package=output/'GGA-Toolkit-Windows-x64'
    shutil.copy2(ROOT/'LICENSE',package/'LICENSE.txt')
    shutil.copy2(Path(sys.base_prefix)/'LICENSE.txt',package/'PYTHON-LICENSE.txt')
    shutil.copy2(ROOT/'docs/DATA_TOOLKIT.md',package/'README.md')
    source=package/'source';source.mkdir(exist_ok=True)
    for name in (*TOOLS,'collect','portable_collect','data_toolkit','arrayrecord_portable','audit_arrayrecord','curated_data'):
        shutil.copy2(ROOT/'scripts'/(name+'.py'),source/(name+'.py'))
    archive=package.with_suffix('.zip')
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(package.rglob('*')):
            if p.is_file() and 'workspace' not in p.relative_to(package).parts:
                z.write(p,p.relative_to(output))
    staging=ROOT/'.tools/publish-data';collector=staging/'collector';collector.mkdir(parents=True,exist_ok=True)
    parts=[]
    with archive.open('rb') as f:
        for i,block in enumerate(iter(lambda:f.read(45*1024*1024),b''),1):
            name=f'GGA-Toolkit.zip.{i:03d}';(collector/name).write_bytes(block)
            parts.append(dict(name=name,bytes=len(block),sha256=hashlib.sha256(block).hexdigest()))
    info=dict(version=2,archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
              archive_bytes=archive.stat().st_size,folder=package.name,executable=package.name+'.exe',
              files=len(rows),dataset_bytes=sum(r['expected_size'] for r in rows),parts=parts)
    (collector/'package.json').write_text(json.dumps(info,indent=2)+'\n',encoding='utf-8')
    shutil.copy2(ROOT/'scripts/launch_data_toolkit.ps1',collector/'Launch.ps1')
    shutil.copy2(ROOT/'docs/DATA_TOOLKIT.md',staging/'README.md')
    for label,cmd in [('Start','run'),('Collect-Only','collect'),('Process','process'),('Verify','verify'),('Status','status'),('Stop','stop'),('Plan','plan')]:
        (staging/(label+'.cmd')).write_text('@echo off\npowershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0collector\\Launch.ps1" -Command '+cmd+'\npause\n',encoding='ascii')
    for label,mode in [('Enable-Autostart','EnableAutostart'),('Disable-Autostart','DisableAutostart')]:
        (staging/(label+'.cmd')).write_text('@echo off\npowershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0collector\\Launch.ps1" -'+mode+'\npause\n',encoding='ascii')
    print(json.dumps(info,indent=2))


if __name__=='__main__':main()
