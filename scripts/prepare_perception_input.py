"""Build a verified Linux CPython3.13 OCR input; run in the isolated OCR venv."""
from __future__ import annotations
import hashlib,json,shutil,subprocess,sys,zipfile
from importlib.metadata import version
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
PACKAGES=('rapidocr','onnxruntime','opencv-python-headless','numpy','Pillow','omegaconf',
    'PyYAML','shapely','pyclipper','requests','charset-normalizer','idna','urllib3','certifi',
    'packaging','protobuf','flatbuffers','tqdm','six','colorlog','colorama')


def main():
    root=ROOT/'.tools/perception';source=root/'bundle';target=root/'linux-input'
    if not (source/'ocr-bundle.json').is_file():
        raise FileNotFoundError('prepare_perception_models must run first')
    target.mkdir(exist_ok=True);wheels=target/'wheels';wheels.mkdir(exist_ok=True)
    pinned={name:version(name) for name in PACKAGES}
    requirements=root/'requirements-worker.lock.txt'
    requirements.write_text(''.join(f'{k}=={v}\n' for k,v in pinned.items()))
    command=[sys.executable,'-m','pip','download','--disable-pip-version-check','--only-binary=:all:',
        '--no-deps','--python-version','313','--implementation','cp','--abi','cp313','--abi','abi3','--abi','none']
    for platform in ('manylinux_2_28_x86_64','manylinux_2_27_x86_64','manylinux_2_24_x86_64',
            'manylinux_2_17_x86_64','manylinux2014_x86_64','manylinux2010_x86_64','manylinux1_x86_64'):
        command+=['--platform',platform]
    command+=['--dest',str(wheels),'-r',str(requirements)]
    result=subprocess.run(command,capture_output=True,text=True,encoding='utf-8')
    (root/'linux-download.log').write_text(result.stdout+result.stderr,encoding='utf-8')
    if result.returncode:
        raise RuntimeError('Linux wheel download failed; see '+str(root/'linux-download.log'))
    shutil.copytree(source,target/'ocr',dirs_exist_ok=True)
    shutil.copyfile(requirements,target/'requirements-worker.lock.txt')
    files={p.relative_to(target).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
        for p in target.rglob('*') if p.is_file() and p.name!='perception-input.json'}
    spec={'schema':'gga-perception-input-v1','python':'3.13','platform':'linux-x86_64',
        'isolated_worker_only':True,'packages':pinned,'ocr_bundle':'ocr','files_sha256':files}
    (target/'perception-input.json').write_text(json.dumps(spec,indent=2)+'\n')
    archive=root/'perception-offline-linux-py313.zip'
    with zipfile.ZipFile(archive.with_suffix('.zip.partial'),'w',zipfile.ZIP_DEFLATED) as z:
        for path in sorted(target.rglob('*')):
            if path.is_file():z.write(path,path.relative_to(target).as_posix())
    archive.with_suffix('.zip.partial').replace(archive)
    print(json.dumps({'archive':str(archive),'bytes':archive.stat().st_size,'wheel_count':len(list(wheels.glob('*.whl'))),
        'sha256':hashlib.sha256(archive.read_bytes()).hexdigest(),'executed_on_linux':False}))


if __name__=='__main__':main()
