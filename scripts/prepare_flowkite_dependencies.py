"""Bundle authorized local runtime/checkpoint assets for the isolated account."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import shutil
import zipfile

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'.tools/ui-expansion-flowkite-v1'


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    out=OUT/'dependencies'
    if out.exists():raise FileExistsError('use a fresh dependency bundle')
    out.mkdir(parents=True)
    checkpoint=ROOT/'.tools/grounded-resume-source-v1/source/checkpoints/sft-final'
    cert=json.loads((checkpoint/'checkpoint.json').read_text())
    if sha(checkpoint/'checkpoint.json')!='a3cd31a3a2a04b2dc0a2de58572142749fe4ec4a5cf92bfaf584ddf830814206':raise ValueError('source checkpoint differs')
    for name,digest in cert['files_sha256'].items():
        if sha(checkpoint/name)!=digest:raise ValueError('source checkpoint file differs')
    shutil.copytree(checkpoint,out/'checkpoint')
    shutil.copytree(ROOT/'.tools/perception/linux-input',out/'perception')
    shutil.copytree(ROOT/'.tools/kaggle-chromium-system-libs/bundle',out/'chromium-native')
    browser=out/'playwright';browser.mkdir()
    with zipfile.ZipFile(ROOT/'.tools/kaggle-playwright-offline/playwright-offline-flat.zip') as z:
        for item in z.infolist():
            target=(browser/item.filename).resolve()
            if not target.is_relative_to(browser.resolve()) or ((item.external_attr>>16)&0o170000)==0o120000:raise ValueError('unsafe browser archive')
        z.extractall(browser)
    wheels=out/'host-wheels';wheels.mkdir()
    for name,expected in [
        ('transformers-5.24.0-py3-none-any.whl','ff5ebedf9359f94bb63772b6380eba6e7104d010cbbb2cb82c788817ea7486f6'),
        ('peft-0.22.0-py3-none-any.whl','397f09710e3e1b6ad730211468839aa271732b51a50e99d4f44f2a6e8d9a9f0b')]:
        matches=[p for p in (ROOT/'.tools/loss-validation-v1/pm-wheels').rglob(name) if sha(p)==expected]
        if not matches:raise FileNotFoundError(name)
        shutil.copyfile(matches[0],wheels/name)
    for src in [*(ROOT/'.tools/kaggle-offline-wheels').glob('*.whl'),*(OUT/'extra-wheels').glob('*.whl')]:
        shutil.copyfile(src,wheels/src.name)
    manifest={'schema':'gga-flowkite-offline-dependencies-v1','scope':'Private authorized checkpoint and offline dependencies; no authentication material',
              'policy_version':1110,'checkpoint_adapter_sha256':cert['files_sha256']['adapter/adapter_model.safetensors'],
              'files_sha256':{p.relative_to(out).as_posix():sha(p) for p in sorted(out.rglob('*')) if p.is_file()}}
    (out/'flowkite-dependencies.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    archive=OUT/'ui-expansion-dependencies-v1.zip'
    with zipfile.ZipFile(archive.with_suffix('.zip.partial'),'w',zipfile.ZIP_DEFLATED) as z:
        for path in sorted(out.rglob('*')):
            if path.is_file():z.write(path,path.relative_to(out).as_posix())
    archive.with_suffix('.zip.partial').replace(archive)
    proof={'zip':str(archive.relative_to(ROOT)),'bytes':archive.stat().st_size,'sha256':sha(archive),
           'manifest_sha256':sha(out/'flowkite-dependencies.json'),'files':len(manifest['files_sha256'])}
    (OUT/'dependencies-package.json').write_text(json.dumps(proof,indent=2)+'\n')
    print(json.dumps(proof),flush=True)


if __name__=='__main__':main()
