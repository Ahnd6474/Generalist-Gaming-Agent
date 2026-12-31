"""Preserve a blocked local preparation; repin curated holdout before upload."""
import hashlib
import json
import shutil
import zipfile
from scripts.prepare_realtime_repair_sft import ROOT,OUT,curate_correction_holdout,sha,dump


def repair():
    if any((OUT/n).exists() for n in ['dataset-upload-intent.json','launch-intent.json','run-upload.json']):
        raise RuntimeError('only an unlaunched preparation can be repaired')
    previous=OUT/'preflight-revisions/pixel-overlap-v1';previous.mkdir(parents=True,exist_ok=False)
    d=json.loads((OUT/'deployment.json').read_text());nb_path=OUT/'deploy'/d['notebook_name']
    if sha(nb_path)!=d['notebook_sha256']:raise ValueError('unexpected notebook change')
    for p in [OUT/'deployment.json',OUT/'startup-config.json',nb_path,OUT/'preflight.log',OUT/'input/correction/manifest.json',OUT/'input/correction/validation.jsonl',OUT/'input/outcome-input-manifest.json']:
        dest=previous/p.relative_to(OUT);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,dest)
    stage=OUT/'input';curation=curate_correction_holdout(stage)
    p=stage/'outcome-input-manifest.json';spec=json.loads(p.read_text())
    spec['files_sha256']={p.relative_to(stage).as_posix():sha(p) for p in stage.rglob('*') if p.is_file() and p.name!='outcome-input-manifest.json'}
    dump(p,spec)
    archive=OUT/'upload/realtime-repair-input.zip'
    # The first archive was never uploaded. Keep its digest and source manifests;
    # raw episodes and native labels are preserved in their collection directory.
    dump(previous/'archive-identity.json',{'sha256':sha(archive),'not_uploaded':True})
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for p in stage.rglob('*'):
            if p.is_file():z.write(p,p.relative_to(stage).as_posix())
    with zipfile.ZipFile(archive) as z:
        if z.testzip():raise ValueError('repacked archive CRC failed')
        for name,digest in spec['files_sha256'].items():
            if hashlib.sha256(z.read(name)).hexdigest()!=digest:raise ValueError('repacked member changed')
    cfg=d['config'];cfg.update(human_manifest_sha256=sha(stage/'correction/manifest.json'),outcome_input_manifest_sha256=sha(stage/'outcome-input-manifest.json'))
    startup=json.loads((OUT/'startup-config.json').read_text());startup.update({k:cfg[k] for k in ['human_manifest_sha256','outcome_input_manifest_sha256']})
    dump(OUT/'startup-config.json',startup)
    nb=json.loads(nb_path.read_text());cell=next(c for c in nb['cells'] if c.get('id')=='branch-sft-config')
    suffix=''.join(cell['source']).split('\n',2)[2]
    cell['source']=('CFG='+repr(cfg)+'\nARCHIVE_SHA='+repr(sha(archive))+'\n'+suffix).splitlines(keepends=True)
    for c in nb['cells']:
        if c['cell_type']=='code':compile(''.join(c['source']),c.get('id','cell'),'exec')
    dump(nb_path,nb);shutil.copyfile(nb_path,ROOT/'kaggle/realtime_repair_sft.ipynb')
    d.update(notebook_sha256=sha(nb_path),human_archive_sha256=sha(archive),human_manifest_sha256=cfg['human_manifest_sha256'],input_manifest_sha256=cfg['outcome_input_manifest_sha256'])
    dump(OUT/'deployment.json',d);dump(OUT/'holdout-curation.json',curation)
    print('REALTIME_HOLDOUT_REPAIRED',curation)


if __name__=='__main__':repair()
