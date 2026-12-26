"""Prepare one inference-server reliability experiment; never submits."""
import hashlib
import json
from pathlib import Path
import shutil
import zipfile

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'.tools/official-guarded-flowkite-v1'


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    original=ROOT/'.tools/official-submission-v4'
    package=original/'upload/policy1110-submission.zip'
    deployment=json.loads((original/'deployment.json').read_text())
    assert sha(package)==deployment['zip_sha256']
    with zipfile.ZipFile(package) as z:
        manifest=json.loads(z.read('submission-manifest.json'))
        assert hashlib.sha256(z.read('submission-manifest.json')).hexdigest()==deployment['package_manifest_sha256']
        for name,expected in manifest['files_sha256'].items():
            assert hashlib.sha256(z.read(name)).hexdigest()==expected,name
        assert json.loads(z.read('inference.json'))['official_request_budget_s']==45
        assert b'class RequestBudget:' in z.read('official_agent.py')
        assert manifest['training_or_games_included'] is False
    upload=OUT/'upload';upload.mkdir(parents=True,exist_ok=True)
    target=upload/package.name
    if not target.exists():shutil.copyfile(package,target)
    assert sha(target)==sha(package)
    meta={'id':'flowkite/gga-policy1110-guarded-inference-v1','title':'GGA Policy1110 Guarded Inference V1',
          'licenses':[{'name':'other'}],
          'description':'Private policy1110 inference-only package, original model weights and bounded45s request handling. '
                        'No optimizer, training labels, game assets or privileged score readers. Original licenses retained.'}
    (upload/'dataset-metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
    nb=json.loads((original/'deploy/official-policy1110.ipynb').read_text(encoding='utf-8'))
    for c in nb['cells']:
        if c['cell_type']!='code':continue
        text=''.join(c['source'])
        text=text.replace("INPUT_ROOT/'datasets/dannyahn'","INPUT_ROOT/'datasets/flowkite'")
        text=text.replace("PACKAGE_INPUT=dataset('gga-policy1110-submission-v1')", "PACKAGE_INPUT=dataset('gga-policy1110-guarded-inference-v1')")
        for name in ['gga-loss-audit-wheels-v1','bitsandbytes','gga-perception-offline-v1']:
            text=text.replace("dataset('"+name+"')","dataset('gga-ui-expansion-dependencies-v1')")
        # Fail on unexpected hardware before expensive package/model work.
        if 'START=time.time()' in text:
            text=text.replace('START=time.time()',"START=time.time()\nimport torch\nassert torch.cuda.is_available()\nprint('ALLOCATED_GPU',torch.cuda.get_device_name(0),flush=True)\nassert 'RTX PRO 6000' in torch.cuda.get_device_name(0).upper()")
        compile(text,c['id'],'exec');c.update(source=text.splitlines(keepends=True),outputs=[],execution_count=None)
    nb['cells'][0]['source']=['# Policy1110 guarded official submission\n',
        'Inference-server reliability experiment. Unchanged policy1110 weights, bounded45s requests, '
        'offline RTX Pro6000, unmodified official server. Normal execution only creates a placeholder; '
        'official scoring requires a separate competition submission.\n']
    folder=OUT/'deploy';folder.mkdir(exist_ok=True)
    (folder/'official-policy1110.ipynb').write_text(json.dumps(nb,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    km=json.loads((original/'deploy/kernel-metadata.json').read_text())
    km.update(id='flowkite/gga-policy1110-official-guarded',title='GGA Policy1110 Official Guarded',
              dataset_sources=[meta['id'],'flowkite/gga-ui-expansion-dependencies-v1'],kernel_sources=[])
    (folder/'kernel-metadata.json').write_text(json.dumps(km,indent=2)+'\n')
    deployment.update(kernel=km['id'],notebook_sha256=sha(folder/'official-policy1110.ipynb'),
                      experiment='server reliability, policy1110 +45s request guard',submitted=False)
    (OUT/'deployment.json').write_text(json.dumps(deployment,indent=2)+'\n')
    print(json.dumps({'prepared':str(OUT.relative_to(ROOT)),'policy':1110,'request_budget_s':45,
                      'package_sha256':sha(package),'bytes':package.stat().st_size}))


if __name__=='__main__':main()
