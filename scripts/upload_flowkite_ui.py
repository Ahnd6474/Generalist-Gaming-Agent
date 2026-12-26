"""Upload the data/dependency payload to the explicitly supplied account."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.kaggle_identity import api_for
OUT=ROOT/'.tools/ui-expansion-flowkite-v1'


def main():
    p=argparse.ArgumentParser();p.add_argument('asset',choices=['data','dependencies']);a=p.parse_args()
    if a.asset=='data':
        src=ROOT/'.tools/ui-expansion-training-v1.zip';slug='gga-ui-expansion-training-v1';title='GGA UI Expansion Training V1'
        expected='a817cf4e10e179ad14e344bc121fc3c26be690c7a5a42650d88b11aca22bba5e'
    else:
        src=OUT/'ui-expansion-dependencies-v1.zip';slug='gga-ui-expansion-dependencies-v1';title='GGA UI Expansion Offline Dependencies'
        expected=json.loads((OUT/'dependencies-package.json').read_text())['sha256']
    if hashlib.sha256(src.read_bytes()).hexdigest()!=expected:raise ValueError('upload source differs from verified payload')
    stage=OUT/('upload-'+a.asset);stage.mkdir(parents=True,exist_ok=True)
    target=stage/src.name
    if not target.exists():shutil.copyfile(src,target)
    if hashlib.sha256(target.read_bytes()).hexdigest()!=expected:raise ValueError('upload staging differs')
    metadata={'id':'flowkite/'+slug,'title':title,'licenses':[{'name':'other'}],
              'description':'Private user-authorized game SFT assets. Preserve included source-specific licenses and notices. '
              'Contains no API credentials. Policy1110 initialization and offline model training. SHA256 '+expected}
    (stage/'dataset-metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    api=api_for('flowkite')
    result=api.dataset_create_new(str(stage),public=False,quiet=True,convert_to_csv=False)
    if result.error:raise RuntimeError(result.error)
    record={'asset':a.asset,'dataset':metadata['id'],'url':result.url,'sha256':expected,'bytes':src.stat().st_size}
    (OUT/(a.asset+'-upload.json')).write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps(record),flush=True)


if __name__=='__main__':main()
