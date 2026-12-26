"""Upload the verified offline bundle as a private Kaggle Dataset."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

ROOT=Path(__file__).resolve().parents[1]


def main():
    from kaggle.api.kaggle_api_extended import KaggleApi
    parser=argparse.ArgumentParser();parser.add_argument('--version',action='store_true')
    a=parser.parse_args()
    src=ROOT/'.tools/ui-expansion-training-v1.zip'
    expected='a817cf4e10e179ad14e344bc121fc3c26be690c7a5a42650d88b11aca22bba5e'
    if hashlib.sha256(src.read_bytes()).hexdigest()!=expected:raise ValueError('bundle ZIP differs from verified payload')
    root=ROOT/'.tools/ui-expansion-kaggle-v1';stage=root/'dataset';stage.mkdir(parents=True,exist_ok=True)
    target=stage/src.name
    if not target.exists():shutil.copyfile(src,target)
    if hashlib.sha256(target.read_bytes()).hexdigest()!=expected:raise ValueError('staged payload differs')
    metadata={'id':'dannyahn/gga-ui-expansion-training-v1','title':'GGA UI Expansion Training V1',
              'licenses':[{'name':'other'}],
              'description':'Private offline SFT bundle: 37 training games / 38 evaluation games, 2940 training rows and 772 validation rows. '
              'Includes repaired UI harness, Painter v3, Diegeist and Phaser platformer verified bounded demonstrations. '
              'No model weights. Source-specific MIT, GPL-3.0 and CC-BY notices and corresponding sources are retained in the ZIP; '
              'this dataset is not relicensed under a single permissive license. Scripted successes are not neural-policy or official Kaggle scores. '
              'ZIP SHA256: '+expected}
    (stage/'dataset-metadata.json').write_text(json.dumps(metadata,indent=2)+'\n',encoding='utf-8')
    api=KaggleApi();api.authenticate()
    if a.version:
        result=api.dataset_create_version(str(stage),'Verified all-game UI expansion bundle',quiet=True,convert_to_csv=False,delete_old_versions=False)
    else:
        result=api.dataset_create_new(str(stage),public=False,quiet=True,convert_to_csv=False)
    record={'dataset':metadata['id'],'url':getattr(result,'url',None),'status':str(getattr(result,'status',None)),
            'error':str(getattr(result,'error',None)),'zip_sha256':expected,'bytes':src.stat().st_size}
    (root/'dataset-upload.json').write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps(record),flush=True)
    if getattr(result,'error',None):raise RuntimeError(str(result.error))


if __name__=='__main__':main()
