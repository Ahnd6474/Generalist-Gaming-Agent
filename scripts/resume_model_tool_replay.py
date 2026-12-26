"""Upload verified preserved data, then submit/monitor the repaired collector."""
import json
import time

from scripts.prepare_repaired_model_tool import OUT,DATASET
from scripts.kaggle_identity import api_for
from scripts.run_model_tool_sft import validate,main as run


def dump(path,value):path.write_text(json.dumps(value,indent=2)+'\n',encoding='utf-8')


def main():
    validate(OUT)
    api=api_for('flowkite');receipt=OUT/'dataset-upload.json'
    if not receipt.is_file():
        intent=OUT/'dataset-upload-intent.json'
        if intent.is_file():raise RuntimeError('ambiguous dataset upload; inspect owned Dataset before retrying')
        dump(intent,{'dataset':DATASET,'automatic_duplicate_retry':False})
        result=api.dataset_create_new(str(OUT/'reuse-upload'),public=False,quiet=True,convert_to_csv=False)
        if getattr(result,'error',None):raise RuntimeError(result.error)
        dump(receipt,{'dataset':DATASET,'url':result.url,'private':True,
            'archive_sha256':json.loads((OUT/'reuse-certificate.json').read_text())['reuse_archive_sha256']})
        print('REPAIRED_DATASET_UPLOADED',result.url,flush=True)
    deadline=time.monotonic()+1800
    while True:
        try:
            if str(api.dataset_status(DATASET))=='ready':break
        except Exception as error:
            if getattr(getattr(error,'response',None),'status_code',None) not in {403,429}:raise
        if time.monotonic()>deadline:raise TimeoutError('preserved record Dataset still processing')
        print('WAITING_FOR_REPAIRED_INPUT',DATASET,flush=True);time.sleep(15)
    print('REPAIRED_DATASET_READY',DATASET,flush=True)
    run(OUT)


if __name__=='__main__':main()
