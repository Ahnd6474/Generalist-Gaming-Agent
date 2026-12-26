"""Download only verified resume material from a stopped, owned Kaggle run."""
import argparse
import datetime as dt
import json
import shutil
import sys
import zipfile
from pathlib import Path,PurePosixPath
from scripts.build_game_pipeline import ROOT,sha
sys.path.insert(0,str(ROOT/'kaggle'))
from pipeline_common import dump
from grounded_budget import verify_checkpoint

ESSENTIAL={'data-quality.json','correction-train.json','correction-validation.json',
    'validation-before-sft.json','validation-after-sft.json','sft-training.json',
    'frozen-evaluation.json','group-ppo-evaluation.json','sft-evaluation.json',
    'environment.json','status.json','group-ppo-training.json','probability-preflight.json'}


def prepare(out,dataset):
    out=out.resolve()
    if not out.is_relative_to(ROOT) or out.exists():raise ValueError('new project output required')
    from kaggle.api.kaggle_api_extended import KaggleApi
    from kagglesdk.kernels.types.kernels_api_service import ApiListKernelSessionOutputRequest
    import requests
    api=KaggleApi();api.authenticate();kernel='dannyahn/gga-grounded-correction-sft-ppo'
    state=str(api.kernels_status(kernel+'/1').status)
    if state.endswith(('.RUNNING','.QUEUED','.CANCEL_REQUESTED')):raise ValueError('source GPU must be stopped first')
    files={};token=None;prefix='gga-grounded-results/'
    with api.build_kaggle_client() as client:
        for _ in range(1000):
            req=ApiListKernelSessionOutputRequest();req.user_name='dannyahn';req.kernel_slug=kernel.split('/')[1]
            req.version_label=api._kernel_version_label('1');req.page_size=200
            if token:req.page_token=token
            response=client.kernels.kernels_api_client.list_kernel_session_output(req)
            for item in response.files or []:
                if item.file_name.startswith(prefix):files[item.file_name[len(prefix):]]=item.url
            token=response.next_page_token
            if not token:break
    required={'data-quality.json','correction-train.json','correction-validation.json','frozen-evaluation.json','group-ppo-evaluation.json'}
    if not required<=files.keys():raise ValueError('source output publication incomplete; retry later')
    cache=out/'download';bundle=out/'source';bundle.mkdir(parents=True)
    def download(name):
        dest=(cache/name).resolve()
        if not dest.is_relative_to(cache.resolve()):raise ValueError('unsafe output path')
        r=requests.get(files[name],timeout=180);r.raise_for_status()
        dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(r.content)
        return dest
    for name in sorted(files):
        selected=name in ESSENTIAL or (name.startswith('public-demonstrations/') and name.endswith('/factual.json')
            and any('/'+str(seed)+'/' in name for seed in [1971004,1971104,1971204]))
        if selected:
            src=download(name);dest=bundle/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(src,dest)
    candidates=[]
    if 'checkpoints/sft-final/checkpoint.json' in files:candidates.append('checkpoints/sft-final')
    periodic=sorted({str(PurePosixPath(name).parent) for name in files if name.startswith('checkpoints/sft-')
        and name.endswith('/checkpoint.json') and PurePosixPath(name).parent.name!='sft-final'},
        key=lambda name:int(PurePosixPath(name).name.split('-')[-1]),reverse=True)
    candidates.extend(periodic);chosen=None
    for folder in candidates:
        try:
            for name in files:
                if name.startswith(folder+'/'):download(name)
            info=verify_checkpoint(cache/folder)
        except (ValueError,OSError,requests.RequestException) as error:
            print('RESUME_CHECKPOINT_REJECTED',folder,type(error).__name__,flush=True);continue
        shutil.copytree(cache/folder,bundle/folder);chosen={'folder':folder,'policy':info};break
    proof={'schema':'gga-grounded-resume-source-v1','parent_kernel':kernel,'parent_version':1,
        'parent_session':387257053,'created_at':dt.datetime.now(dt.timezone.utc).isoformat(),
        'source_status':state,'selected_checkpoint':chosen,
        'files_sha256':{p.relative_to(bundle).as_posix():sha(p) for p in bundle.rglob('*') if p.is_file()}}
    dump(bundle/'resume-source.json',proof)
    upload=out/'upload';upload.mkdir()
    with zipfile.ZipFile(upload/'grounded-resume-source.zip','w',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as archive:
        for path in bundle.rglob('*'):
            if path.is_file():archive.write(path,path.relative_to(bundle))
    dump(upload/'dataset-metadata.json',{'id':dataset,'title':'GGA Grounded SFT Resume Source',
        'licenses':[{'name':'other'}], 'description':'Private resume material from owned run387257053. '
        'Original model and game licenses remain applicable; no claim of public-domain relicensing.'})
    dump(out/'source-package.json',{'dataset':dataset,'manifest_sha256':sha(bundle/'resume-source.json'),
        'zip_sha256':sha(upload/'grounded-resume-source.zip'),'selected_checkpoint':chosen,
        'private_upload_command':'kaggle datasets create -p '+str(upload)})
    print('GROUNDED_RESUME_SOURCE_PREPARED',json.dumps({'upload':str(upload),'checkpoint':chosen,'private':True}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True)
    p.add_argument('--dataset',default='dannyahn/gga-grounded-resume-387257053');a=p.parse_args();prepare(a.out,a.dataset)
