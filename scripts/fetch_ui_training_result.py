"""Fetch named completed-run reports/checkpoint without enumerating image caches."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.kaggle_identity import api_for


def fetch(api,owner,version,name,target,expected=None,*,slug='gga-ui-expansion-policy1110-sft',prefix='gga-ui-expansion-results/'):
    from kagglesdk.kernels.types.kernels_api_service import ApiDownloadKernelOutputRequest
    if target.is_file() and expected and hashlib.sha256(target.read_bytes()).hexdigest()==expected:return
    req=ApiDownloadKernelOutputRequest();req.owner_slug=owner
    req.kernel_slug=slug;req.version_number=version
    req.file_path=prefix+name
    with api.build_kaggle_client() as client:
        response=client.kernels.kernels_api_client.download_kernel_output(req)
        response.raise_for_status();target.parent.mkdir(parents=True,exist_ok=True)
        tmp=target.with_suffix(target.suffix+'.partial');digest=hashlib.sha256();size=0
        try:
            with tmp.open('wb') as f:
                for part in response.iter_content(1024*1024):
                    size+=len(part)
                    if size>512*1024**2:raise ValueError('unexpected result file size')
                    digest.update(part);f.write(part)
            if expected and digest.hexdigest()!=expected:raise ValueError('checkpoint hash mismatch: '+name)
            tmp.replace(target)
        finally:response.close()


def main():
    p=argparse.ArgumentParser();p.add_argument('--owner',required=True);p.add_argument('--profile')
    p.add_argument('--version',type=int,default=3);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();out=a.out.resolve()
    if not out.is_relative_to(ROOT/'.tools'):raise ValueError('project .tools output required')
    api=api_for(a.profile);state=json.loads(str(api.kernels_status(a.owner+'/gga-ui-expansion-policy1110-sft/'+str(a.version))))
    if state.get('status')!='COMPLETE':raise RuntimeError('source evaluation not complete: '+str(state))
    for name in ['comparison.json','status.json','pre-sft.json','sft-eval.json','analysis.md','sft-progress.json']:
        fetch(api,a.owner,a.version,name,out/name)
    checkpoint=out/'checkpoints/sft-final'
    fetch(api,a.owner,a.version,'checkpoints/sft-final/checkpoint.json',checkpoint/'checkpoint.json')
    cert=json.loads((checkpoint/'checkpoint.json').read_text())
    for name,digest in cert['files_sha256'].items():
        target=(checkpoint/name).resolve()
        if not target.is_relative_to(checkpoint.resolve()):raise ValueError('unsafe checkpoint member')
        fetch(api,a.owner,a.version,'checkpoints/sft-final/'+name,target,digest)
    report=json.loads((out/'comparison.json').read_text())
    proof={'owner':a.owner,'version':a.version,'complete':True,'summary':report['summary'],
           'checkpoint_sha256':hashlib.sha256((checkpoint/'checkpoint.json').read_bytes()).hexdigest(),
           'policy':json.loads((checkpoint/'policy.json').read_text()),'all_checkpoint_files_verified':True}
    (out/'retrieval.json').write_text(json.dumps(proof,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in proof.items() if k!='policy'}))


if __name__=='__main__':main()
