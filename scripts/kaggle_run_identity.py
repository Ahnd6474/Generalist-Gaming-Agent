"""Resolve an owned notebook/version to its session ID without a browser."""
import argparse
import json
from pathlib import Path
import re
import sys
from urllib.parse import urlsplit

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))


def session_from_location(location):
    url=urlsplit(location)
    if url.netloc and url.hostname not in {'api.kaggle.com','www.kaggle.com','kaggle.com'}:
        raise ValueError('unexpected session resolver redirect host')
    match=re.fullmatch(r'/(?:api/)?v1/kernels/output/download_zip/([1-9][0-9]*)',url.path)
    if not match:raise ValueError('redirect does not identify a kernel session')
    return int(match[1])


def resolve(api,owner,slug,version):
    from kagglesdk.kernels.types.kernels_api_service import ApiDownloadKernelOutputRequest
    if not re.fullmatch(r'[A-Za-z0-9_-]+',owner) or not re.fullmatch(r'[A-Za-z0-9_-]+',slug) or type(version) is not int or version<1:
        raise ValueError('exact owner/slug/positive version required')
    request=ApiDownloadKernelOutputRequest();request.owner_slug=owner;request.kernel_slug=slug;request.version_number=version
    with api.build_kaggle_client() as client:
        http=client.kernels.kernels_api_client._client;http._init_session()
        prepared=http._prepare_request('kernels.KernelsApiService','DownloadKernelOutput',request)
        options=http._session.merge_environment_settings(prepared.url,{},None,None,None)
        options.update(timeout=25,allow_redirects=False,stream=True)
        response=http._session.send(prepared,**options)
        try:
            response.raise_for_status()
            if response.status_code not in {301,302,303,307,308}:raise ValueError('session resolver did not return a redirect')
            identity=session_from_location(response.headers['location'])
        finally:response.close()
    return {'kernel':owner+'/'+slug,'version':version,'session_id':identity,
        'discovery':'authenticated version-scoped DownloadKernelOutput redirect; no browser or guessed ID'}


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--owner',required=True);p.add_argument('--slug',required=True)
    p.add_argument('--version',type=int,required=True);p.add_argument('--profile');p.add_argument('--out',type=Path)
    a=p.parse_args()
    from scripts.kaggle_identity import api_for
    result=resolve(api_for(a.profile),a.owner,a.slug,a.version)
    if a.out:
        target=a.out.resolve()
        if not target.is_relative_to(ROOT/'.tools'):raise ValueError('project tools output required')
        target.parent.mkdir(parents=True,exist_ok=True);target.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))
