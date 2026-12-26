"""Fetch a bounded live/persisted log snapshot for this task's own run."""
import argparse
from pathlib import Path
import re
import time
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def main():
    from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelSessionLogsStreamRequest
    from scripts.kaggle_identity import api_for
    p=argparse.ArgumentParser();p.add_argument('--gpu',action='store_true');p.add_argument('--version',default='1')
    p.add_argument('--owner',default='dannyahn');p.add_argument('--profile');p.add_argument('--root',type=Path)
    p.add_argument('--slug')
    a=p.parse_args();api=api_for(a.profile)
    slug=a.slug or ('gga-ui-expansion-policy1110-sft' if a.gpu else 'gga-ui-expansion-cpu-preflight')
    req=ApiGetKernelSessionLogsStreamRequest();req.user_name=a.owner;req.kernel_slug=slug
    req.version_label=api._kernel_version_label(a.version);req.wait_for_logs_url_seconds=1
    lines=[];started=time.monotonic();characters=0
    with api.build_kaggle_client() as client:
        # The SDK eagerly parses application/json responses, which can block on
        # an open log stream. Read this same authenticated endpoint incrementally.
        http=client.kernels.kernels_api_client._client
        http._init_session()
        request=http._prepare_request('kernels.KernelsApiService','GetKernelSessionLogsStream',req)
        settings=http._session.merge_environment_settings(request.url,{},None,None,None)
        settings.update(stream=True,timeout=(10,5))
        try:
            response=http._session.send(request,**settings)
            response.raise_for_status()
        except Exception as error:
            status=getattr(getattr(error,'response',None),'status_code',None)
            if status==404 or (status==400 and 'FAILED_PRECONDITION' in getattr(getattr(error,'response',None),'text','')):
                print('LIVE_LOG_UNAVAILABLE: session log URL is not available yet; retry or use kernels_output after completion.')
                raise SystemExit(2)
            raise
        try:
            for line in response.iter_lines(chunk_size=256,decode_unicode=False):
                text=line.decode('utf-8','replace')
                text=re.sub(r'KGAT_[A-Za-z0-9_-]+','[redacted]',text)
                lines.append(text)
                characters+=len(text)
                if len(lines)>=50000 or characters>10_000_000 or time.monotonic()-started>10 or 'END_OF_LOG' in text:break
        except Exception as error:
            lines.append('SNAPSHOT_READ_ENDED '+type(error).__name__)
        finally:response.close()
    folder=a.root or ROOT/'.tools/ui-expansion-kaggle-v1';folder.mkdir(parents=True,exist_ok=True)
    out=folder/('gpu-live.log' if a.gpu else 'cpu-live.log')
    out.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('LOG_SNAPSHOT',slug,'lines',len(lines))
    print('\n'.join(lines[-30:])[-6500:])


if __name__=='__main__':main()
