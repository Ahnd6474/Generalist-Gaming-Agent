"""Paired, frozen-agent evaluation on the four distributed official games.

Uses the organizer gateway, normalizer, deadlines and real-time input loop. The
known public leaderboard anchor belongs to the baseline, not this local run.
"""
import json
import os
import time
from pathlib import Path

PUBLIC_GAMES=('asteroid_capitalist','blarglike','cavebots','off_line')
SEED_SALT='public-score-comparison-2026-12-24-v1'


def prepare_browser(harness):
    import shutil,subprocess,sys
    harness=Path(harness);kit=harness/'kit';target=Path('/tmp/public-score-browsers')
    assert (kit/'wheels').is_dir() and (kit/'browsers').is_dir()
    with Path('/kaggle/working/browser-install.log').open('w') as log:
        subprocess.run([sys.executable,'-m','pip','install','--no-index','--find-links',str(kit/'wheels'),
            'playwright==1.60.0'],stdout=log,stderr=subprocess.STDOUT,check=True)
        shutil.copytree(kit/'browsers',target)
        for path in target.rglob('*'):
            if path.is_file():path.chmod(path.stat().st_mode|0o111)
        subprocess.run(['dpkg','-i',*[str(p) for p in sorted((kit/'debs').glob('*.deb'))]],
            stdout=log,stderr=subprocess.STDOUT,check=True)
    os.environ.update(PLAYWRIGHT_BROWSERS_PATH=str(target),DISPLAY=':99',GGA_HEADLESS='0')
    assert shutil.which('Xvfb'),'original starter rendering requires Xvfb'
    display=subprocess.Popen(['Xvfb',':99','-screen','0','1920x1080x24'],
        stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    time.sleep(.5)
    assert display.poll() is None,'Xvfb failed to start'
    return display


def run_public_benchmark(server,model_name,out,*,minutes=10,condition='frozen deployed agent plus its own harness',games=None):
    import hashlib,importlib.metadata as metadata,platform,statistics,traceback
    from collections import Counter
    import torch
    from kaggle_evaluation.core import base_gateway
    assert not base_gateway.IS_RERUN,'local benchmark only; never submit this notebook'
    assert minutes in {1,10},'explicit short diagnostic or full ten-minute protocol'
    selected=tuple(games or PUBLIC_GAMES)
    assert len(set(selected))==len(selected) and set(selected)<=set(PUBLIC_GAMES)
    os.environ.update(GGA_GAMES=','.join(selected),GGA_MINUTES=str(minutes),GGA_SEED_SALT=SEED_SALT,
        GGA_TOTAL_TIMEOUT_S='3700',GGA_PER_GAME_CAP_S='0',GGA_DECISION_LIMIT_S='90',GGA_HEADLESS='0')
    from kaggle_evaluation import gga_gateway as original
    assert float(original.MINUTES_OVERRIDE)==minutes,'set GGA_MINUTES before importing the gateway'
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    assert 'RTX PRO 6000' in torch.cuda.get_device_name(0).upper()
    environment={'python':platform.python_version(),'platform':platform.platform(),
        'device':torch.cuda.get_device_name(0),'torch':torch.__version__,'cuda':torch.version.cuda,
        'gateway_sha256':hashlib.sha256(Path(original.__file__).read_bytes()).hexdigest(),
        'packages':{name:metadata.version(name) for name in ['transformers','Pillow','playwright','polars']}}
    (out/'environment.json').write_text(json.dumps(environment,indent=2)+'\n')
    report={'model':model_name,'official_score':False,'minutes':minutes,'games':list(selected),
        'seed_salt':SEED_SALT,'seeds_per_game':1,'condition':condition,
        'known_baseline_public_score':.093,'completed':False,'results':[],'attempts':[]}
    if not model_name.startswith('synthetic-'):
        proof=json.loads((out/'reader-proof.json').read_text())
        health=json.loads((out/'reader-health.json').read_text())
        assert health['completed'] and len(health['cases'])==4,'public native-reader preflight required'
        report.update(reader_kind=proof['reader_kind'],reader_source_sha256=proof['reader_source_sha256'],
            pause_handling=proof['pause_handling'])
    def save():
        path=out/'comparison.json';temp=path.with_suffix('.tmp')
        temp.write_text(json.dumps(report,ensure_ascii=False,indent=2,default=str)+'\n');temp.replace(path)
    class MeasuredGateway(original.GGAGateway):
        def __init__(self):
            self.latencies=[];self.actions=Counter();self.sources=Counter();self.errors=Counter()
            # A class defined in a notebook has no module __file__. Give the
            # unmodified gateway its explicit public dataset root instead.
            super().__init__(competition_data_folder=Path(os.environ['GGA_ROOT']))
            assert set(self._games)==set(PUBLIC_GAMES),'only the distributed four games are allowed'
        def predict(self,*args,**kwargs):
            tick=time.monotonic()
            try:
                value=super().predict(*args,**kwargs)
            except Exception as error:
                self.errors[type(error).__name__]+=1;raise
            if isinstance(value,dict) and 'tool' in value:
                self.latencies.append(time.monotonic()-tick);self.actions[value['tool']]+=1
                self.sources[value.get('meta',{}).get('source','baseline_direct')]+=1
            return value
        def _run_single_game(self,game_id,deadline_s=None):
            self.latencies=[];self.actions.clear();self.sources.clear();self.errors.clear()
            result=super()._run_single_game(game_id,deadline_s=deadline_s)
            ordered=sorted(self.latencies)
            result['comparison_metrics']={'rpc_calls':len(ordered),'actions':dict(self.actions),
                'action_sources':dict(self.sources),'relay_errors':dict(self.errors),
                'rpc_mean_s':statistics.fmean(ordered) if ordered else None,
                'rpc_p95_s':ordered[min(len(ordered)-1,int(.95*len(ordered)))] if ordered else None,
                'gpu_allocated_bytes':torch.cuda.memory_allocated(0),
                'gpu_reserved_bytes':torch.cuda.memory_reserved(0)}
            report['attempts'].append(result.copy());save()
            if result.get('score') is None:
                raise ValueError('unscored game; None must never be treated as measured zero: '+game_id)
            return result
        def _log_game_end(self,result,elapsed):
            super()._log_game_end(result,elapsed)
            report['results'].append(result.copy());save()
            print('PUBLIC_SCORE_GAME',json.dumps({'model':model_name,**result},default=str),flush=True)
    gateway=None;save();started=time.monotonic()
    try:
        server.serve()
        gateway=MeasuredGateway();gateway._attach_client(gateway.server_names[0],server.port)
        for predictions,row_ids in gateway.generate_game_results():
            gateway.competition_agnostic_validation(predictions,row_ids)
        assert len(report['results'])==len(selected),'all selected paired cases are required'
        report.update(completed=True,mean_score=statistics.fmean(r['normalized_score'] for r in report['results']),
            wall_s=time.monotonic()-started)
        print('PUBLIC_SCORE_COMPLETE',json.dumps(report,default=str),flush=True)
    except Exception as error:
        report.update(error_type=type(error).__name__,error=str(error),traceback=traceback.format_exc(),
            wall_s=time.monotonic()-started)
        raise
    finally:
        save()
        if gateway:
            for client in gateway.clients.values():client.close()
        server.server.stop(0).wait(3)
        trace=out/'trace'
        if trace.is_dir():
            import zipfile
            archive=out/'trace.zip'
            with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
                for path in sorted(trace.rglob('*')):
                    if path.is_file():z.write(path,path.relative_to(trace).as_posix())
            manifest={'file':archive.name,'sha256':hashlib.sha256(archive.read_bytes()).hexdigest(),
                'bytes':archive.stat().st_size,'decisions':sum(1 for _ in (trace/'decisions.jsonl').open(encoding='utf-8')),
                'images':len(list((trace/'images').glob('*'))),
                'meaning':'public observations, actual replies, requested xy, next-observation execution acknowledgements'}
            (out/'trace-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
            print('PUBLIC_TRACE_SAVED',json.dumps(manifest),flush=True)
