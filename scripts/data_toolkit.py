"""One command: collect, exhaustively audit, repair, curate, and verify."""
import argparse
import importlib
import json
import multiprocessing
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

TOOLS = ('audit_all', 'audit_supplement', 'repair_archives', 'repair_png_profiles',
         'index_miniwob', 'repair_action_coverage', 'validate_official_actions',
         'curate_miniwob', 'verify_curated', 'verify_metadata',
         'build_audit_catalog', 'summarize_audit')


def resources():
    return Path(sys._MEIPASS) if getattr(sys, 'frozen', False) else Path(__file__).resolve().parents[1] / 'config'


def child_command(tool, arguments=()):
    entry = [] if getattr(sys, 'frozen', False) else [str(Path(__file__).resolve())]
    return [sys.executable, *entry, '--run-tool', tool, *arguments]


def main():
    if len(sys.argv) > 2 and sys.argv[1] == '--run-tool':
        tool = sys.argv[2]
        if tool not in TOOLS:
            raise ValueError('Unknown processing tool')
        sys.argv = [tool, *sys.argv[3:]]
        importlib.import_module(tool).main()
        return 0
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', nargs='?', default='plan', choices=('run','collect','process','verify','status','stop','plan'))
    parser.add_argument('--root', type=Path, default=Path(sys.executable).parent / 'workspace' if getattr(sys, 'frozen', False) else Path(__file__).resolve().parents[1])
    parser.add_argument('--manifest', type=Path, default=resources() / 'collection.lock.json')
    parser.add_argument('--workers', type=int, choices=range(1,9), default=2)
    parser.add_argument('--reserve-gb', type=float, default=50)
    parser.add_argument('--automatic', action='store_true')
    parser.add_argument('--allow-localhost', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    import portable_collect as portable
    import collect
    portable.configure(args.root)
    stop = collect.STATE / 'STOP'
    os.environ.update(GGA_PROJECT_ROOT=str(collect.ROOT), GGA_PORTABLE_AUDIT='1',
                      GGA_SCHEMA_DIR=str(resources() / 'reviewed_protocol'), GGA_PIPELINE_STOP=str(stop),
                      OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    options = ['--root', str(args.root), '--manifest', str(args.manifest), '--workers', str(args.workers), '--reserve-gb', str(args.reserve_gb)]
    if args.allow_localhost: options.append('--allow-localhost')
    if args.command in ('plan','status','stop'):
        code = portable.main([args.command, *options])
        if args.command == 'status' and (collect.STATE/'pipeline.json').exists():
            print((collect.STATE/'pipeline.json').read_text(encoding='utf-8'))
        return code
    # Distinct OS lock spans collection and processing; survives stale PID files.
    with pipeline_lock(collect.STATE):
        if args.automatic and stop.exists():
            print('Paused by user; Start.cmd resumes.'); return 2
        stop.unlink(missing_ok=True)
        def request_stop(signum, frame):
            stop.write_text('User requested stop\n')
            print('Stop requested; checkpoints are retained.', flush=True)
        previous = signal.signal(signal.SIGINT, request_stop)
        ready = collect.DATA/'READY.json'
        ready.unlink(missing_ok=True)
        state = dict(status='running', stage='collection', updated_utc=collect.stamp())
        def publish(**changes):
            state.update(changes, updated_utc=collect.stamp())
            collect.atomic_json(collect.STATE/'pipeline.json', state)
        try:
            if args.command in ('run','collect'):
                publish(stage='collection')
                code = portable.main(['start' if args.automatic else 'retry', *options])
                if code or args.command == 'collect':
                    publish(status='paused' if code else 'collected'); return code
            rows, digest = portable.load_manifest(args.manifest, args.allow_localhost)
            with collect.process_lock():
                portable.import_manifest(rows, digest)
                c = collect.connect()
                try:
                    missing = c.execute("SELECT COUNT(*) FROM files WHERE status!='complete'").fetchone()[0]
                finally: c.close()
                if missing:
                    raise RuntimeError(f'{missing} downloads remain; run Start.cmd before processing')
                logs = collect.STATE/'logs'; logs.mkdir(parents=True, exist_ok=True)
                for tool in TOOLS:
                    if stop.exists():
                        publish(status='paused'); return 2
                    publish(stage=tool)
                    arguments = ['--refresh','--retry-errors','--workers',str(args.workers)] if tool=='audit_all' else []
                    if tool=='audit_all' and args.command=='verify': arguments.append('--force')
                    print('STAGE '+tool, flush=True)
                    with (logs/(tool+'.log')).open('a', encoding='utf-8') as log:
                        child = subprocess.Popen(child_command(tool, arguments), stdout=log, stderr=subprocess.STDOUT,
                                                 cwd=collect.ROOT, creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
                        while child.poll() is None:
                            time.sleep(1)
                        if child.returncode:
                            if stop.exists():
                                publish(status='paused'); return 2
                            raise RuntimeError(f'{tool} failed (exit {child.returncode}); see {logs/(tool+".log")}')
                if stop.exists():
                    publish(status='paused'); return 2
                summary = json.loads((collect.DATA/'audit/completion_summary.json').read_text(encoding='utf-8'))
                if not summary['snapshot_audit_and_repairs_complete'] or summary['snapshot_files'] < len(rows):
                    raise RuntimeError('Final coverage gate failed; data is not ready')
                ready_info = dict(status='ready', manifest_sha256=digest, source_files=len(rows),
                                  catalog='curated/catalog.jsonl', gui_records='curated/miniwob/records.jsonl.gz',
                                  report='audit/completion_summary.json', updated_utc=collect.stamp(),
                                  limits=summary['limits'])
                collect.atomic_json(ready, ready_info)
                publish(status='ready', stage='complete')
                print('READY: '+str(ready), flush=True)
                return 0
        except Exception as exc:
            publish(status='failed', error=str(exc)); raise
        finally:
            signal.signal(signal.SIGINT, previous)


def pipeline_lock(state):
    # Reuse the tested file-lock implementation without changing the collector's lock.
    import contextlib
    @contextlib.contextmanager
    def locked():
        state.mkdir(parents=True, exist_ok=True)
        f=(state/'pipeline.lock').open('a+b'); f.seek(0)
        try:
            if os.name=='nt':
                import msvcrt
                if not f.read(1): f.write(b'0'); f.flush()
                f.seek(0); msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(f, fcntl.LOCK_EX|fcntl.LOCK_NB)
            yield
        finally: f.close()
    return locked()


if __name__=='__main__':
    multiprocessing.freeze_support()
    try: sys.exit(main())
    except Exception as exc:
        print('ERROR: '+str(exc), file=sys.stderr, flush=True); sys.exit(1)
