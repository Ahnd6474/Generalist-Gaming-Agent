"""Public game data collector. Python 3.9+, standard library only.

Durable manifest, immutable source revisions, verified downloads, HTTP resume.
No downloaded code is executed. Amounts use decimal GB.
"""
import argparse
import concurrent.futures
import contextlib
import hashlib
import fnmatch
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import zipfile

ROOT = Path(os.environ.get("GGA_PROJECT_ROOT", Path(__file__).resolve().parents[1])).resolve()
DATA = ROOT / "data"
STATE = DATA / "state"
DB = STATE / "manifest.sqlite3"
UA = "GGA-public-research-collector/1.0"


def stamp():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def atomic_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Independent writers must not share a temporary filename. Windows readers
    # and antivirus can briefly hold the destination without delete sharing.
    tmp = path.with_name(path.name + '.' + str(os.getpid()) + '.' + uuid.uuid4().hex + '.tmp')
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
    for attempt in range(20):
        try:
            os.replace(tmp, path)
            break
        except PermissionError:
            if attempt==19:raise
            time.sleep(0.05)


def connect():
    STATE.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(str(DB), timeout=60)
    c.row_factory = sqlite3.Row
    c.execute("PRAGMA journal_mode=WAL")
    c.execute("PRAGMA synchronous=FULL")
    c.execute("""CREATE TABLE IF NOT EXISTS files (
      id TEXT PRIMARY KEY, source TEXT, revision TEXT, url TEXT, path TEXT UNIQUE,
      expected_size INTEGER, expected_sha256 TEXT, license TEXT, purpose TEXT,
      split TEXT, priority INTEGER, status TEXT DEFAULT 'pending', attempts INTEGER DEFAULT 0,
      bytes INTEGER DEFAULT 0, sha256 TEXT, error TEXT, next_retry REAL DEFAULT 0,
      updated TEXT)""")
    c.commit()
    return c


@contextlib.contextmanager
def process_lock():
    STATE.mkdir(parents=True, exist_ok=True)
    f = (STATE / "collector.lock").open("a+b")
    f.seek(0)
    if os.name == "nt":
        import msvcrt
        if f.read(1) == b"":
            f.write(b"0"); f.flush()
        f.seek(0)
        try:
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            f.close()
            raise RuntimeError("Another collector already holds the lock")
    else:
        import fcntl
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        yield
    finally:
        f.close()


def get(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": UA}), timeout=60) as r:
        return r.read(), r.headers


def get_json(url):
    b, h = get(url)
    return json.loads(b), h


def source_key(repo):
    return repo.replace("/", "__")


def add(c, **kw):
    kw["id"] = hashlib.sha256(kw["url"].encode()).hexdigest()
    kw["updated"] = stamp()
    fields = list(kw)
    c.execute("INSERT OR IGNORE INTO files (" + ",".join(fields) + ") VALUES (" + ",".join("?" for _ in fields) + ")", [kw[x] for x in fields])
    c.commit()


def select_files(files, spec):
    """Deterministic selection; keep shards whole and never mix test into train."""
    mode = spec['selection']
    if mode in ('atari_round_robin', 'train_round_robin'):
        chosen = [x for x in files if '/train-' in x['path'] and x['path'].endswith('.parquet')
                  and (mode != 'atari_round_robin' or x['path'].startswith('atari-'))]
        chosen.sort(key=lambda x: (x['path'].split('/train-')[1].split('-')[0], x['path']))
    elif mode == 'patterns':
        chosen = [x for x in files if any(fnmatch.fnmatchcase(x['path'], p) for p in spec['include'])]
        chosen.sort(key=lambda x: (not x['path'].endswith(('.json', '.md')), x['path']))
    elif mode == 'all':
        chosen = [x for x in files if x['path'].endswith(('.npz', '.json', '.md'))]
        chosen.sort(key=lambda x: (not x['path'].endswith(('.json', '.md')), x['path']))
    else:
        raise ValueError('Unknown selection mode: ' + mode)
    selected, used = [], 0
    for f in chosen:
        if used + f['size'] <= spec['max_gb'] * 1e9:
            selected.append(f)
            used += f['size']
    return selected


def license_matches(declared, expected):
    # A one-element HF license list means the same as that string. Multiple
    # licenses need explicit review; do not silently choose one from the list.
    return declared == expected or declared == [expected]


def infer_split(path):
    name = path.rsplit('/', 1)[-1]
    for split in ('train', 'validation', 'test', 'val', 'bad_jsons', 'probe_ledge'):
        if path.startswith(split + '/') or name.startswith((split + '-', split + '.')):
            return split
    if '/' not in path:
        return 'metadata'
    return 'source_defined'


def discover(config):
    c = connect()
    reports = []
    # Each source is checkpointed separately, so discovery itself is restartable.
    for kind in ("github", "huggingface"):
        for spec in config[kind]:
            repo = spec["repo"]
            key = source_key(repo)
            cache = STATE / "sources" / (key + ".json")
            fingerprint = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
            previous = None
            if cache.exists():
                previous = json.loads(cache.read_text(encoding="utf-8"))
                if previous.get('config_fingerprint') == fingerprint or kind == 'github':
                    reports.append(previous)
                    continue
            try:
                if kind == "github":
                    rev = spec.get('revision')
                    if rev is None:
                        out = subprocess.check_output(["git", "ls-remote", "https://github.com/" + repo + ".git", "HEAD"], text=True, timeout=90)
                        rev = out.split()[0]
                    if not re.fullmatch(r'[0-9a-f]{40}', rev):
                        raise ValueError('Expected full immutable Git commit SHA')
                    lic_url = "https://raw.githubusercontent.com/" + repo + "/" + rev + "/" + spec["license_path"]
                    license_bytes, _ = get(lic_url)
                    license_text = license_bytes.decode("utf-8")
                    markers = {"MIT": "Permission is hereby granted", "Apache-2.0": "Apache License", "GPL-3.0": "GNU GENERAL PUBLIC LICENSE"}
                    if markers[spec["license"]].lower() not in license_text.lower():
                        raise ValueError("Expected license text was not found")
                    lp = DATA / "provenance" / key / "LICENSE.txt"
                    lp.parent.mkdir(parents=True, exist_ok=True)
                    lp.write_bytes(license_bytes)
                    add(c, source=repo, revision=rev, url="https://codeload.github.com/" + repo + "/zip/" + rev,
                        path="raw/github/" + key + "/" + rev + ".zip", expected_size=None,
                        expected_sha256=None, license=spec["license"], purpose=spec["purpose"], split="environment", priority=0)
                    report = dict(source=repo, revision=rev, license=spec["license"], license_url=lic_url, files=1,
                                  status="queued", note="Repository license; asset-specific terms must be retained.")
                else:
                    prov = DATA / 'provenance' / key
                    if previous and (prov / 'metadata.json').exists():
                        meta = json.loads((prov / 'metadata.json').read_text(encoding='utf-8'))
                        if meta['sha'] != previous['revision']:
                            raise ValueError('Cached metadata revision mismatch')
                    else:
                        meta, _ = get_json("https://huggingface.co/api/datasets/" + repo)
                    if meta.get("gated") or meta.get("private"):
                        raise ValueError("Only ungated public sources are selected")
                    if not license_matches(meta.get("cardData", {}).get("license"), spec["license"]):
                        raise ValueError("Dataset license changed; review required")
                    rev = meta["sha"]
                    files = []
                    url = "https://huggingface.co/api/datasets/" + repo + "/tree/" + rev + "?recursive=true&limit=1000"
                    if previous and (prov / 'file_tree.json').exists():
                        files = json.loads((prov / 'file_tree.json').read_text(encoding='utf-8'))
                        url = None
                    while url:
                        batch, headers = get_json(url)
                        files.extend(x for x in batch if x["type"] == "file")
                        match = re.search(r'<([^>]+)>;\s*rel="next"', headers.get("Link", ""))
                        url = match.group(1) if match else None
                    atomic_json(DATA / "provenance" / key / "metadata.json", meta)
                    atomic_json(DATA / "provenance" / key / "file_tree.json", files)
                    card, _ = get("https://huggingface.co/datasets/" + repo + "/raw/" + rev + "/README.md")
                    (DATA / "provenance" / key / "README.md").write_bytes(card)
                    selected = select_files(files, spec)
                    for i, f in enumerate(selected):
                        path = f["path"]
                        split = infer_split(path)
                        add(c, source=repo, revision=rev,
                            url="https://huggingface.co/datasets/" + repo + "/resolve/" + rev + "/" + urllib.parse.quote(path, safe="/"),
                            path="raw/huggingface/" + key + "/" + path, expected_size=f["size"],
                            expected_sha256=f.get("lfs", {}).get("oid"), license=spec["license"],
                            purpose=next((value for prefix, value in spec.get('purpose_by_prefix', {}).items()
                                          if path.startswith(prefix)), spec['purpose']),
                            split=split, priority=spec.get('priority_base', 10 if spec['selection'] == 'all' else 1000) + i)
                    report = dict(source=repo, revision=rev, license=spec["license"], files=len(selected),
                                  bytes=sum(f['size'] for f in selected), groups=len(set(x["path"].split("/")[0] for x in selected)), status="queued")
                report['config_fingerprint'] = fingerprint
                report["observed_utc"] = stamp()
                atomic_json(cache, report)
            except Exception as e:
                report = dict(source=repo, status="discovery_failed", error=str(e), observed_utc=stamp())
            reports.append(report)
            print(json.dumps(report), flush=True)
    atomic_json(STATE / "discovery.json", reports)
    c.close()


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


class Paused(Exception):
    pass


def curl_fill(url, part, callback, stop, max_bytes):
    """Use Windows Schannel's certificate store for GitHub archives."""
    for resume in (True, False):
        args = ['curl.exe', '--fail', '--location', '--silent', '--show-error',
                '--connect-timeout', '30', '--max-time', '900', '--speed-limit', '1024', '--speed-time', '60',
                '--output', str(part), '--user-agent', UA]
        if max_bytes is not None:
            args += ['--max-filesize', str(max_bytes)]
        if resume:
            args += ['--continue-at', '-']
        args.append(url)
        process = subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                                   creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        try:
            while process.poll() is None:
                if stop and stop():
                    raise Paused('Stop requested')
                if part.exists():
                    size = part.stat().st_size
                    if max_bytes is not None and size > max_bytes:
                        raise Paused('File exceeds reserved budget')
                    if callback:
                        callback(size)
                time.sleep(0.5)
            error = process.communicate()[1].decode('utf-8', errors='replace')
            if process.returncode == 33 and resume:
                # curl refuses an ignored Range rather than appending corrupt bytes.
                with part.open('wb'):
                    pass
                continue
            if process.returncode:
                raise IOError('curl exit %s: %s' % (process.returncode, error.strip()))
            with part.open('r+b') as f:
                f.flush(); os.fsync(f.fileno())
            return
        finally:
            if process.poll() is None:
                process.terminate()
            if process.stderr and not process.stderr.closed:
                process.communicate()


def download(url, dest, expected_size=None, expected_sha256=None, callback=None, stop=None, max_bytes=None):
    """Return (bytes, sha256). Partial bytes remain durable on every exception."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    if dest.exists():
        digest = sha256(dest)
        if (expected_size is None or dest.stat().st_size == expected_size) and (not expected_sha256 or digest == expected_sha256):
            return dest.stat().st_size, digest
        os.replace(dest, dest.with_name(dest.name + ".corrupt"))
    start = part.stat().st_size if part.exists() else 0
    if expected_size is not None and start > expected_size:
        with part.open("wb"):
            pass
        start = 0
    complete_zip = False
    if start and dest.suffix == '.zip' and zipfile.is_zipfile(part):
        with zipfile.ZipFile(part) as z:
            complete_zip = z.testzip() is None
    if complete_zip:
        pass  # Crash after complete ZIP download but before atomic rename.
    elif os.name == 'nt' and url.startswith('https://codeload.github.com/'):
        curl_fill(url, part, callback, stop, max_bytes)
    elif not (expected_size is not None and start == expected_size):
        headers = {"User-Agent": UA, "Accept-Encoding": "identity"}
        if start:
            headers["Range"] = "bytes=%d-" % start
        with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as r:
            if r.status == 206:
                match = re.match(r"bytes (\d+)-(\d+)/(\d+|\*)", r.headers.get("Content-Range", ""))
                if not match or int(match.group(1)) != start:
                    raise ValueError("Invalid Content-Range; refusing to append")
                if start:
                    print("RESUME bytes=%d %s" % (start, dest.name), flush=True)
                if expected_size is None and match.group(3) != "*":
                    expected_size = int(match.group(3))
            elif r.status == 200:
                if start:
                    print("RESTART server ignored Range: " + dest.name, flush=True)
                start = 0  # Server ignored Range. Restart rather than corrupt file.
                if expected_size is None and r.headers.get("Content-Length"):
                    expected_size = int(r.headers["Content-Length"])
            else:
                raise ValueError("Unexpected HTTP status %s" % r.status)
            if max_bytes is not None and expected_size is not None and expected_size > max_bytes:
                raise Paused("File exceeds reserved budget")
            with part.open("ab" if start else "wb") as f:
                count = start
                while True:
                    if stop and stop():
                        raise Paused("Stop requested")
                    block = r.read(8 * 1024 * 1024)
                    if not block:
                        break
                    if max_bytes is not None and count + len(block) > max_bytes:
                        raise Paused("File exceeds reserved budget")
                    f.write(block)
                    f.flush()
                    os.fsync(f.fileno())
                    count += len(block)
                    if callback:
                        callback(count)
    size = part.stat().st_size
    if expected_size is not None and size != expected_size:
        raise IOError("Incomplete file: %s / %s" % (size, expected_size))
    digest = sha256(part)
    if expected_sha256 and digest != expected_sha256:
        os.replace(part, part.with_name(part.name + ".corrupt"))
        raise ValueError("SHA256 mismatch; corrupt file quarantined")
    if dest.suffix == ".zip":
        with zipfile.ZipFile(part) as z:
            bad = z.testzip()
            if bad:
                raise ValueError("ZIP CRC failed: " + bad)
    os.replace(part, dest)
    return size, digest


def work(row, config):
    c = connect()
    def update(count):
        c.execute("UPDATE files SET bytes=?,updated=? WHERE id=?", (count, stamp(), row["id"]))
        c.commit()
    try:
        def stop():
            return (STATE / "STOP").exists() or shutil.disk_usage(DATA).free < config["reserve_free_gb"] * 1e9
        size, digest = download(row["url"], DATA / row["path"], row["expected_size"], row["expected_sha256"], update, stop,
                                row["expected_size"] if row["expected_size"] is not None else int(config.get('github_archive_max_gb', 0.536870912) * 1e9))
        c.execute("UPDATE files SET status='complete',bytes=?,sha256=?,error=NULL,updated=? WHERE id=?", (size, digest, stamp(), row["id"]))
        print("COMPLETE " + row["path"], flush=True)
    except Paused as e:
        c.execute("UPDATE files SET status='paused',error=?,updated=? WHERE id=?", (str(e), stamp(), row["id"]))
    except Exception as e:
        delay = min(3600, 15 * 2 ** min(row["attempts"], 8))
        c.execute("UPDATE files SET status='retry',error=?,next_retry=?,updated=? WHERE id=?", (str(e), time.time() + delay, stamp(), row["id"]))
        print("RETRY " + row["path"] + " " + str(e), flush=True)
    c.commit()
    c.close()


def status(c=None, mode="snapshot"):
    own = c is None
    c = c or connect()
    rows = [dict(x) for x in c.execute("SELECT * FROM files ORDER BY priority,path")]
    counts = {}
    sources = {}
    for r in rows:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
        s = sources.setdefault(r["source"], {"complete": 0, "total": 0, "downloaded_bytes": 0})
        s["total"] += 1
        s["complete"] += int(r["status"] == "complete")
        s["downloaded_bytes"] += r["bytes"]
    result = dict(updated_utc=stamp(), mode=mode, pid=os.getpid(), counts=counts,
                  downloaded_bytes=sum(x["bytes"] for x in rows),
                  completed_bytes=sum(x["bytes"] for x in rows if x["status"] == "complete"),
                  known_planned_bytes=sum(x["expected_size"] or 0 for x in rows), sources=sources,
                  active=[dict(path=x["path"], bytes=x["bytes"], expected_size=x["expected_size"]) for x in rows if x["status"] == "downloading"],
                  errors=[dict(path=x["path"], error=x["error"], attempts=x["attempts"]) for x in rows if x["error"]])
    if mode != "snapshot":
        atomic_json(STATE / "status.json", result)
        atomic_json(STATE / "manifest.json", rows)
    if own:
        c.close()
    return result


def run(config):
    c = connect()
    c.execute("UPDATE files SET status='pending',error=NULL WHERE status IN ('downloading','paused')")
    c.commit()
    # Recover the rename/DB-commit window and missing completed files after power loss.
    for row in c.execute("SELECT * FROM files WHERE status='complete'").fetchall():
        p = DATA / row["path"]
        if not p.exists() or p.stat().st_size != row["bytes"]:
            c.execute("UPDATE files SET status='pending',bytes=0 WHERE id=?", (row["id"],))
    c.commit()
    with concurrent.futures.ThreadPoolExecutor(max_workers=config["workers"]) as pool:
        active = {}
        while True:
            for f in list(active):
                if f.done():
                    f.result()
                    del active[f]
            stopping = (STATE / "STOP").exists()
            if not stopping:
                candidates = c.execute("SELECT * FROM files WHERE status IN ('pending','retry') AND attempts < ? AND next_retry<=? ORDER BY priority,path", (config["max_attempts"], time.time())).fetchall()
                for row in candidates:
                    if len(active) >= config["workers"]:
                        break
                    archive_cap = int(config.get('github_archive_max_gb', 0.536870912) * 1e9)
                    reserved = c.execute("SELECT COALESCE(SUM(CASE WHEN status='complete' THEN bytes ELSE COALESCE(expected_size,?) END),0) FROM files WHERE status IN ('complete','downloading')", (archive_cap,)).fetchone()[0]
                    amount = row["expected_size"] if row["expected_size"] is not None else archive_cap
                    if reserved + amount > config["budget_gb"] * 1e9 or shutil.disk_usage(DATA).free < amount + config["reserve_free_gb"] * 1e9:
                        c.execute("UPDATE files SET status='paused',error='Storage budget or free-space reserve reached' WHERE id=?", (row["id"],))
                        c.commit()
                        continue
                    c.execute("UPDATE files SET status='downloading',error=NULL,attempts=attempts+1,updated=? WHERE id=?", (stamp(), row["id"]))
                    c.commit()
                    active[pool.submit(work, dict(row), config)] = row["id"]
            pending = c.execute("SELECT COUNT(*) FROM files WHERE status IN ('pending','retry') AND attempts < ?", (config["max_attempts"],)).fetchone()[0]
            unfinished = c.execute("SELECT COUNT(*) FROM files WHERE status!='complete'").fetchone()[0]
            mode = "stopping" if stopping else "running" if active else "waiting_for_retry" if pending else "incomplete" if unfinished else "complete"
            status(c, mode)
            if not active and (stopping or not pending):
                break
            time.sleep(2)
    c.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["discover", "run", "status", "all", "retry"])
    args = p.parse_args()
    config = json.loads((ROOT / "config/sources.json").read_text(encoding="utf-8"))
    if args.command == "status":
        print(json.dumps(status(), indent=2)); return
    with process_lock():
        if args.command == "retry":
            c = connect(); c.execute("UPDATE files SET status='pending',attempts=0,next_retry=0 WHERE status IN ('retry','paused')"); c.commit(); c.close()
        if args.command in ("all", "discover") and not (STATE / "STOP").exists():
            discover(config)
        if args.command in ("all", "run", "retry") and not (STATE / "STOP").exists():
            run(config)


if __name__ == "__main__":
    main()
