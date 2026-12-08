"""Portable, pinned public-data downloader. No discovery or Git required."""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import signal
import sys
from urllib.parse import urlsplit

import collect


def load_manifest(path, allow_localhost=False):
    blob = Path(path).read_bytes()
    obj = json.loads(blob)
    if obj.get("version") != 1 or not obj.get("files"):
        raise ValueError("Unsupported or empty manifest")
    paths, ids = set(), set()
    for row in obj["files"]:
        p = row["path"]
        parts = PurePosixPath(p).parts
        if (not p.startswith("raw/") or "\\" in p or ":" in p
                or any(x in ("", ".", "..") for x in p.split("/"))
                or any(x.endswith((".", " ")) or re.search(r'[<>"|?*\x00-\x1f]', x)
                       or re.match(r"^(CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])(?:\.|$)", x, re.I)
                       for x in parts)):
            raise ValueError("Unsafe output path: " + p)
        url = urlsplit(row["url"])
        public = url.scheme == "https" and url.hostname in {"huggingface.co", "codeload.github.com"} and url.port in (None, 443)
        local = allow_localhost and url.scheme == "http" and url.hostname == "127.0.0.1"
        if not (public or local) or url.username or url.password or url.fragment:
            raise ValueError("Unsupported download URL")
        if not re.fullmatch(r"[0-9a-f]{64}", row["expected_sha256"]):
            raise ValueError("Missing SHA256")
        if type(row["expected_size"]) is not int or row["expected_size"] < 0:
            raise ValueError("Invalid file size")
        if row["id"] != hashlib.sha256(row["url"].encode()).hexdigest():
            raise ValueError("URL identity mismatch")
        if p.casefold() in paths or row["id"] in ids:
            raise ValueError("Duplicate file")
        paths.add(p.casefold()); ids.add(row["id"])
    return obj["files"], hashlib.sha256(blob).hexdigest()


def configure(root):
    collect.ROOT = Path(root).resolve()
    collect.DATA = collect.ROOT / "data"
    collect.STATE = collect.DATA / "state"
    collect.DB = collect.STATE / "manifest.sqlite3"


def import_manifest(rows, digest):
    identity = collect.STATE / "portable-manifest.json"
    if identity.exists() and json.loads(identity.read_text())["sha256"] != digest:
        raise ValueError("This output folder belongs to a different manifest; choose another --root")
    c = collect.connect()
    try:
        existing = {r["id"]: dict(r) for r in c.execute("SELECT * FROM files")}
        expected = {r["id"]: r for r in rows}
        for key, old in existing.items():
            new = expected.get(key)
            if new is None or any(old[k] != new[k] for k in ("path", "url", "expected_size", "expected_sha256")):
                raise ValueError("Existing collection does not match portable manifest")
        with c:
            for row in rows:
                fields = ("id", "source", "revision", "url", "path", "expected_size", "expected_sha256", "license", "purpose", "split", "priority")
                c.execute("INSERT OR IGNORE INTO files (" + ",".join(fields) + ",updated) VALUES (" + ",".join("?" for _ in range(len(fields)+1)) + ")",
                          tuple(row[k] for k in fields) + (collect.stamp(),))
        collect.atomic_json(identity, dict(sha256=digest))
    finally:
        c.close()


def main(argv=None):
    home = Path(sys.executable).parent if getattr(sys, "frozen", False) else Path(__file__).resolve().parents[1]
    default_manifest = home / ("collection.lock.json" if getattr(sys, "frozen", False) else "config/collection.lock.json")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", nargs="?", default="plan", choices=("plan", "start", "status", "stop", "retry"))
    parser.add_argument("--root", type=Path, default=home / "downloads")
    parser.add_argument("--manifest", type=Path, default=default_manifest)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=4)
    parser.add_argument("--reserve-gb", type=float, default=50)
    parser.add_argument("--automatic", action="store_true", help="Respect a previous Stop request")
    parser.add_argument("--allow-localhost", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if not 0 <= args.reserve_gb <= 100000:
        parser.error("reserve-gb must be finite and nonnegative")
    configure(args.root)
    if args.command == "stop":
        collect.STATE.mkdir(parents=True, exist_ok=True)
        (collect.STATE / "STOP").write_text("Requested by user\n")
        print("Stop requested. Wait for current network reads to finish.", flush=True)
        return 0
    if args.command == "status":
        if not collect.DB.exists():
            print("Collection has not started."); return 0
        info = collect.status()
        print(json.dumps({k: info[k] for k in ("counts", "downloaded_bytes", "completed_bytes", "active", "errors")}, indent=2))
        return 0
    rows, digest = load_manifest(args.manifest, args.allow_localhost)
    total = sum(r["expected_size"] for r in rows)
    print(f"Files: {len(rows):,}; total: {total / 1e9:.3f} GB; reserve: {args.reserve_gb:g} GB", flush=True)
    print("Output: " + str(collect.DATA), flush=True)
    print("Manifest SHA256: " + digest, flush=True)
    if args.command == "plan":
        return 0
    collect.STATE.mkdir(parents=True, exist_ok=True)
    with collect.process_lock():
        import_manifest(rows, digest)
        if args.automatic and (collect.STATE / "STOP").exists():
            print("Paused by user. Run Start.cmd to resume."); return 2
        # Resolve every destination before starting; reject junction/symlink escapes.
        for r in rows:
            (collect.DATA / r["path"]).resolve().relative_to(collect.DATA.resolve())
        remaining = 0
        for r in rows:
            p = collect.DATA / r["path"]
            part = p.with_suffix(p.suffix + ".part")
            present = p.stat().st_size if p.exists() else part.stat().st_size if part.exists() else 0
            remaining += max(0, r["expected_size"] - min(present, r["expected_size"]))
        required = remaining + args.reserve_gb * 1e9
        if shutil.disk_usage(collect.DATA).free < required:
            print(f"Not enough free space: need approximately {required / 1e9:.3f} GB more free on this drive.")
            print("Move the entire package to a larger drive, or use --root D:\\GGA-downloads.")
            return 2
        (collect.STATE / "STOP").unlink(missing_ok=True)
        if args.command == "retry":
            c = collect.connect()
            try:
                c.execute("UPDATE files SET status='pending',attempts=0,next_retry=0 WHERE status!='complete'")
                c.commit()
            finally:
                c.close()
        def stop_signal(signum, frame):
            (collect.STATE / "STOP").write_text("Keyboard interrupt\n")
            print("Stopping safely; please wait...", flush=True)
        previous = signal.signal(signal.SIGINT, stop_signal)
        try:
            collect.run(dict(workers=args.workers, reserve_free_gb=args.reserve_gb,
                             budget_gb=total / 1e9 + 1, max_attempts=8))
        finally:
            signal.signal(signal.SIGINT, previous)
        info = collect.status()
        print(json.dumps(info["counts"], indent=2), flush=True)
        return 0 if info["counts"].get("complete", 0) == len(rows) else 2


if __name__ == "__main__":
    try:
        result = main()
    except Exception as exc:
        print("ERROR: " + str(exc), file=sys.stderr, flush=True)
        result = 1
    if getattr(sys, "frozen", False) and len(sys.argv) == 1:
        input("Use Start.cmd to download. Press Enter to close.")
    sys.exit(result)
