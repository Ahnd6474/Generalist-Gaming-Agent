"""Export a fixed download list and build the Windows collector distribution."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh-lock", action="store_true", help="Export current local database; otherwise preserve the checked-in lock")
    args = parser.parse_args()
    lock = ROOT / "config/collection.lock.json"
    if args.refresh_lock or not lock.exists():
        c = sqlite3.connect((ROOT / "data/state/manifest.sqlite3").as_uri() + "?mode=ro", uri=True)
        c.row_factory = sqlite3.Row
        rows = []
        for item in c.execute("SELECT * FROM files ORDER BY priority,path").fetchall():
            r = dict(item)
            size = r["expected_size"] if r["expected_size"] is not None else r["bytes"] if r["status"] == "complete" else None
            sha = r["expected_sha256"] or r["sha256"]
            if size is None or not sha:
                raise ValueError("Cannot pin incomplete metadata: " + r["path"])
            row = {k: r[k] for k in ("id", "source", "revision", "url", "path", "license", "purpose", "split", "priority")}
            row.update(expected_size=size, expected_sha256=sha)
            rows.append(row)
        c.close()
        lock.write_text(json.dumps(dict(version=1, files=rows), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    from portable_collect import load_manifest
    rows, digest = load_manifest(lock)
    package = ROOT / "dist/GGA-Collector-Windows-x64"
    package.mkdir(parents=True, exist_ok=True)
    work = ROOT / "data/tools/collector-build"
    work.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, "-m", "PyInstaller", "--noconfirm", "--onefile", "--console", "--noupx",
                    "--name", "GGA-Collector", "--distpath", str(package), "--workpath", str(work / "work"),
                    "--specpath", str(work), str(ROOT / "scripts/portable_collect.py")], check=True, cwd=ROOT)
    shutil.copy2(lock, package / lock.name)
    shutil.copy2(ROOT / "LICENSE", package / "LICENSE.txt")
    shutil.copy2(Path(sys.base_prefix) / "LICENSE.txt", package / "PYTHON-LICENSE.txt")
    shutil.copy2(ROOT / "docs/PORTABLE_COLLECTOR.md", package / "README.md")
    shutil.copy2(ROOT / "scripts/portable_autostart.ps1", package / "Autostart.ps1")
    source = package / "source"
    source.mkdir(exist_ok=True)
    for name in ("collect.py", "portable_collect.py", "build_portable_collector.py"):
        shutil.copy2(ROOT / "scripts" / name, source / name)
    for label, command in (("Start", "start"), ("Status", "status"), ("Stop", "stop"), ("Retry", "retry"), ("Plan", "plan")):
        (package / (label + ".cmd")).write_text('@echo off\n"%~dp0GGA-Collector.exe" ' + command + ' %*\npause\n', encoding="ascii")
    for label, option in (("Enable-Autostart", "Enable"), ("Disable-Autostart", "Disable")):
        (package / (label + ".cmd")).write_text('@echo off\npowershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0Autostart.ps1" -' + option + '\npause\n', encoding="ascii")
    (package / "collection.lock.sha256").write_text(digest + "  collection.lock.json\n", encoding="ascii")
    freeze = subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True)
    (package / "build-requirements.txt").write_text(freeze, encoding="utf-8")
    archive = package.with_suffix(".zip")
    # Never include downloaded data or unrelated files from an earlier package run.
    included = [package / name for name in ("GGA-Collector.exe", "collection.lock.json", "collection.lock.sha256", "LICENSE.txt", "PYTHON-LICENSE.txt", "README.md", "Autostart.ps1", "build-requirements.txt")]
    included += [package / (label + ".cmd") for label in ("Start", "Status", "Stop", "Retry", "Plan", "Enable-Autostart", "Disable-Autostart")]
    included += [source / name for name in ("collect.py", "portable_collect.py", "build_portable_collector.py")]
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
        for path in included:
            z.write(path, path.relative_to(package.parent))
    sha = hashlib.sha256(archive.read_bytes()).hexdigest()
    archive.with_suffix(".zip.sha256").write_text(sha + "  " + archive.name + "\n", encoding="ascii")
    print(json.dumps(dict(archive=str(archive), bytes=archive.stat().st_size, sha256=sha, files=len(rows), dataset_bytes=sum(r["expected_size"] for r in rows)), indent=2))


if __name__ == "__main__":
    main()
