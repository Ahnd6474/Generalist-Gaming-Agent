"""Package missing Chromium libraries without replacing the target Linux runtime."""

import hashlib
import io
import json
import posixpath
import re
import tarfile
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def digest(data):
    return hashlib.sha256(data).hexdigest()


def fetch(item, target):
    if not target.exists():
        partial = target.with_suffix(target.suffix + ".partial")
        with urllib.request.urlopen(item["url"], timeout=45) as response:
            data = response.read()
        if digest(data) != item["sha256"]:
            raise ValueError("download SHA differs: " + item["filename"])
        partial.write_bytes(data)
        partial.replace(target)
    data = target.read_bytes()
    if digest(data) != item["sha256"]:
        raise ValueError("cached SHA differs: " + item["filename"])
    return data


def ar_members(data):
    if data[:8] != b"!<arch>\n":
        raise ValueError("not a Debian ar package")
    result, offset = {}, 8
    while offset < len(data):
        header = data[offset : offset + 60]
        if len(header) != 60 or header[58:60] != b"`\n":
            raise ValueError("invalid ar header")
        name = header[:16].decode().strip().rstrip("/")
        size = int(header[48:58])
        offset += 60
        result[name] = data[offset : offset + size]
        offset += size + size % 2
    return result


def library_from_deb(data, soname):
    members = ar_members(data)
    payload = next(v for k, v in members.items() if k.startswith("data.tar."))
    with tarfile.open(fileobj=io.BytesIO(payload), mode="r:*") as tar:
        index = {posixpath.normpath(m.name): m for m in tar.getmembers()}
        entry = next(m for m in index.values() if posixpath.basename(m.name) == soname)
        for _ in range(16):
            if not entry.issym() and not entry.islnk():
                break
            name = (
                posixpath.join(posixpath.dirname(entry.name), entry.linkname)
                if entry.issym()
                else entry.linkname
            )
            name = posixpath.normpath(name)
            if name.startswith(("../", "/")):
                raise ValueError("Debian link escaped package")
            entry = index[name]
        else:
            raise ValueError("Debian link cycle")
        if not entry.isfile():
            raise ValueError("not a regular shared library")
        value = tar.extractfile(entry).read()
        if value[:4] != b"\x7fELF" or int.from_bytes(value[18:20], "little") != 62:
            raise ValueError("library is not Linux x86-64 ELF")
        copyright_entry = next(
            m for m in index.values() if m.name.endswith("/copyright") and m.isfile()
        )
        copyright_text = tar.extractfile(copyright_entry).read()
        return value, copyright_text


def main():
    lock = json.loads((ROOT / "config/chromium_system_libs.lock.json").read_text())
    out = ROOT / ".tools/kaggle-chromium-system-libs"
    out.mkdir(parents=True, exist_ok=True)
    payload = out / "bundle"
    (payload / "lib").mkdir(parents=True, exist_ok=True)
    (payload / "licenses").mkdir(exist_ok=True)
    (payload / "sources").mkdir(exist_ok=True)
    libraries = {}
    for item in lock["packages"]:
        data = fetch(item, out / item["filename"])
        value, copyright_text = library_from_deb(data, item["soname"])
        path = payload / "lib" / item["soname"]
        path.write_bytes(value)
        (payload / "licenses" / (item["name"] + ".txt")).write_bytes(copyright_text)
        glibc = sorted(
            {v.decode() for v in re.findall(rb"GLIBC_([0-9.]+)\x00", value)},
            key=lambda v: tuple(map(int, v.split("."))),
        )
        libraries[item["soname"]] = {
            "path": "lib/" + item["soname"],
            "size": len(value),
            "sha256": digest(value),
            "package": item["name"],
            "version": item["version"],
            "source": item["url"],
            "glibc_symbol_versions": glibc,
        }
        print("VERIFIED", item["name"], "->", item["soname"], len(value), flush=True)
    for item in lock["sources"]:
        fetch(item, payload / "sources" / item["filename"])
    (payload / "sources" / "package-sources.json").write_text(
        json.dumps(lock, indent=2) + "\n"
    )
    spec = {
        "schema": "gga-chromium-system-libs-v1",
        "platform": "linux-x86_64",
        "source_distribution": lock["source_distribution"],
        "libraries": libraries,
        "system_files_modified": False,
        "linux_execution_tested": False,
    }
    text = json.dumps(spec, indent=2) + "\n"
    (ROOT / "config/kaggle_chromium_system_libs.json").write_text(text)
    (payload / "chromium-system-libs-manifest.json").write_text(text)
    archive = out / "chromium-system-libs.zip"
    partial = archive.with_suffix(".zip.partial")
    with zipfile.ZipFile(partial, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for path in sorted(payload.rglob("*")):
            if path.is_file():
                z.write(path, path.relative_to(payload).as_posix())
    partial.replace(archive)
    proof = {
        "status": "verified",
        "file": str(archive),
        "bytes": archive.stat().st_size,
        "sha256": digest(archive.read_bytes()),
        "libraries": list(libraries),
        "linux_execution_tested": False,
    }
    (out / "verification.json").write_text(json.dumps(proof, indent=2) + "\n")
    print(json.dumps(proof, indent=2), flush=True)


if __name__ == "__main__":
    main()
