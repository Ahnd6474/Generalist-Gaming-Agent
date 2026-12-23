"""Prepare Python 3.13/Linux Playwright wheels and matching headless Chromium."""

import hashlib
import json
import shutil
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    config = ROOT / "config/kaggle_playwright_offline.json"
    spec = json.loads(config.read_text())
    out = ROOT / ".tools/kaggle-playwright-offline"
    out.mkdir(exist_ok=True, parents=True)
    for item in spec["files"]:
        path = out / item["filename"]
        if not path.exists():
            partial = path.with_suffix(path.suffix + ".partial")
            with (
                urllib.request.urlopen(item["url"], timeout=60) as response,
                partial.open("xb") as f,
            ):
                while block := response.read(1024 * 1024):
                    f.write(block)
            partial.replace(path)
        with path.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        if path.stat().st_size != item["size"] or digest != item["sha256"]:
            raise ValueError("file differs from pinned source: " + path.name)
        with zipfile.ZipFile(path) as z:
            if z.testzip():
                raise ValueError("ZIP CRC differs: " + path.name)
            if item["kind"] == "browser":
                header = z.read(item["executable"])[:20]
                if (
                    header[:4] != b"\x7fELF"
                    or int.from_bytes(header[18:20], "little") != 62
                ):
                    raise ValueError("not Linux x86-64 executable")
            elif item["name"] == "playwright":
                browsers = json.loads(
                    z.read("playwright/driver/package/browsers.json")
                )["browsers"]
                if (
                    next(b for b in browsers if b["name"] == "chromium-headless-shell")[
                        "revision"
                    ]
                    != spec["browser_revision"]
                ):
                    raise ValueError("Playwright/browser revision differs")
        print("VERIFIED", path.name, flush=True)
    manifest = out / "playwright-offline-manifest.json"
    manifest.write_bytes(config.read_bytes())
    archive = out / "playwright-offline-flat.zip"
    partial = archive.with_suffix(".zip.partial")
    with zipfile.ZipFile(partial, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for name in [
            manifest.name,
            *[f["filename"] for f in spec["files"] if f["kind"] == "wheel"],
        ]:
            z.write(out / name, name)
        for item in spec["files"]:
            if item["kind"] != "browser":
                continue
            with zipfile.ZipFile(out / item["filename"]) as source:
                for member in source.infolist():
                    if member.is_dir():
                        continue
                    target = zipfile.ZipInfo(
                        "browsers/" + item["install_dir"] + "/" + member.filename
                    )
                    target.compress_type = zipfile.ZIP_DEFLATED
                    target.external_attr = member.external_attr
                    with (
                        source.open(member) as incoming,
                        z.open(target, "w", force_zip64=True) as outgoing,
                    ):
                        shutil.copyfileobj(incoming, outgoing, 1024 * 1024)
    partial.replace(archive)
    with archive.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    proof = {
        "status": "verified",
        "archive": str(archive),
        "bytes": archive.stat().st_size,
        "sha256": digest,
        "python": spec["python"],
        "browser_revision": spec["browser_revision"],
        "linux_execution_tested": False,
    }
    (out / "verification-flat.json").write_text(json.dumps(proof, indent=2) + "\n")
    print(json.dumps(proof, indent=2), flush=True)


if __name__ == "__main__":
    main()
