"""Install and smoke-test a pinned Input-only Linux Playwright/browser bundle."""

from __future__ import annotations

import hashlib
import importlib
import importlib.metadata as meta
import json
import os
import shutil
import stat
import subprocess
import sys
import uuid
import zipfile
from pathlib import Path, PurePosixPath


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def safe_member(root, name):
    root = Path(root).resolve()
    relative = PurePosixPath(name)
    if (
        not relative.parts
        or relative.is_absolute()
        or ".." in relative.parts
        or any(c in name for c in ("\\", ":", "\x00"))
    ):
        raise ValueError("unsafe browser member: " + name)
    path = root.joinpath(*relative.parts).resolve()
    if not path.is_relative_to(root):
        raise ValueError("browser member escaped input/cache: " + name)
    return path


def verify_file(path, record):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError("Playwright file is missing: " + str(path))
    size = path.stat().st_size
    if size != record["size"]:
        raise ValueError(
            f"Playwright file size differs: {path} ({size} != {record['size']})"
        )
    if sha(path) != record["sha256"]:
        raise ValueError("Playwright file SHA256 differs: " + str(path))


def regular_source(folder, item):
    direct = safe_member(folder, item["filename"])
    candidates = (
        [direct]
        if direct.is_file()
        else [p for p in Path(folder).rglob(item["filename"]) if p.is_file()]
    )
    if not candidates:
        raise FileNotFoundError(
            "Playwright wheel is missing: " + item["filename"] + " under " + str(folder)
        )
    path = candidates[0].resolve()
    if not path.is_relative_to(Path(folder).resolve()):
        raise ValueError("Playwright input escaped bundle")
    verify_file(path, item)
    return path


def verify_expanded_tree(root, item, strip=0):
    records = item.get("expanded_files")
    if not records:
        raise ValueError(
            "Expanded-browser hashes unavailable; use the updated notebook"
        )
    prefix = PurePosixPath(item["executable"]).parts[:strip]
    selected = []
    for name, record in records.items():
        parts = PurePosixPath(name).parts
        if parts[:strip] != prefix or len(parts) <= strip:
            raise ValueError("cannot strip a mixed browser archive root")
        relative = PurePosixPath(*parts[strip:]).as_posix()
        path = safe_member(root, relative)
        verify_file(path, record)
        selected.append((name, path, record))
    return selected


def browser_source(folder, item):
    direct = safe_member(folder, item["filename"])
    archives = (
        [direct]
        if direct.is_file()
        else [p for p in Path(folder).rglob(item["filename"]) if p.is_file()]
    )
    if archives:
        archive = archives[0].resolve()
        if not archive.is_relative_to(Path(folder).resolve()):
            raise ValueError("browser archive escaped bundle")
        verify_file(archive, item)
        return {"kind": "archive", "path": archive}
    errors = []
    executable_parts = PurePosixPath(item["executable"]).parts
    candidates = sorted(
        p for p in Path(folder).rglob(executable_parts[-1]) if p.is_file()
    )
    for executable in candidates:
        for strip in range(len(executable_parts)):
            root = executable.parents[len(executable_parts) - strip - 1].resolve()
            if not root.is_relative_to(Path(folder).resolve()):
                continue
            try:
                verify_expanded_tree(root, item, strip)
            except (ValueError, FileNotFoundError) as error:
                errors.append(str(error))
                continue
            print("Verified unpacked browser:", item["name"], root, flush=True)
            return {"kind": "expanded", "path": root, "strip": strip}
    detail = "; ".join(errors[:3]) or "no matching unpacked executable found"
    raise FileNotFoundError(
        f"Browser archive absent: {direct}. Expanded-input verification failed: {detail}"
    )


def verify_files(folder, spec):
    sources = {}
    for item in spec["files"]:
        sources[item["filename"]] = (
            browser_source(folder, item)
            if item.get("kind") == "browser"
            else {"kind": "file", "path": regular_source(folder, item)}
        )
    return sources


def stage_browser(source, item, destination):
    if source["kind"] == "archive":
        return extract_archive(source["path"], destination)
    selected = verify_expanded_tree(source["path"], item, source["strip"])
    destination = Path(destination)
    if destination.exists():
        verify_expanded_tree(destination, item)
        return destination
    temporary = destination.with_name(destination.name + ".partial-" + uuid.uuid4().hex)
    temporary.mkdir(parents=True)
    for name, path, record in selected:
        target = safe_member(temporary, name)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
        verify_file(target, record)
        target.chmod(record["mode"] or 0o644)
    (temporary / "gga-extraction.json").write_text(
        json.dumps(
            {
                "source_archive_sha256": item["sha256"],
                "verified_expanded_members": len(selected),
            }
        )
    )
    temporary.replace(destination)
    return destination


def extract_archive(archive, destination):
    """Bounded extraction that keeps Linux modes and retains interrupted attempts."""
    archive, destination = Path(archive), Path(destination)
    digest = sha(archive)
    marker = destination / "gga-extraction.json"
    if marker.exists() and json.loads(marker.read_text())["archive_sha256"] == digest:
        return destination
    if destination.exists():
        raise FileExistsError(
            "incomplete/different cache retained: " + str(destination)
        )
    with zipfile.ZipFile(archive) as z:
        members = z.infolist()
        if len(members) > 20000 or sum(i.file_size for i in members) > 1_500_000_000:
            raise ValueError("browser archive exceeds extraction limit")
        for item in members:
            path = PurePosixPath(item.filename)
            mode = item.external_attr >> 16
            if (
                path.is_absolute()
                or ".." in path.parts
                or "\\" in item.orig_filename
                or "\x00" in item.orig_filename
                or ":" in item.orig_filename
                or stat.S_ISLNK(mode)
            ):
                raise ValueError("unsafe browser archive path: " + item.filename)
        temporary = destination.with_name(
            destination.name + ".partial-" + uuid.uuid4().hex
        )
        temporary.mkdir(parents=True)
        for item in members:
            target = temporary / item.filename
            if not target.resolve().is_relative_to(temporary.resolve()):
                raise ValueError("browser archive escaped cache")
            if item.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(item) as source, target.open("xb") as output:
                while block := source.read(1024 * 1024):
                    output.write(block)
            target.chmod((item.external_attr >> 16 & 0o777) or 0o644)
        (temporary / "gga-extraction.json").write_text(
            json.dumps({"archive_sha256": digest})
        )
        temporary.replace(destination)
    return destination


def locate_bundle(input_root, work, source=None):
    if source:
        path = Path(source)
    else:
        candidates = [
            p.parent for p in Path(input_root).rglob("playwright-offline-manifest.json")
        ]
        if not candidates:
            candidates = list(Path(input_root).rglob("playwright-offline*.zip"))
        if len(candidates) != 1:
            raise FileNotFoundError(
                "Attach playwright-offline*.zip or set PLAYWRIGHT_INPUT. Candidates: "
                + str(candidates)
            )
        path = candidates[0]
    return (
        extract_archive(path, Path(work) / "packages")
        if path.is_file()
        else path.resolve()
    )


def wheel_plan(folder, spec, sources=None):
    """Only Playwright and its greenlet dependency can be changed."""
    from packaging.version import Version

    selected = []
    for item in spec["files"]:
        if item["kind"] != "wheel":
            continue
        try:
            installed = meta.version(item["name"])
        except meta.PackageNotFoundError:
            installed = None
        acceptable = installed == item["version"]
        if item["name"] == "greenlet" and installed:
            acceptable = Version("3.1.1") <= Version(installed) < Version("4")
        if acceptable:
            continue
        if item["name"] in sys.modules:
            raise RuntimeError(
                "Restart the kernel before replacing imported " + item["name"]
            )
        path = (
            sources[item["filename"]]["path"]
            if sources
            else Path(folder) / item["filename"]
        )
        selected.append(str(path.resolve()))
    return (
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--no-index",
            "--no-deps",
            "--disable-pip-version-check",
            *selected,
        ]
        if selected
        else []
    )


def prepare_playwright(
    input_root,
    work,
    spec,
    *,
    source=None,
    browser_dir=None,
    system_libs=None,
    system_libs_source=None,
):
    if not sys.platform.startswith("linux") or sys.version_info[:2] != (3, 13):
        raise RuntimeError(
            "This bundle targets the reported Kaggle Linux/Python 3.13 runtime."
        )
    work = Path(work)
    folder = locate_bundle(input_root, work, source)
    sources = verify_files(folder, spec)
    command = wheel_plan(folder, spec, sources)
    if command:
        print("Installing local Playwright/greenlet wheels", flush=True)
        subprocess.run(command, check=True)
        importlib.invalidate_caches()
    if meta.version("playwright") != spec["playwright_version"]:
        raise RuntimeError("Playwright version differs from browser bundle")
    environment = os.environ.copy()
    if browser_dir is None:
        browser_dir = work / "browsers"
        for item in spec["files"]:
            if item["kind"] != "browser":
                continue
            target = stage_browser(
                sources[item["filename"]], item, browser_dir / item["install_dir"]
            )
            executable = target / item["executable"]
            executable.chmod(executable.stat().st_mode | 0o111)
            from chromium_native import ensure_native_libraries

            environment = ensure_native_libraries(
                executable,
                input_root,
                work / "native",
                system_libs,
                source=system_libs_source,
                environment=environment,
            )
            (target / "INSTALLATION_COMPLETE").touch()
    environment.update(
        PLAYWRIGHT_BROWSERS_PATH=str(Path(browser_dir).resolve()),
        PLAYWRIGHT_SKIP_BROWSER_DOWNLOAD="1",
        GGA_HEADLESS="1",
    )
    code = """import json
from playwright.sync_api import sync_playwright
with sync_playwright() as p:
    b=p.chromium.launch(headless=True,args=['--no-sandbox','--disable-dev-shm-usage'])
    page=b.new_page();page.set_content('<canvas width="64" height="64"></canvas>')
    image=page.screenshot();assert image.startswith(b'\\x89PNG')
    print(json.dumps({'playwright_browser':'passed','version':b.version,'png_bytes':len(image)}),flush=True)
    b.close()
"""
    print("Checking Linux Chromium before GPU model load", flush=True)
    subprocess.run([sys.executable, "-c", code], check=True, env=environment)
    for name in [
        "PLAYWRIGHT_BROWSERS_PATH",
        "PLAYWRIGHT_SKIP_BROWSER_DOWNLOAD",
        "GGA_HEADLESS",
        "LD_LIBRARY_PATH",
    ]:
        if name in environment:
            os.environ[name] = environment[name]
    return Path(browser_dir).resolve()
