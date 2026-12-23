"""Diagnose notebook dependencies and install missing packages from local wheels."""

from __future__ import annotations

import hashlib
import importlib
import importlib.metadata as meta
import shlex
import subprocess
import sys
import zipfile
from email.parser import BytesParser
from pathlib import Path


def pinned_wheel_command(wheel, spec):
    """Reject renamed/corrupt inputs before pip can modify the environment."""
    wheel = Path(wheel)
    if wheel.name != spec["filename"] or wheel.stat().st_size != spec["size"]:
        raise ValueError("bitsandbytes wheel name/size differs from the pinned release")
    with wheel.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != spec["sha256"]:
            raise ValueError("bitsandbytes wheel SHA256 mismatch")
    return [
        sys.executable,
        "-m",
        "pip",
        "install",
        "--no-index",
        "--no-deps",
        "--disable-pip-version-check",
        str(wheel.resolve()),
    ]


def install_bitsandbytes_from_input(input_root, spec):
    try:
        if meta.version("bitsandbytes") == spec["version"]:
            print("bitsandbytes", spec["version"], "already installed", flush=True)
            return False
    except meta.PackageNotFoundError:
        pass
    wheels = sorted(Path(input_root).rglob(spec["filename"]))
    if not wheels:
        raise FileNotFoundError(
            "Upload and attach this wheel as Kaggle Input: " + spec["filename"]
        )
    wheel = wheels[0]
    command = pinned_wheel_command(wheel, spec)
    if "bitsandbytes" in sys.modules:
        raise RuntimeError(
            "Restart the kernel before replacing an imported bitsandbytes."
        )
    try:
        from packaging.requirements import Requirement
        from packaging.version import Version
    except ImportError:
        raise RuntimeError(
            "Install packaging>=20.9 before the bitsandbytes-only wheel."
        ) from None
    with zipfile.ZipFile(wheel) as z:
        metadata = BytesParser().parsebytes(
            z.read(f"bitsandbytes-{spec['version']}.dist-info/METADATA")
        )
    for line in metadata.get_all("Requires-Dist", []):
        requirement = Requirement(line)
        if requirement.marker and not requirement.marker.evaluate({"extra": ""}):
            continue
        try:
            installed = meta.version(requirement.name)
        except meta.PackageNotFoundError:
            raise RuntimeError(
                "The single wheel needs a preinstalled dependency: " + line
            ) from None
        if Version(installed) not in requirement.specifier:
            raise RuntimeError(
                f"{line} required; installed {installed}. No dependencies were replaced."
            )
    print("Installing verified local wheel:", wheel, flush=True)
    subprocess.run(command, check=True)
    importlib.invalidate_caches()
    if meta.version("bitsandbytes") != spec["version"]:
        raise RuntimeError("bitsandbytes installation was not applied to this kernel")
    print(
        "bitsandbytes",
        spec["version"],
        "installed; other packages were not changed",
        flush=True,
    )
    return True


def inventory(specs):
    versions, missing = {}, []
    for name in ["torch", *specs]:
        try:
            versions[name] = meta.version(name)
        except meta.PackageNotFoundError:
            missing.append(name)
    return versions, missing


def install_command(specs, missing, folders, constraints, executable=None):
    if "torch" in missing:
        raise RuntimeError("CUDA PyTorch is missing; prepare the GPU runtime first.")
    if not missing:
        return []
    if not folders:
        raise FileNotFoundError("No local .whl files. Attach a Linux wheel Dataset.")
    return [
        executable or sys.executable,
        "-m",
        "pip",
        "install",
        "--no-index",
        "--only-binary=:all:",
        "--disable-pip-version-check",
        "--constraint",
        str(constraints),
        *[arg for folder in folders for arg in ("--find-links", str(folder))],
        *[specs[name] for name in missing],
    ]


def check_dependencies(specs, input_root, work, *, install=False, wheel_dirs=()):
    versions, missing = inventory(specs)
    print("Notebook Python:", sys.executable, sys.version.split()[0], flush=True)
    for name in ["torch", *specs]:
        print(name, versions.get(name, "MISSING"), flush=True)
    if not missing:
        return versions
    print("Missing:", ", ".join(missing), flush=True)
    folders = sorted({Path(p).resolve() for p in wheel_dirs})
    if not folders:
        folders = sorted({p.parent.resolve() for p in Path(input_root).rglob("*.whl")})
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    constraints = work / "keep-cuda-runtime.txt"
    keep = []
    for name in ["torch", "torchvision", "torchaudio"]:
        try:
            keep.append(name + "==" + meta.version(name))
        except meta.PackageNotFoundError:
            pass
    constraints.write_text("\n".join(keep) + "\n", encoding="utf-8")
    command = install_command(specs, missing, folders, constraints)
    print("Offline install command:", shlex.join(command), flush=True)
    if not install:
        raise RuntimeError(
            "Missing packages: "
            + ", ".join(missing)
            + ". Run the printed command in this kernel or set "
            "INSTALL_MISSING_DEPENDENCIES=True. Internet stays OFF. "
            "Wheels must match this Python/Linux runtime."
        )
    subprocess.run(command, check=True)
    importlib.invalidate_caches()
    _, remaining = inventory(specs)
    if remaining:
        raise RuntimeError("Still missing after local install: " + ", ".join(remaining))
    raise RuntimeError(
        "Local installation completed. Restart the notebook kernel and Run All "
        "to avoid using already imported packages from the old environment."
    )
