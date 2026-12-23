"""Resolve missing Chromium libraries from verified Input, with no apt/system writes."""

import json
import os
import re
import shutil
import subprocess
import uuid
from pathlib import Path

from playwright_offline import extract_archive, safe_member, verify_file


def parse_ldd(output, returncode=0):
    missing, abi = set(), []
    for line in output.splitlines():
        match = re.fullmatch(r"\s*(lib[^/\s]+)\s+=>\s+not found\s*", line)
        if match:
            missing.add(match[1])
        elif "not found" in line:
            abi.append(line.strip())
    if abi:
        raise RuntimeError("Linux ABI/version incompatibility: " + "; ".join(abi))
    if returncode and not missing and "not a dynamic executable" not in output:
        raise RuntimeError("ldd failed: " + output.strip())
    return sorted(missing)


def ldd_missing(executable, environment):
    result = subprocess.run(
        ["ldd", str(executable)],
        capture_output=True,
        text=True,
        check=False,
        env=environment,
    )
    return parse_ldd(result.stdout + result.stderr, result.returncode)


def find_bundle(input_root, work, source=None):
    if source:
        path = Path(source)
    else:
        candidates = [
            p.parent
            for p in Path(input_root).rglob("chromium-system-libs-manifest.json")
        ]
        if not candidates:
            candidates = list(Path(input_root).rglob("chromium-system-libs.zip"))
        if len(candidates) != 1:
            raise FileNotFoundError(
                "Attach chromium-system-libs.zip as Input, or set CHROMIUM_LIBS_INPUT. Candidates: "
                + str(candidates)
            )
        path = candidates[0]
    return (
        extract_archive(path, Path(work) / "packages")
        if path.is_file()
        else path.resolve()
    )


def ensure_native_libraries(
    executable, input_root, work, spec, *, source=None, environment=None
):
    environment = dict(os.environ if environment is None else environment)
    missing = ldd_missing(executable, environment)
    if not missing:
        return environment
    if not spec:
        raise RuntimeError("Missing Linux system libraries: " + ", ".join(missing))
    initial = list(missing)
    folder = find_bundle(input_root, work, source)
    private = Path(work) / "lib"
    private.mkdir(parents=True, exist_ok=True)
    paths = [str(private.resolve()), *environment.get("LD_LIBRARY_PATH", "").split(":")]
    environment["LD_LIBRARY_PATH"] = ":".join(dict.fromkeys(p for p in paths if p))
    added = []
    for _ in range(len(spec["libraries"]) + 1):
        unknown = sorted(set(missing) - spec["libraries"].keys())
        if unknown:
            raise RuntimeError(
                "Native bundle does not cover: "
                + ", ".join(unknown)
                + ". Existing runtime was not replaced."
            )
        changed = False
        for name in missing:
            if name in added:
                continue
            record = spec["libraries"][name]
            incoming = safe_member(folder, record["path"])
            verify_file(incoming, record)
            target = safe_member(private, name)
            if target.exists():
                verify_file(target, record)
            else:
                partial = target.with_name(target.name + ".partial-" + uuid.uuid4().hex)
                shutil.copyfile(incoming, partial)
                verify_file(partial, record)
                partial.chmod(0o644)
                partial.replace(target)
            added.append(name)
            changed = True
            print("Prepared missing Chromium library:", name, flush=True)
        remaining = ldd_missing(executable, environment)
        if not remaining:
            (Path(work) / "native-libraries.json").write_text(
                json.dumps(
                    {
                        "status": "ldd-passed",
                        "executable": str(executable),
                        "initial_missing": initial,
                        "provided": added,
                        "library_dir": str(private.resolve()),
                        "system_files_modified": False,
                        "source_distribution": spec["source_distribution"],
                    },
                    indent=2,
                )
                + "\n"
            )
            return environment
        if not changed:
            raise RuntimeError(
                "Native libraries remain unresolved: " + ", ".join(remaining)
            )
        missing = remaining
    raise RuntimeError("Chromium native dependency resolution did not converge")
