"""Create a self-contained, size-bounded naru training job without raw data or weights."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from training.native_data import verify as verify_native
from training.qwen_data import read_json, sha256, write_json
from training.qwen_data import verify as verify_gui


def relocate(source, target, declared, *, native):
    """Copy immutable images independently and rewrite only their declared paths."""
    manifest = read_json(source / "manifest.json")
    original_digest = sha256(source / "manifest.json")
    target.mkdir(parents=True)
    old = Path(manifest["export_root"])
    image_names = {str(old / item["path"]): item["path"] for item in manifest["images"]}
    for image in manifest["images"]:
        dest = target / image["path"]
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / image["path"], dest)
    for name in manifest["files"]:
        dest = target / name
        if name.endswith(".provenance.jsonl") or name == "excluded.jsonl":
            shutil.copyfile(source / name, dest)
        else:
            with (
                (source / name).open(encoding="utf-8") as src,
                dest.open("w", encoding="utf-8") as out,
            ):
                for line in src:
                    row = json.loads(line)
                    row["images"] = [
                        str(declared / image_names[path]) for path in row["images"]
                    ]
                    out.write(
                        json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n"
                    )
        manifest["files"][name] = sha256(dest)
    manifest["export_root"] = str(declared)
    manifest["relocated_from"] = {
        "root": str(source),
        "manifest_sha256": original_digest,
    }
    write_json(target / "manifest.json", manifest)
    if native:
        verify_native(target, declared_root=declared)
    else:
        verify_gui(target, image_root=target, declared_root=declared)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", type=Path, default=ROOT / "data/qwen_sft/native-v2")
    parser.add_argument("--gui", type=Path, default=ROOT / "data/qwen_sft/miniwob-v1")
    parser.add_argument("--output", type=Path, default=ROOT / ".tools/qwen-train-job")
    args = parser.parse_args(argv)
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError("job bundle exists; choose a new version")
    if not output.is_relative_to(ROOT / ".tools"):
        raise ValueError("job output must be inside project .tools")
    verify_native(args.native)
    verify_gui(args.gui)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".qwen-job-", dir=output.parent) as temp:
        stage = Path(temp) / "job"
        stage.mkdir()
        for name in [
            "training/__init__.py",
            "training/native_actions.py",
            "training/native_data.py",
            "training/qwen_data.py",
            "training/qwen_sft.py",
            "training/qwen_curriculum.py",
            "config/qwen35_gui_lora.json",
            "requirements-qwen.txt",
            "requirements-qwen.lock.txt",
        ]:
            dest = stage / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, dest)
        harness = stage / "generalist-gaming-agent/gga"
        harness.mkdir(parents=True)
        for path in (ROOT / "generalist-gaming-agent/gga").glob("*.py"):
            shutil.copyfile(path, harness / path.name)
        for source, name, native in [
            (args.native, "native-v2", True),
            (args.gui, "miniwob-v1", False),
        ]:
            relative = Path("data/qwen_sft") / name
            relocate(source, stage / relative, output / relative, native=native)
        bootstrap = """import os,pathlib,subprocess,sys
v=pathlib.Path('.venv')
subprocess.run([sys.executable,'-m','venv','--system-site-packages',str(v)],check=True)
p=str(v/'bin/python')
subprocess.run([p,'-m','pip','install','-r','requirements-qwen.txt','-c','requirements-qwen.lock.txt'],check=True)
env=dict(os.environ)
for k,val in {'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','TOKENIZERS_PARALLELISM':'false'}.items():env.setdefault(k,val)
subprocess.run([p,'-m','training.qwen_curriculum','--output','out/training','--run'],env=env,check=True)
"""
        (stage / "bootstrap.py").write_text(bootstrap, encoding="utf-8")
        files = [p for p in stage.rglob("*") if p.is_file()]
        size = sum(p.stat().st_size for p in files)
        if size >= 1_900_000_000:
            raise ValueError(
                "bundle too large for 2048 MB naru limit; lower data budgets"
            )
        report = {
            "status": "prepared",
            "training_started": False,
            "bytes": size,
            "files": len(files),
            "excludes": [
                "raw collection",
                "model weights",
                "credentials",
                "virtual environments",
            ],
            "submit_command": f"naru-job submit --json --dir {output} --gpu large --time 120 --out out --name qwen35-curriculum -- python bootstrap.py",
        }
        write_json(stage / "job.json", report)
        stage.replace(output)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
