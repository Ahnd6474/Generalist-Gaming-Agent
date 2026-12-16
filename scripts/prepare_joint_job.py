"""Prepare an official-only joint-RL bundle; never submits or changes main training."""

import argparse
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def prepare(destination, runtime_source):
    destination = Path(destination).resolve()
    runtime_source = Path(runtime_source).resolve()
    if destination.exists():
        raise FileExistsError(destination)
    if not destination.is_relative_to(ROOT / ".tools"):
        raise ValueError("build bundles belong under .tools")
    destination.mkdir(parents=True)
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc", ".git", "node_modules")
    for name in ["training", "submission", "generalist-gaming-agent"]:
        shutil.copytree(ROOT / name, destination / name, ignore=ignore)
    (destination / "config").mkdir()
    for name in ["joint_official_rl.json", "joint_official_smoke.json"]:
        shutil.copy2(ROOT / "config" / name, destination / "config" / name)
    for name in ["vendor", "wheels", ".tools"]:
        shutil.copytree(runtime_source / name, destination / name, ignore=ignore)
    shutil.copy2(ROOT / "scripts/joint_job_bootstrap.py", destination / "bootstrap.py")
    manifest = {
        "source_root": str(ROOT),
        "official_assets_only": True,
        "external_datasets_included": False,
        "initial_adapter": "fresh Qwen base LoRA",
        "base_revision": "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
        "delivery": "submit with explicit --to-session 7e5eb360",
    }
    (destination / "bundle.json").write_text(json.dumps(manifest, indent=2))
    return destination


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--destination", type=Path, default=ROOT / ".tools/joint-agent-job-v1"
    )
    p.add_argument(
        "--runtime-source", type=Path, default=ROOT / ".tools/graph-more-job-v2"
    )
    args = p.parse_args()
    print(prepare(args.destination, args.runtime_source))
