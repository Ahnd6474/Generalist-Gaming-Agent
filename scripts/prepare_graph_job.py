"""Build an isolated naru bundle without copying raw datasets or installing Torch."""

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from training.register_graph_games import GAME_ID, prepare
from training.registry import get_game


def build(adapter, output, wheelhouse):
    adapter, output, wheelhouse = (
        Path(p).resolve() for p in (adapter, output, wheelhouse)
    )
    if output.exists():
        raise FileExistsError("use a new job-bundle directory")
    if not output.is_relative_to(ROOT / ".tools"):
        raise ValueError("job bundles belong under .tools")
    if not wheelhouse.is_dir() or not list(wheelhouse.glob("*.whl")):
        raise ValueError("missing wheelhouse")
    prepare()
    if get_game(GAME_ID).split != "train":
        raise ValueError("training game split mismatch")
    names = ["adapter_model.safetensors", "adapter_config.json"]
    if not all((adapter / n).is_file() for n in names):
        raise ValueError("incomplete adapter")
    output.mkdir(parents=True)
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc", ".git")
    for name in ["training", "submission", "config", "generalist-gaming-agent"]:
        shutil.copytree(ROOT / name, output / name, ignore=ignore)
    shutil.copytree(
        ROOT / ".tools/playwright", output / ".tools/playwright", ignore=ignore
    )
    shutil.copytree(ROOT / "data/games" / GAME_ID, output / "data/games" / GAME_ID)
    shutil.copytree(wheelhouse, output / "wheels")
    if any(
        p.name.startswith(("torch-", "torchvision-", "torchaudio-", "nvidia_"))
        for p in (output / "wheels").glob("*.whl")
    ):
        raise ValueError("do not reinstall Torch/CUDA")
    if (ROOT / ".tools/perf-kernels").is_dir():
        shutil.copytree(
            ROOT / ".tools/perf-kernels", output / ".tools/perf-kernels", ignore=ignore
        )
        shutil.copytree(
            ROOT / ".tools/perf-build/ziglang",
            output / ".tools/perf-build/ziglang",
            ignore=ignore,
        )
        compiler = output / ".tools/perf-cc"
        shutil.copy2(ROOT / "scripts/graph_eval_cc.py", compiler)
        compiler.chmod(0o755)
    ad = output / "model/adapter"
    ad.mkdir(parents=True)
    for n in names:
        shutil.copy2(adapter / n, ad / n)
    proof = {
        "parent_checkpoint": str(adapter),
        "base_revision": "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
        "files": {n: hashlib.sha256((ad / n).read_bytes()).hexdigest() for n in names},
        "code_sha256": {},
        "wheels_sha256": {},
        "fast_kernels": (output / ".tools/perf-kernels").exists(),
    }
    for p in [
        *(ROOT / "training").glob("graph*.py"),
        ROOT / "training/hf_game_backend.py",
    ]:
        proof["code_sha256"][str(p.relative_to(ROOT))] = hashlib.sha256(
            p.read_bytes()
        ).hexdigest()
    for p in (output / "wheels").glob("*.whl"):
        proof["wheels_sha256"][p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
    (output / "model/proof.json").write_text(json.dumps(proof, indent=2))
    shutil.copy2(ROOT / "scripts/graph_job_bootstrap.py", output / "bootstrap.py")
    total = sum(p.stat().st_size for p in output.rglob("*") if p.is_file())
    if total > 2 * 1024**3:
        raise ValueError("job bundle exceeds naru transfer limit")
    return {"bundle": str(output), "bytes": total, "proof": proof}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--adapter", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--wheelhouse", type=Path, required=True)
    a = p.parse_args()
    print(json.dumps(build(a.adapter, a.output, a.wheelhouse), indent=2))


if __name__ == "__main__":
    main()
