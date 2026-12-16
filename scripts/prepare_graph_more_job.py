"""Build a portable additional-SFT bundle using the existing runtime, no Torch copy."""

import hashlib
import json
import shutil
from pathlib import Path

R = Path("/home/kasm-user/Generalist-Gaming-Agent")
OUT = R / ".tools/graph-more-job-v2"
PARENT = R / "runs/graph-node-sft-v1/sft/v0-20261210-094038/checkpoint-69"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    OUT.mkdir(parents=True)
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc", ".git")
    for name in ["training", "submission", "config", "generalist-gaming-agent"]:
        shutil.copytree(R / name, OUT / name, ignore=ignore)
    for name in [
        ".tools/playwright",
        ".tools/perf-kernels",
        ".tools/perf-build/ziglang",
        "data/games/external_2048_v2",
    ]:
        shutil.copytree(R / name, OUT / name, ignore=ignore)
    shutil.copy2(R / "scripts/graph_eval_cc.py", OUT / ".tools/perf-cc")
    (OUT / ".tools/perf-cc").chmod(0o755)
    vendor = R / ".tools/qwen-env/lib/python3.12/site-packages"
    if any(
        (vendor / name).exists()
        for name in ["torch", "torchvision", "torchaudio", "nvidia"]
    ):
        raise ValueError("do not copy/reinstall prepared Torch/CUDA")
    shutil.copytree(vendor, OUT / "vendor", ignore=ignore)
    (OUT / "wheels").mkdir()
    wheel = next((R / ".tools/graph-final-job-v1/wheels").glob("bitsandbytes-*.whl"))
    shutil.copy2(wheel, OUT / "wheels" / wheel.name)
    (OUT / "model/adapter").mkdir(parents=True)
    for name in ["adapter_model.safetensors", "adapter_config.json"]:
        shutil.copy2(PARENT / name, OUT / "model/adapter" / name)
    assert (
        sha(OUT / "model/adapter/adapter_model.safetensors")
        == "bb7b396d7769366ef15bf71ae711f07addea95277fb8184986075971ba09e196"
    )
    shutil.copy2(
        R / "runs/graph-node-sft-v1/evaluation-v2/router-adapted.json",
        OUT / "model/router.json",
    )
    data = OUT / "data"
    data.mkdir(exist_ok=True)

    def relocate(rows, target):
        result = []
        for row in rows:
            row = json.loads(json.dumps(row))
            for i, name in enumerate(row.get("images", [])):
                source = Path(name)
                digest = sha(source)
                dest = OUT / "data/images" / (digest + source.suffix.lower())
                dest.parent.mkdir(exist_ok=True)
                if not dest.exists():
                    shutil.copy2(source, dest)
                row["images"][i] = str(dest)
            result.append(row)
        target.parent.mkdir(exist_ok=True)
        target.write_text(
            "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in result)
        )
        return result

    source = R / "data/graph_curriculum/v2/mixed"
    m = json.loads((source / "manifest.json").read_text())
    for name, digest in m["files_sha256"].items():
        assert sha(source / name) == digest
    train = relocate(
        [json.loads(l) for l in (source / "train.jsonl").read_text().splitlines()],
        OUT / "data/mixed/train.jsonl",
    )
    shutil.copy2(source / "provenance.jsonl", OUT / "data/mixed/provenance.jsonl")
    m["rebased_from"] = {
        "path": str(source),
        "manifest_sha256": sha(source / "manifest.json"),
    }
    m["files_sha256"]["train.jsonl"] = sha(OUT / "data/mixed/train.jsonl")
    (OUT / "data/mixed/manifest.json").write_text(json.dumps(m, indent=2))
    validation = R / "data/qwen_sft/budget-v2/validation.jsonl"
    relocate(
        [json.loads(l) for l in validation.read_text().splitlines()],
        OUT / "data/validation.jsonl",
    )
    longest = sorted(
        train,
        key=lambda row: sum(len(x["content"]) for x in row["messages"]),
        reverse=True,
    )[:4]
    (OUT / "data/probe.jsonl").write_text(
        "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in longest)
    )
    proof = {
        "parent_checkpoint": str(PARENT),
        "parent_adapter_sha256": sha(PARENT / "adapter_model.safetensors"),
        "base_revision": "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
        "validation_source_sha256": sha(validation),
        "files_sha256": {},
    }
    paths = [
        *(OUT / "data").rglob("*"),
        *(OUT / "model").rglob("*"),
        OUT / "training/graph_more_plugin.py",
        OUT / "training/graph_more_sft.py",
        OUT / "training/graph_sft_reevaluate.py",
    ]
    for p in paths:
        if p.is_file():
            proof["files_sha256"][str(p.relative_to(OUT))] = sha(p)
    (OUT / "input-manifest.json").write_text(json.dumps(proof, indent=2))
    shutil.copy2(R / "scripts/graph_more_bootstrap.py", OUT / "bootstrap.py")
    total = sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file())
    if total > 1_950_000_000:
        raise ValueError("bundle exceeds conservative transfer limit")
    result = {
        "bundle": str(OUT),
        "bytes": total,
        "train_rows": len(train),
        "vendor": "existing qwen-env site-packages, excluding caches; prepared Torch not copied",
        "parent_adapter_sha256": proof["parent_adapter_sha256"],
        "main_training_unmodified": True,
    }
    (OUT / "bundle.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
