"""Export verified, fully rendered multimodal SFT requests for a Kaggle Dataset.

No model download, training, or Kaggle upload. Local prompts are reconstructed
exactly once using the same request_for function as the school SFT.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import shutil
import zipfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def export_requests(source, out):
    import training  # noqa: F401 -- Registers the project's official harness path.
    from training.local_delta_warmup import request_for, verify

    source = Path(source).resolve()
    source, manifest = verify({"data": str(source)})
    rows = [
        json.loads(s)
        for s in (source / "train.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    if len(rows) != manifest["selected_rows"]:
        raise ValueError("source row count differs")
    if out.exists():
        raise FileExistsError("choose a new export directory: " + str(out))
    (out / "data/images").mkdir(parents=True)
    converted = []
    for row in rows:
        if row["split"] != "train" or not row["verification"].get(
            "native_event_verified"
        ):
            raise ValueError("unverified or non-training row")
        req = request_for(source, row)
        messages = []
        for m in req["messages"]:
            content = m["content"]
            if isinstance(content, list):
                parts = []
                for item in content:
                    if item["type"] == "image_url":
                        url = item["image_url"]["url"]
                        if not url.startswith("data:image/"):
                            raise ValueError(
                                "only inline verified images may be exported"
                            )
                        raw = base64.b64decode(url.split(",", 1)[1], validate=True)
                        name = "images/" + hashlib.sha256(raw).hexdigest() + ".image"
                        (out / "data" / name).write_bytes(raw)
                        parts.append({"type": "image", "path": name})
                    elif item["type"] == "text":
                        parts.append(item)
                    else:
                        raise ValueError("unsupported request component")
                content = parts
            messages.append({"role": m["role"], "content": content})
        converted.append(
            {
                "id": row["id"],
                "game": row["game"],
                "role": row["role"],
                "kind": row["kind"],
                "split": "train",
                "seed": row["source"]["seed"],
                "messages": messages,
                "target": row["target"],
                "native_event_verified": True,
            }
        )
    train = out / "data/train.jsonl"
    train.write_text(
        "".join(
            json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n"
            for r in converted
        ),
        encoding="utf-8",
    )
    files = {
        p.relative_to(out / "data").as_posix(): digest(p)
        for p in sorted((out / "data").rglob("*"))
        if p.is_file()
    }
    result = {
        "schema": "gga-rendered-sft-v1",
        "rows": len(converted),
        "games": dict(Counter(r["game"] for r in converted)),
        "roles": dict(Counter(r["role"] for r in converted)),
        "seeds": sorted({r["seed"] for r in converted}),
        "source_manifest_sha256": digest(source / "manifest.json"),
        "request_builder": "training.local_delta_warmup.request_for",
        "files_sha256": files,
    }
    (out / "data/manifest.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=ROOT / ".tools/tower-hold-v2/data")
    ap.add_argument("--out", type=Path, default=ROOT / ".tools/kaggle-sft-v1/bundle")
    args = ap.parse_args()
    out = args.out.resolve()
    if not out.is_relative_to(ROOT):
        raise ValueError("build bundles under the project root")
    manifest = export_requests(args.data, out)
    names = [
        "kaggle/train_sft.py",
        "kaggle/requirements.txt",
        "kaggle/tower_sft_a6000.ipynb",
        "config/kaggle_tower_sft.json",
        "docs/kaggle_sft.md",
    ]
    for name in names:
        p = out / name
        p.parent.mkdir(parents=True, exist_ok=True)
        source = ROOT / name
        if not source.exists():
            source = ROOT / "archive/2026-12-22" / name
        shutil.copyfile(source, p)
    pins = {
        p.relative_to(out).as_posix(): digest(p)
        for p in sorted(out.rglob("*"))
        if p.is_file()
    }
    (out / "bundle-manifest.json").write_text(
        json.dumps(pins, indent=2) + "\n", encoding="utf-8"
    )
    archive = out.parent / (out.name + ".zip")
    if archive.exists():
        raise FileExistsError(archive)
    with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.rglob("*")):
            if p.is_file():
                z.write(p, p.relative_to(out).as_posix())
    print(
        json.dumps(
            {
                "bundle": str(out),
                "archive": str(archive),
                "bytes": archive.stat().st_size,
                "rows": manifest["rows"],
                "games": manifest["games"],
                "model_weights_included": False,
                "policy71_included": False,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
