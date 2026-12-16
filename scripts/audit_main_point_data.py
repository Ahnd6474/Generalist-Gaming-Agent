"""Audit/curate main-action targets; use the existing graph-node-eval Python environment."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from transformers import AutoTokenizer

from scripts.eval_delegation_prompt import reconstruct
from training.point_head import at_path, pointer_slots, viewport


def audit(dataset, curate=False):
    dataset = dataset.resolve()
    if not dataset.is_relative_to(ROOT):
        raise ValueError("dataset must stay in this project")
    manifest_path = dataset / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    assert manifest["status"] == "ready"
    for name, digest in manifest["files_sha256"].items():
        path = (dataset / name).resolve()
        assert (
            path.is_relative_to(dataset)
            and hashlib.sha256(path.read_bytes()).hexdigest() == digest
        )
    train = [json.loads(x) for x in (dataset / "train.jsonl").read_text().splitlines()]
    val = [
        json.loads(x) for x in (dataset / "validation.jsonl").read_text().splitlines()
    ]
    unsupported = [
        p
        for x in train
        if x["kind"] == "native_start_after_return"
        for p in x["points"]
        if p["box"] is not None
    ]
    if curate and unsupported:
        import fcntl

        # Prevent metadata changes while a trainer owns the dataset.
        with (ROOT / "data/state/qwen_training.lock").open("a+") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            raw = dataset / "train.raw.jsonl"
            if not raw.exists():
                raw.write_bytes((dataset / "train.jsonl").read_bytes())
            for point in unsupported:
                point["box"] = None
            (dataset / "train.jsonl").write_text(
                "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in train)
            )
            manifest["curation"] = {
                "startup_unverified_boxes_removed": len(unsupported),
                "exact_verified_point_targets_retained": True,
                "raw_train": "train.raw.jsonl",
            }
            manifest["files_sha256"] = {
                str(p.relative_to(dataset)): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in dataset.rglob("*")
                if p.is_file() and p.name != "manifest.json"
            }
            manifest_path.write_text(
                json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
            )
    tokenizer = AutoTokenizer.from_pretrained(
        ROOT / ".tools/models/Qwen3.5-4B", local_files_only=True
    )
    max_tokens = 0
    post_returns = 0
    for values in [train, val]:
        for row in values:
            assert row["game"] != "cavebots"
            count = len(
                tokenizer.encode(
                    json.dumps(row["target"], separators=(",", ":")),
                    add_special_tokens=False,
                )
            )
            assert 1 <= count <= 96
            max_tokens = max(max_tokens, count)
            request = reconstruct(dataset, row)
            w, h = viewport(request)
            slots = pointer_slots(row["target"])
            assert len(slots) == len(row["points"])
            for label, slot in zip(row["points"], slots):
                params = at_path(row["target"], slot[0])
                assert label["xy"] == [params[slot[1]], params[slot[2]]]
                assert 0 <= label["xy"][0] < w and 0 <= label["xy"][1] < h
            for part in request["messages"][1]["content"]:
                if part.get("type") != "text":
                    continue
                try:
                    context = json.loads(part["text"])
                except ValueError:
                    continue
                if context.get("active_agent") == "main" and context.get(
                    "returned_results"
                ):
                    post_returns += 1
    train_images = {n for row in train for n in row["images"]}
    val_images = {n for row in val for n in row["images"]}
    assert not train_images & val_images
    return {
        "status": "verified",
        "train": len(train),
        "validation": len(val),
        "max_target_tokens": max_tokens,
        "post_return_contexts": post_returns,
        "train_validation_image_overlap": 0,
        "Cavebots_labels": 0,
        "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=ROOT / ".tools/main-action-data-v4")
    ap.add_argument("--curate", action="store_true")
    args = ap.parse_args()
    print(json.dumps(audit(args.data, args.curate), ensure_ascii=False, indent=2))
