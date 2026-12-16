"""Read-only audit of success-only SFT inputs and the resulting grounded checkpoint."""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
from pathlib import Path

from training import ROOT
from training.graph_workflow import dump
from training.success_dataset import native_success
from training.success_demonstrations import GOALS


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def validate_dataset(root):
    manifest = json.loads((root / "manifest.json").read_text())
    if manifest["status"] != "ready":
        raise ValueError("dataset not ready")
    for name, expected in manifest["files_sha256"].items():
        path = (root / name).resolve()
        if not path.is_relative_to(root.resolve()) or sha(path) != expected:
            raise ValueError("dataset file path/digest invalid " + name)
    splits = {
        s: [json.loads(l) for l in (root / (s + ".jsonl")).read_text().splitlines()]
        for s in ["train", "validation"]
    }
    expected = set(GOALS)
    seen_images = {}
    seen_seeds = {}
    checked_points = collections.Counter()
    for split, items in splits.items():
        if (
            len(items) != manifest["counts"][split]
            or {r["game"] for r in items} != expected
        ):
            raise ValueError("dataset coverage mismatch")
        if {r["role"] for r in items} != {
            "main",
            "perceive",
            "coach",
            "critic",
            "skill",
        }:
            raise ValueError("missing graph node role")
        seen_images[split] = {im for r in items for im in r["images"]}
        seen_seeds[split] = {r["source"]["seed"] for r in items}
        for row in items:
            if (
                row["split"] != split
                or not row["verification"]["native_event_verified"]
            ):
                raise ValueError("unverified row")
            if row["source"]["seed"] in [994001, 994002, 995001, 995002]:
                raise ValueError("evaluation seed leaked")
            op = row["target"]["op"]
            if (row["role"] == "main" and op not in {"act", "call"}) or (
                row["role"] != "main" and op != "return"
            ):
                raise ValueError("invalid role operation")
            if row["game"] == "cavebots":
                raise ValueError("official holdout leaked")
            text = json.dumps(row["messages"])
            if any(
                marker in text
                for marker in [
                    "__ggaTeacher",
                    "__ggaManager",
                    "native_final",
                    "teacher_only_assets",
                ]
            ):
                raise ValueError("private teacher state in student input")
            if len(row["images"]) != 1:
                raise ValueError("one public screenshot expected")
            from PIL import Image

            with Image.open(root / row["images"][0]) as image:
                w, h = image.size
            for point in row["points"]:
                params = row["target"]
                for part in point["path"]:
                    params = params[part]
                if [params[key] for key in point["keys"]] != point["xy"]:
                    raise ValueError("pointer label/action mismatch")
                x, y = point["xy"]
                if not 0 <= x < w or not 0 <= y < h:
                    raise ValueError("pointer outside image")
                box = point["box"]
                if box is not None and not (
                    box[0] <= x <= box[2] and box[1] <= y <= box[3]
                ):
                    raise ValueError("teacher point misses declared target")
                checked_points[split] += 1
    if (
        seen_images["train"] & seen_images["validation"]
        or seen_seeds["train"] & seen_seeds["validation"]
    ):
        raise ValueError("train/validation leakage")
    for episode in manifest["episodes"]:
        if not episode["success"] or not native_success(
            episode["game"], episode["native_final"]
        ):
            raise ValueError("failed native episode in dataset")
    return {
        "counts": manifest["counts"],
        "roles": manifest["roles"],
        "episodes": len(manifest["episodes"]),
        "failed_attempts_excluded": len(manifest["failed_attempts"]),
        "points": dict(checked_points),
        "image_overlap": 0,
        "seed_overlap": 0,
        "native_success_checked": True,
        "manifest_sha256": sha(root / "manifest.json"),
    }


def validate_checkpoint(path):
    import torch
    from safetensors.torch import load_file

    from training.point_head import PointHead, state_digest

    policy = json.loads((path / "policy.json").read_text())
    head = json.loads((path / "point_head.json").read_text())
    if head["trunk_sha256"] != policy["trainable_sha256"] or not head["trained"]:
        raise ValueError("unbound or untrained head")
    if head["file_sha256"] != sha(path / "point_head.safetensors"):
        raise ValueError("head file pin changed")
    model = PointHead(head["hidden_size"], head["width"])
    model.load_state_dict(load_file(path / "point_head.safetensors"))
    if state_digest(model) != head["head_sha256"]:
        raise ValueError("head tensor digest changed")
    del model

    def finite(value):
        if isinstance(value, torch.Tensor):
            return bool(torch.isfinite(value).all())
        if isinstance(value, dict):
            return all(finite(v) for v in value.values())
        if isinstance(value, (list, tuple)):
            return all(finite(v) for v in value)
        return True

    adapter = load_file(path / "adapter/adapter_model.safetensors")
    if not finite(adapter):
        raise ValueError("nonfinite language adapter")
    learner = torch.load(path / "learner.pt", map_location="cpu", weights_only=True)
    optimizer = torch.load(
        path / "point_optimizer.pt", map_location="cpu", weights_only=True
    )
    steps = sorted({int(s["step"]) for s in optimizer["state"].values()})
    language_steps = sorted(
        {int(s["step"]) for s in learner["optimizer"]["state"].values()}
    )
    expected_ce = policy["extra"]["ce_steps"]
    if language_steps != [expected_ce]:
        raise ValueError("language Adam does not match completed SFT steps")
    if not finite(learner) or not finite(optimizer) or steps != [head["updates"]]:
        raise ValueError("optimizer not finite or does not match selected head weights")
    return {
        "policy_version": policy["policy_version"],
        "trunk_sha256": policy["trainable_sha256"],
        "head_sha256": head["head_sha256"],
        "head_step": head["updates"],
        "optimizer_steps": steps,
        "language_optimizer_steps": language_steps,
        "language_adapter_finite": True,
        "learner_finite": True,
        "head_trunk_binding_valid": True,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--data", type=Path, default=ROOT / ".tools/general-success-curated-v1"
    )
    ap.add_argument("--checkpoint", type=Path)
    ap.add_argument(
        "--out",
        type=Path,
        default=ROOT / ".tools/general-success-sft-v1/data-verification.json",
    )
    a = ap.parse_args()
    result = {"status": "verified", "dataset": validate_dataset(a.data)}
    if a.checkpoint:
        result["checkpoint"] = validate_checkpoint(a.checkpoint)
    dump(a.out, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
