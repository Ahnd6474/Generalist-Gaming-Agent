"""Validate portable, execution-verified node data and prepare a new SFT stage."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from gga.protocol import validate

from .graph_workflow import dump

ROLES = ("perceive", "plan", "review", "action")
PRIVATE_KEYS = {
    "reading",
    "reading_before",
    "reading_after",
    "reward",
    "normalized_score",
    "next_observation",
    "teacher_board",
    "ground_truth",
}


def forbidden(value):
    if isinstance(value, dict):
        return bool(PRIVATE_KEYS.intersection(value)) or any(
            forbidden(v) for v in value.values()
        )
    if isinstance(value, list):
        return any(forbidden(v) for v in value)
    return False


def observable_review(value):
    """Remove a past-failure assertion absent from this node's public inputs."""
    if not isinstance(value, dict):
        return value
    summary = value.get("summary", "")
    marker = "The proposed key is legal on the current visible board."
    if (
        isinstance(summary, str)
        and summary.startswith("Previous observation/action issue:")
        and marker in summary
    ):
        value = {**value, "summary": summary[summary.index(marker) :]}
    return value


def normalize_node_messages(messages, role):
    messages = json.loads(json.dumps(messages))
    lines = messages[1]["content"].split("\n")
    for i, line in enumerate(lines):
        try:
            value = json.loads(line)
        except ValueError:
            continue
        if isinstance(value, dict) and isinstance(value.get("upstream"), dict):
            value["upstream"] = {
                k: observable_review(v) for k, v in value["upstream"].items()
            }
            lines[i] = json.dumps(value, ensure_ascii=False)
    messages[1]["content"] = "\n".join(lines)
    if role == "review":
        messages[-1]["content"] = json.dumps(
            observable_review(json.loads(messages[-1]["content"])), ensure_ascii=False
        )
    return messages


def prepare(data, output):
    data = Path(data).resolve()
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError("use a new prepared-data version")
    provenance = {}
    for line in (data / "provenance.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row.get("split") != "train" or row.get("verified") is not True:
            raise ValueError("only executed, verified train targets are allowed")
        provenance.setdefault(row["id"], []).append(row)
    checked = []
    counts = Counter()
    seen = set()
    unique_images = set()
    for role in ROLES:
        path = data / f"{role}.jsonl"
        if not path.exists():
            raise ValueError("missing node role: " + role)
        for line in path.read_text().splitlines():
            row = json.loads(line)
            rid = row["id"]
            if rid in seen:
                continue
            meta = provenance.get(rid)
            if not meta or any(m["role"] != role for m in meta):
                raise ValueError("missing/mismatched provenance")
            original = {k: row[k] for k in ["messages", "images"]}
            if (
                hashlib.sha256(
                    json.dumps(original, sort_keys=True).encode()
                ).hexdigest()
                != rid
            ):
                raise ValueError("node row checksum mismatch")
            messages = normalize_node_messages(row["messages"], role)
            if [m["role"] for m in messages] != ["system", "user", "assistant"]:
                raise ValueError("expected a single node invocation")
            target = json.loads(messages[-1]["content"])
            context_text = messages[1]["content"].split("\n", 1)[0]
            context = json.loads(context_text)
            if forbidden(context):
                raise ValueError("privileged feedback leaked into model input")
            for part in messages[1]["content"].split("\n"):
                try:
                    obj = json.loads(part)
                except (ValueError, TypeError):
                    continue
                if forbidden(obj):
                    raise ValueError("privileged node input")
            if role == "action":
                validate(
                    target["tool"],
                    target["params"],
                    context["game"]["width"],
                    context["game"]["height"],
                )
            elif (
                not isinstance(target.get("summary"), str)
                or not target["summary"].strip()
                or not 0 <= target.get("uncertainty", -1) <= 1
            ):
                raise ValueError("invalid helper target")
            images = []
            if sum(m["content"].count("<image>") for m in messages) != len(
                row["images"]
            ):
                raise ValueError("image/token mismatch")
            for relative in row["images"]:
                image = (data / relative).resolve()
                if not image.is_relative_to(data):
                    raise ValueError("image escapes dataset")
                digest = hashlib.sha256(image.read_bytes()).hexdigest()
                if image.stem != digest or digest != meta[0]["observation_sha256"]:
                    raise ValueError("image/provenance checksum mismatch")
                images.append(str(image))
                unique_images.add(digest)
            seen.add(rid)
            counts[role] += 1
            checked.append((role, {"messages": messages, "images": images}, meta[0]))
    if any(counts[r] == 0 for r in ROLES):
        raise ValueError("empty node role")
    from .graph_node_augment import negative_plans

    derived = negative_plans(checked)
    checked.extend(derived)
    for role, _, _ in derived:
        counts[role] += 1
    output.mkdir(parents=True)
    file_hashes = {}
    for role in [*ROLES, "train"]:
        rows = [v for k, v, _ in checked if role == "train" or k == role]
        p = output / (role + ".jsonl")
        p.write_text("".join(json.dumps(v, ensure_ascii=False) + "\n" for v in rows))
        file_hashes[p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
    derived_path = output / "derived-provenance.jsonl"
    derived_path.write_text(
        "".join(json.dumps(meta, ensure_ascii=False) + "\n" for _, _, meta in derived)
    )
    file_hashes[derived_path.name] = hashlib.sha256(
        derived_path.read_bytes()
    ).hexdigest()
    corrections = [
        (row, meta)
        for role, row, meta in checked
        if role == "action"
        and meta.get("route") == "direct"
        and meta.get("previous_failure")
        and meta.get("annotation_type") != "synthetic_invalid_plan"
    ]
    correction_file = output / "corrections.train.jsonl"
    correction_file.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row, _ in corrections)
    )
    file_hashes[correction_file.name] = hashlib.sha256(
        correction_file.read_bytes()
    ).hexdigest()
    correction_meta = output / "corrections.provenance.jsonl"
    correction_meta.write_text(
        "".join(json.dumps(meta, ensure_ascii=False) + "\n" for _, meta in corrections)
    )
    file_hashes[correction_meta.name] = hashlib.sha256(
        correction_meta.read_bytes()
    ).hexdigest()
    manifest = {
        "format": "gga-graph-nodes-v1",
        "normalization": "causal-review-v2",
        "synthetic_negative_plan_rows": len(derived),
        "verified_failure_correction_rows": len(corrections),
        "corrections_subset_of_train": True,
        "status": "ready",
        "train": str(output / "train.jsonl"),
        "rows": sum(counts.values()),
        "rows_by_role": dict(counts),
        "unique_observations": len(unique_images),
        "splits": ["train"],
        "games": sorted({m["game"] for _, _, m in checked}),
        "families": sorted({m["family"] for _, _, m in checked}),
        "teacher": "weak visible-DOM heuristic, browser-verified transitions",
        "source_provenance_sha256": hashlib.sha256(
            (data / "provenance.jsonl").read_bytes()
        ).hexdigest(),
        "files_sha256": file_hashes,
        "limits": [
            "No optimality or calibrated uncertainty claim.",
            "One external game pilot; validation requires independently held-out games.",
            "No public sample/evaluation failures were used as train targets.",
        ],
    }
    dump(output / "manifest.json", manifest)
    return manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    print(json.dumps(prepare(a.data, a.output), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
