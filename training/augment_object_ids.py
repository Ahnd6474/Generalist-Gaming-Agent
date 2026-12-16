"""Add main-agent ID/order variants of validated public card continuations."""

from __future__ import annotations

import argparse
import collections
import copy
import hashlib
import json
import random
from pathlib import Path


def frame(row):
    for mi, message in enumerate(row["messages"]):
        if message["role"] != "user":
            continue
        for li, line in enumerate(message["content"].splitlines()):
            try:
                value = json.loads(line)
            except ValueError:
                continue
            if not isinstance(value, dict) or "active_agent" not in value:
                continue
            for result in reversed(value.get("returned_results", [])):
                if result.get("tool") == "vision" and "objects" in result.get(
                    "result", {}
                ):
                    return mi, li, value, result["result"]["objects"]
    raise ValueError("no vision frame")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--archive", type=Path, required=True)
    args = ap.parse_args()
    root = args.data
    manifest = json.loads((root / "manifest.json").read_text())
    if manifest.get("main_id_augmentation"):
        raise ValueError("already augmented")
    archive = args.archive
    archive.mkdir(parents=True, exist_ok=False)
    (archive / "manifest.json").write_text(json.dumps(manifest, indent=2))
    counts = {}
    for split in ["train", "validation"]:
        path = root / (split + ".jsonl")
        original = path.read_text()
        (archive / path.name).write_text(original)
        rows = [json.loads(x) for x in original.splitlines()]
        extra = []
        for row in rows:
            if (
                row["role"] != "main"
                or row["kind"] != "read_resume"
                or row["game"] != "general_memory_v1"
                or row["target"].get("name") != "object_action"
            ):
                continue
            for number in range(4):
                value = copy.deepcopy(row)
                mi, li, active, objects = frame(value)
                expected = row["target"]["args"]["object_id"]
                mapping = {
                    o["id"]: "v_"
                    + hashlib.sha256(
                        (row["id"] + ":main:" + str(number) + o["id"]).encode()
                    ).hexdigest()[:8]
                    for o in objects
                }
                for obj in objects:
                    obj["id"] = mapping[obj["id"]]
                target = next(o for o in objects if o["id"] == mapping[expected])
                objects.remove(target)
                random.Random(row["id"] + str(number)).shuffle(objects)
                position = [0, len(objects) // 3, 2 * len(objects) // 3, len(objects)][
                    number
                ]
                objects.insert(position, target)
                lines = value["messages"][mi]["content"].splitlines()
                lines[li] = json.dumps(active)
                value["messages"][mi]["content"] = "\n".join(lines)
                value["target"]["args"]["object_id"] = mapping[expected]
                value["kind"] = "object_select"
                value["selection"] = {
                    "goal": "expert",
                    "expected_id": mapping[expected],
                    "target_position": position,
                    "first_id": objects[0]["id"],
                    "selectable_ids": [
                        o["id"]
                        for o in objects
                        if o["kind"] == "card" and o.get("selectable")
                    ],
                }
                value["verification"]["main_id_order_augmentation"] = True
                value["id"] = hashlib.sha256(
                    json.dumps(value, sort_keys=True).encode()
                ).hexdigest()
                extra.append(value)
        allrows = rows + extra
        # Exclude any conflicting exact requests instead of training both labels.
        groups = collections.defaultdict(set)
        for r in allrows:
            groups[
                json.dumps(r["messages"], sort_keys=True) + json.dumps(r["images"])
            ].add(json.dumps(r["target"], sort_keys=True))
        bad = {k for k, v in groups.items() if len(v) > 1}
        allrows = [
            r
            for r in allrows
            if json.dumps(r["messages"], sort_keys=True) + json.dumps(r["images"])
            not in bad
        ]
        allrows.sort(key=lambda r: r["id"])
        path.write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in allrows)
        )
        counts[split] = {
            "added_main_id_variants": len(extra),
            "conflicting_requests_excluded": len(bad),
            "retained": len(allrows),
        }
        manifest["counts"][split] = len(allrows)
        for kind, n in collections.Counter(r["kind"] for r in allrows).items():
            manifest["kinds"][str((split, kind))] = n
    manifest["main_id_augmentation"] = counts
    manifest["augmentation_source_sha256"] = hashlib.sha256(
        Path(__file__).read_bytes()
    ).hexdigest()
    manifest["files_sha256"] = {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(root.rglob("*"))
        if p.is_file() and p.name != "manifest.json"
    }
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(
        json.dumps(
            {
                "counts": manifest["counts"],
                "augmentation": counts,
                "kinds": manifest["kinds"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
