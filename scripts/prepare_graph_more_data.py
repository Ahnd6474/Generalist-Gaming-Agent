"""Prepare immutable graph + conflict-filtered GUI replay for additional SFT."""

import collections
import hashlib
import json
import random
import shutil
from pathlib import Path

R = Path("/home/kasm-user/Generalist-Gaming-Agent")
OUT = R / "data/graph_curriculum/v2/mixed"


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    if OUT.exists() and any(OUT.iterdir()):
        raise FileExistsError(OUT)
    graph = R / "data/graph_curriculum/v1/prepared"
    gm = json.loads((graph / "manifest.json").read_text())
    for name, digest in gm["files_sha256"].items():
        assert sha(graph / name) == digest, name
    gui = R / "data/qwen_sft/miniwob-v1"
    m = json.loads((gui / "manifest.json").read_text())
    for name in ["train.jsonl", "train.provenance.jsonl"]:
        assert sha(gui / name) == m["files"][name], name
    groups = {}
    for index, (a, b) in enumerate(
        zip(
            (gui / "train.jsonl").open(),
            (gui / "train.provenance.jsonl").open(),
            strict=True,
        )
    ):
        row, prov = json.loads(a), json.loads(b)
        assert prov["derived_split"] == "train"
        key = hashlib.sha256(
            json.dumps(
                {"messages": row["messages"][:-1], "image": prov["image_sha256"]},
                sort_keys=True,
            ).encode()
        ).hexdigest()
        target = json.dumps(json.loads(row["messages"][-1]["content"]), sort_keys=True)
        item = groups.setdefault(
            key, {"row": row, "prov": prov, "index": index, "targets": set()}
        )
        item["targets"].add(target)
    pools = collections.defaultdict(list)
    for item in groups.values():
        if len(item["targets"]) == 1:
            pools[item["prov"]["task_family"]].append(item)
    rng = random.Random(20261210)
    for pool in pools.values():
        rng.shuffle(pool)
    chosen, images = [], set()
    while len(chosen) < 552:
        before = len(chosen)
        for family in sorted(pools):
            while pools[family]:
                item = pools[family].pop()
                image = item["prov"]["image_sha256"]
                if image in images:
                    continue
                chosen.append(item)
                images.add(image)
                break
            if len(chosen) == 552:
                break
        if len(chosen) == before:
            raise ValueError("not enough unique conflict-free GUI images")
    heldout = set()
    for line in (
        (R / "data/qwen_sft/budget-v2/validation.jsonl").read_text().splitlines()
    ):
        for image in json.loads(line).get("images", []):
            heldout.add(sha(Path(image)))
    OUT.mkdir(parents=True, exist_ok=True)
    rows, provenance, checked, seen = [], [], {}, set()

    def append(row, prov):
        row = json.loads(json.dumps(row))
        hashes = []
        for i, name in enumerate(row.get("images", [])):
            path = Path(name)
            digest = checked.setdefault(str(path), sha(path))
            if digest in heldout:
                raise ValueError("held-out image collision")
            dest = OUT / "images" / (digest + path.suffix.lower())
            dest.parent.mkdir(exist_ok=True)
            if not dest.exists():
                shutil.copy2(path, dest)
            row["images"][i] = str(dest)
            hashes.append(digest)
        key = hashlib.sha256(
            json.dumps(
                {"messages": row["messages"], "images": hashes}, sort_keys=True
            ).encode()
        ).hexdigest()
        if key in seen:
            raise ValueError("duplicate dialogue in mixture")
        seen.add(key)
        rows.append(row)
        provenance.append(
            prov
            | {"row": len(rows) - 1, "images_sha256": hashes, "dialogue_sha256": key}
        )

    gp = [
        json.loads(l)
        for l in (graph / "derived-provenance.jsonl").read_text().splitlines()
    ]
    source = [json.loads(l) for l in (graph / "train.jsonl").read_text().splitlines()]
    assert len(source) == 552 and len(gp) == 48
    original = len(source) - len(gp)
    for index, row in enumerate(source):
        prov = {
            "source_train_row": index,
            "manifest_sha256": sha(graph / "manifest.json"),
            "raw_provenance_sha256": sha(
                R / "data/graph_curriculum/v1/raw/provenance.jsonl"
            ),
        }
        if index >= original:
            prov["derived_annotation"] = gp[index - original]
        append(row, {"kind": "graph", "source_provenance": prov})
    for item in chosen:
        row = item["row"]
        target = json.loads(row["messages"][-1]["content"])
        params = target["params"]
        viewport = json.loads(row["messages"][1]["content"].split("\n", 1)[1])[
            "viewport"
        ]
        if target["tool"] in ["click", "move"]:
            assert 0 <= params["x"] < viewport["width"]
            assert 0 <= params["y"] < viewport["height"]
        append(
            row,
            {
                "kind": "gui_anchor",
                "source_row": item["index"],
                "source_provenance": item["prov"],
                "quality": "provider rollout, identical-input conflicting targets excluded; not independently success-verified",
            },
        )
    for name, records in [("train.jsonl", rows), ("provenance.jsonl", provenance)]:
        (OUT / name).write_text(
            "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in records)
        )
    manifest = {
        "format": "gga-graph-mixed-v2",
        "status": "ready",
        "rows": len(rows),
        "rows_by_kind": {"graph": 552, "gui_anchor": 552},
        "graph_source_manifest_sha256": sha(graph / "manifest.json"),
        "gui_source_manifest_sha256": sha(gui / "manifest.json"),
        "gui_inputs_considered": len(groups),
        "gui_conflicting_inputs_excluded": sum(
            len(x["targets"]) > 1 for x in groups.values()
        ),
        "gui_families": sorted({x["prov"]["task_family"] for x in chosen}),
        "gui_unique_images": len(images),
        "heldout_images_checked": len(heldout),
        "seed": 20261210,
        "files_sha256": {n: sha(OUT / n) for n in ["train.jsonl", "provenance.jsonl"]},
        "limits": [
            "No public game failures used as labels.",
            "GUI labels are provider rollouts; conflict filtering does not prove optimality.",
            "Graph targets retain the one-game weak-teacher pilot limitation.",
            "Additional epochs are replay, not newly collected demonstrations.",
        ],
    }
    (OUT / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2)
    )
    print(json.dumps(manifest, ensure_ascii=False))


if __name__ == "__main__":
    main()
