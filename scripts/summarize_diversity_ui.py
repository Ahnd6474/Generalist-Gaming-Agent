"""Summarize frozen data diversity and live UI audit evidence; no training."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def summarize(inventory, data, audit, candidates):
    inv = read(inventory)
    manifest = data / "manifest.json"
    if hashlib.sha256(manifest.read_bytes()).hexdigest() != inv["inputs"]["data_manifest_sha256"]:
        raise ValueError("Inventory refers to another dataset; regenerate the inventory first")
    games = {g["game_id"]: g for g in inv["registered_games"]}
    families, operations, tools = Counter(), Counter(), Counter()
    count = 0
    with (data / "train.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            target = row["target"]
            if isinstance(target, str):
                target = json.loads(target)
            families[games[row["game"]]["source_family"]] += 1
            operations[target["op"]] += 1
            if target["op"] == "tool":
                tools[target["name"]] += 1
            count += 1
    if count != read(manifest)["rows"]:
        raise ValueError("Manifest row count differs from train.jsonl")

    ui = read(audit)
    if not ui["complete"] or any("error" in layout for layout in ui["layouts"]):
        raise ValueError("UI audit incomplete or contains failed layouts")
    tests = [test for layout in ui["layouts"] if not layout["alternative_layout"]
             for test in layout["find_ui_tests"]]
    exact, exact_inside, withheld = 0, 0, 0
    for test in tests:
        choices = [c for c in test["candidates"]
                   if c.get("exact_text") and c.get("ocr_score", 0) >= .85]
        if len(choices) != 1:
            continue
        exact += 1
        x, y = choices[0]["center"]
        box = test["reference_box"]
        exact_inside += box[0] <= x <= box[2] and box[1] <= y <= box[3]
        withheld += test["status"] == "ambiguous" and not choices[0].get("bordered_region")
    return {
        "schema": "gga-diversity-ui-summary-v1",
        "input_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                         for p in [inventory, manifest, audit, candidates]},
        "inventory": inv["summary"],
        "training": {"rows": count, "source_rows": dict(families),
                     "arcade100_row_share": families["arcade100"] / count,
                     "operations": dict(operations), "tools": dict(tools)},
        "ui": {"games": ui["default_games"], "layouts": len(ui["layouts"]),
               "reference_queries": len(tests), "hits": ui["find_ui_hits"],
               "statuses": ui["statuses"], "unique_wrong_targets": ui["unique_wrong_targets"],
               "unique_exact_ocr_candidates": exact, "exact_ocr_centers_inside_button": exact_inside,
               "withheld_exact_without_border": withheld,
               "canvas_geometry": [{"game": layout["game"], "viewport": layout["layout"],
                                    "canvases": layout["ui"]["canvases"]}
                                   for layout in ui["layouts"] if "painter" in layout["game"]],
               "scope": "Small early-screen DOM text-button audit. OCR alternatives are offline diagnostics, not a deployed detector or model score."},
        "candidate_browser_checks": read(candidates),
        "neural_policy_evaluated": False,
        "production_runtime_changed": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, default=ROOT / ".tools/game-inventory-v2/inventory.json")
    parser.add_argument("--data", type=Path, default=ROOT / ".tools/genre-training-v1/data")
    parser.add_argument("--audit", type=Path, default=ROOT / ".tools/diversity-ui-audit-v2/ui-report.json")
    parser.add_argument("--candidates", type=Path, default=ROOT / ".tools/diversity-ui-audit-v2/candidate-play/report.json")
    parser.add_argument("--out", type=Path, default=ROOT / ".tools/diversity-ui-audit-v2/summary.json")
    args = parser.parse_args()
    result = summarize(args.inventory.resolve(), args.data.resolve(), args.audit.resolve(), args.candidates.resolve())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"rows": result["training"]["rows"], "ui_hits": result["ui"]["hits"],
                      "ui_queries": result["ui"]["reference_queries"], "output": str(args.out)}))


if __name__ == "__main__":
    main()
