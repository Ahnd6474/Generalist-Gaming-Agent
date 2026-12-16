"""Summarize measured local gameplay; never manufacture Kaggle scores or labels."""

import argparse
import json
import statistics
from collections import Counter
from pathlib import Path

from .graph_workflow import dump


def summarize(root):
    root = Path(root)
    report = json.loads((root / "report.json").read_text())
    groups = {}
    for ep in report["episodes"]:
        key = (ep["variant"], ep["game"])
        groups.setdefault(key, []).append(ep)
    table = []
    for (variant, game), episodes in groups.items():
        scores = [e["score"] for e in episodes if e.get("score") is not None]
        times = [
            e["latency_mean_s"] for e in episodes if e.get("latency_mean_s") is not None
        ]
        table.append(
            {
                "variant": variant,
                "game": game,
                "episodes": len(episodes),
                "started": sum(e.get("started", False) for e in episodes),
                "complete": sum(e.get("status") == "complete" for e in episodes),
                "raw_best": [e.get("raw_best") for e in episodes],
                "mean_local_normalized_score": statistics.mean(scores)
                if scores
                else None,
                "mean_episode_latency_s": statistics.mean(times) if times else None,
            }
        )
    errors = Counter()
    rows = 0
    for p in root.glob("*/transitions.jsonl"):
        for line in p.read_text().splitlines():
            row = json.loads(line)
            rows += 1
            src = row["action"]["meta"].get("source", "")
            if src.endswith("fallback"):
                errors["model_fallback"] += 1
            if not row.get("action_accepted"):
                errors["rejected_action"] += 1
            for node in row["action"]["meta"].get("graph", {}).get("nodes", []):
                if node["status"] != "complete":
                    errors["failed_" + node["role"]] += 1
    corrections = sum(e["accepted_transitions"] for e in report.get("corrections", []))
    value = {
        "status": report["status"],
        "table": table,
        "transitions": rows,
        "errors": dict(errors),
        "verified_teacher_transitions": corrections,
        "router_weights_changed": report.get("router_weights_changed"),
        "router_updates": max(
            [e.get("policy_updates", 0) for e in report.get("router_training", [])]
            or [0]
        ),
        "limits": report["limits"],
        "note": "Short local diagnosis, two seeds per public game; no official leaderboard score or significance claim.",
    }
    dump(root / "assessment.json", value)
    return value


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    a = p.parse_args()
    print(json.dumps(summarize(a.data), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
