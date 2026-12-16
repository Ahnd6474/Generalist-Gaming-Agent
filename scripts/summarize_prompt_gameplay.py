"""Summarize completed, paired original/modified prompt gameplay episodes."""

from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter
from pathlib import Path


def summarize(rows):
    indexed = {}
    for row in rows:
        if row["status"] != "complete":
            raise ValueError(
                "failed/incomplete episodes cannot enter the score comparison"
            )
        key = (row["game"], row["seed"], row["variant"])
        if key in indexed:
            raise ValueError("duplicate comparison episode")
        indexed[key] = row
    pairs = []
    for game, seed in sorted({(g, s) for g, s, _ in indexed}):
        original = indexed.get((game, seed, "original"))
        modified = indexed.get((game, seed, "modified"))
        if original is None or modified is None:
            raise ValueError("unpaired episode")
        if original["physical_gpu"] != modified["physical_gpu"]:
            raise ValueError("pair used different GPUs")
        if original["seconds"] != modified["seconds"]:
            raise ValueError("pair used different game budgets")
        pairs.append(
            {
                "game": game,
                "seed": seed,
                "physical_gpu": original["physical_gpu"],
                "original_raw": original["raw_best"],
                "modified_raw": modified["raw_best"],
                "original_score": original["score"],
                "modified_score": modified["score"],
                "score_delta": modified["score"] - original["score"],
                "original_started": original["started"],
                "modified_started": modified["started"],
            }
        )
    games = {}
    for game in sorted({p["game"] for p in pairs}):
        items = [p for p in pairs if p["game"] == game]
        games[game] = {
            "seeds": [p["seed"] for p in items],
            "original_raw": [p["original_raw"] for p in items],
            "modified_raw": [p["modified_raw"] for p in items],
            "original_mean_score": statistics.mean(p["original_score"] for p in items),
            "modified_mean_score": statistics.mean(p["modified_score"] for p in items),
            "original_started": sum(p["original_started"] for p in items),
            "modified_started": sum(p["modified_started"] for p in items),
        }
    variant_metrics = {}
    for variant in ["original", "modified"]:
        selected = [r for r in rows if r["variant"] == variant]
        totals = Counter()
        errors = Counter()
        roles = Counter()
        for row in selected:
            m = row["comparison_metrics"]
            for key in [
                "decisions",
                "invalid_or_rejected",
                "protocol_fallbacks",
                "rejected_actions",
                "main_return_errors",
            ]:
                totals[key] += m.get(key, 0)
            errors.update(m["errors"])
            roles.update(row["roles"])
        variant_metrics[variant] = {
            **dict(totals),
            "errors": dict(errors),
            "role_calls": dict(roles),
            "protocol_fallback_rate": totals["protocol_fallbacks"]
            / max(1, totals["decisions"]),
        }
    original = statistics.mean(g["original_mean_score"] for g in games.values())
    modified = statistics.mean(g["modified_mean_score"] for g in games.values())
    return {
        "episodes": len(rows),
        "pairs": len(pairs),
        "games": games,
        "paired_results": pairs,
        "original_macro_score": original,
        "modified_macro_score": modified,
        "macro_absolute_change": modified - original,
        "macro_relative_change_pct": 100 * (modified / original - 1)
        if original
        else None,
        "pair_wins": sum(p["score_delta"] > 1e-12 for p in pairs),
        "pair_ties": sum(abs(p["score_delta"]) <= 1e-12 for p in pairs),
        "pair_losses": sum(p["score_delta"] < -1e-12 for p in pairs),
        "variant_metrics": variant_metrics,
        "scope": "Local public development comparison with two seeds per game; not hidden Kaggle test or statistical proof.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    results = [
        json.loads(p.read_text()) for p in sorted(args.root.glob("gpu*/result.json"))
    ]
    if len(results) != 2 or not all(r["weights_unchanged"] for r in results):
        raise ValueError("two complete frozen-policy workers required")
    if len({r["trainable_sha256"] for r in results}) != 1:
        raise ValueError("workers evaluated different model weights")
    rows = [e for result in results for e in result["episodes"]]
    if len(rows) != 16:
        raise ValueError("expected all sixteen predeclared episodes")
    report = summarize(rows)
    report.update(
        weights_unchanged=True,
        policy_version=26,
        trainable_sha256=results[0]["trainable_sha256"],
    )
    (args.root / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2)
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
