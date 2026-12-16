"""Three arms:1080, SFT1176, SFT1176 with exact namespace interoperability."""

from __future__ import annotations

import collections
import json
import statistics

from scripts.summarize_public_tools import behavior
from training import ROOT


def main():
    original = ROOT / "runs/tool-use-sft-v1"
    run = ROOT / "runs/tool-namespace-v1"
    protocol = json.loads((run / "protocol.json").read_text())
    paths = {
        "before1080": original / "control",
        "sft1176": original / "after",
        "sft1176_normalized": run / "after",
    }
    results = {
        a: json.loads((p / "results.json").read_text()) for a, p in paths.items()
    }
    expected = {(g, s) for g in protocol["games"] for s in protocol["seeds"]}
    for arm, value in results.items():
        assert value["status"] == "complete" and value["weights_unchanged"]
        assert (
            len(value["episodes"]) == 16
            and {(r["game"], r["seed"]) for r in value["episodes"]} == expected
        )
    assert (
        results["sft1176"]["language_sha256"]
        == results["sft1176_normalized"]["language_sha256"]
    )
    assert len({r["head_sha256"] for r in results.values()}) == 1
    assert all(
        results["before1080"]["grounding_verified"] == r["grounding_verified"]
        for r in results.values()
    )
    for path, sha in results["sft1176"]["source_sha256"].items():
        assert results["sft1176_normalized"]["source_sha256"][path] == sha
    games = []
    pairs = []
    totals = {}
    for game in protocol["games"]:
        row = {"game": game}
        for arm, value in results.items():
            es = [r for r in value["episodes"] if r["game"] == game]
            row[arm] = {
                "score": statistics.mean(r["score"] for r in es),
                "raw": [r["raw_best"] for r in sorted(es, key=lambda r: r["seed"])],
            }
        games.append(row)
        for seed in protocol["seeds"]:
            pair = {"game": game, "seed": seed, "arms": {}}
            for arm, path in paths.items():
                ep = next(
                    r
                    for r in results[arm]["episodes"]
                    if r["game"] == game and r["seed"] == seed
                )
                metrics = behavior(path / (game + "-" + str(seed)))
                transitions = [
                    json.loads(x)
                    for x in (path / (game + "-" + str(seed)) / "transitions.jsonl")
                    .read_text()
                    .splitlines()
                ]
                norms = [
                    c["namespace_normalization"]
                    for t in transitions
                    for c in t["calls"]
                    if c.get("namespace_normalization")
                ]
                metrics["namespace_normalizations"] = len(norms)
                pair["arms"][arm] = {**ep, "behavior": metrics}
            pairs.append(pair)
    for arm in paths:
        metrics = [p["arms"][arm]["behavior"] for p in pairs]
        calls = collections.Counter()
        errors = collections.Counter()
        physical = collections.Counter()
        for m in metrics:
            calls.update(m["tool_calls"])
            errors.update(m["tool_errors"])
            physical.update(m["physical_tool_executed"])
        totals[arm] = {
            "tool_calls": dict(calls),
            "tool_errors": dict(errors),
            "physical_tool_executed": dict(physical),
            "normalizations": sum(m["namespace_normalizations"] for m in metrics),
            "invalid_decisions": sum(m["invalid_decisions"] for m in metrics),
            "qwen_calls": sum(m["qwen_calls"] for m in metrics),
            "median_episode_qwen_s": statistics.median(
                m["median_qwen_call_s"]
                for m in metrics
                if m["median_qwen_call_s"] is not None
            ),
            "median_episode_step_s": statistics.median(
                m["median_step_s"] for m in metrics if m["median_step_s"] is not None
            ),
        }
    suites = {}
    for name, subset in [
        ("all8", games),
        ("collected6", [r for r in games if r["game"].startswith("general_")]),
        ("official2", [r for r in games if not r["game"].startswith("general_")]),
    ]:
        suites[name] = {
            arm: statistics.mean(r[arm]["score"] for r in subset) for arm in paths
        }
    output = {
        "status": "complete",
        "cases_per_arm": 16,
        "primary_SFT_comparison": str(original / "comparison.json"),
        "suites": suites,
        "games": games,
        "totals": totals,
        "pairs": pairs,
        "limits": [
            "Two reused seeds per game; descriptive subset comparison.",
            "Normalization arm added after observing a concrete namespace error; diagnostic, not a sealed new test.",
            "Exact requested game tool/params preserved; no teacher/start oracle/reward enters actor.",
            "Same1176 weights for plain vs normalized dispatch; no further SFT.",
        ],
    }
    (run / "comparison.json").write_text(json.dumps(output, indent=2))
    lines = [
        "# Tool SFT + exact namespace diagnostic",
        "",
        "|Game|1080 raw|1176 raw|1176 normalized raw|",
        "|---|---:|---:|---:|",
    ]
    for r in games:
        lines.append(
            "|" + r["game"] + "|" + "|".join(str(r[a]["raw"]) for a in paths) + "|"
        )
    lines += ["", json.dumps(suites, indent=2), "", json.dumps(totals, indent=2)]
    (run / "comparison.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({k: v for k, v in output.items() if k != "pairs"}, indent=2))


if __name__ == "__main__":
    main()
