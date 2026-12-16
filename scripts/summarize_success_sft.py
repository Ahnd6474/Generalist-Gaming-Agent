"""Compare matched original-asset, real-time policy evaluations without training on them."""

from __future__ import annotations

import argparse
import collections
import json
import statistics
from pathlib import Path

from training import ROOT
from training.graph_workflow import dump


def read_jsonl(path):
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def behavior(root, episode):
    transitions = read_jsonl(
        root / (episode["game"] + "-" + str(episode["seed"])) / "transitions.jsonl"
    )
    latencies = [t["inference_s"] for t in transitions]
    calls = [c for t in transitions for c in t["calls"]]
    operations = collections.Counter()
    for call in calls:
        try:
            target = json.loads(call["response"]["choices"][0]["message"]["content"])
            operations[(call["role"], target.get("op", "missing"))] += 1
        except (ValueError, TypeError, KeyError):
            operations[(call["role"], "invalid_json")] += 1
    details = []
    for transition in transitions:
        for field in ["reading_before", "reading_after"]:
            reading = transition.get(field)
            if reading and reading.get("metric_valid"):
                details.append(reading)
    return {
        "steps": len(transitions),
        "invalid_decisions": sum(t["invalid"] for t in transitions),
        "repeat4_decisions": sum(t["repeat_count"] >= 4 for t in transitions),
        "executed": sum(t["execution"].get("ok", False) for t in transitions),
        "latency_median_s": statistics.median(latencies) if latencies else None,
        "latency_p90_s": sorted(latencies)[
            min(len(latencies) - 1, int(len(latencies) * 0.9))
        ]
        if latencies
        else None,
        "inference_total_s": sum(latencies),
        "model_calls": len(calls),
        "tools": dict(collections.Counter(t["action"]["tool"] for t in transitions)),
        "role_ops": {str(k): v for k, v in operations.items()},
        "first_playing_observation_s": episode.get("first_playing_observation_s"),
        "last_native": details[-1] if details else None,
        "best_native": max(details, key=lambda r: r.get("value") or 0)
        if details
        else None,
    }


def compare(root):
    arms = {}
    for name in ["before", "after"]:
        value = json.loads((root / name / "results.json").read_text())
        if (
            value["status"] != "complete"
            or len(value["episodes"]) != 32
            or not value["weights_unchanged"]
        ):
            raise ValueError(name + " evaluation is not complete")
        mapping = {(r["game"], r["seed"]): r for r in value["episodes"]}
        if len(mapping) != 32 or any(
            r["status"] != "complete" or r["driver_error"] for r in mapping.values()
        ):
            raise ValueError("duplicate or failed evaluation")
        arms[name] = mapping
    if arms["before"].keys() != arms["after"].keys():
        raise ValueError("unmatched evaluation seeds")
    pairs = []
    for key, before in arms["before"].items():
        after = arms["after"][key]
        for field in ["seconds", "mode", "seed", "game"]:
            if before[field] != after[field]:
                raise ValueError("evaluation protocol mismatch")
        pairs.append(
            {
                "game": key[0],
                "seed": key[1],
                "seconds": before["seconds"],
                **{
                    name: {
                        "score": r["score"],
                        "raw_best": r["raw_best"],
                        "policy_version": r["policy_version"],
                        "behavior": behavior(root / name, r),
                    }
                    for name, r in [("before", before), ("after", after)]
                },
            }
        )
    games = []
    official = {"off_line", "asteroid_capitalist", "blarglike", "cavebots"}
    for game in sorted({p["game"] for p in pairs}):
        values = [p for p in pairs if p["game"] == game]
        b = statistics.mean(p["before"]["score"] for p in values)
        a = statistics.mean(p["after"]["score"] for p in values)
        games.append(
            {
                "game": game,
                "suite": "official" if game in official else "collected",
                "before_mean": b,
                "after_mean": a,
                "delta": a - b,
                "before_raw": [p["before"]["raw_best"] for p in values],
                "after_raw": [p["after"]["raw_best"] for p in values],
            }
        )
    suites = {}
    for name in ["collected", "official"]:
        selected = [g for g in games if g["suite"] == name]
        selected_pairs = [
            p for p in pairs if (p["game"] in official) == (name == "official")
        ]
        suites[name] = {
            "games": len(selected),
            "episodes_per_arm": len(selected_pairs),
            "before_macro_score": statistics.mean(g["before_mean"] for g in selected),
            "after_macro_score": statistics.mean(g["after_mean"] for g in selected),
            "improved_games": sum(g["delta"] > 1e-9 for g in selected),
            "regressed_games": sum(g["delta"] < -1e-9 for g in selected),
            "tied_games": sum(abs(g["delta"]) <= 1e-9 for g in selected),
        }
        for arm in ["before", "after"]:
            behaviors = [p[arm]["behavior"] for p in selected_pairs]
            observed = [b["first_playing_observation_s"] for b in behaviors]
            suites[name][arm + "_behavior"] = {
                "playing_observed_by10": sum(
                    x is not None and x <= 10 for x in observed
                ),
                "playing_ever_observed": sum(x is not None for x in observed),
                "steps": sum(b["steps"] for b in behaviors),
                "invalid_decisions": sum(b["invalid_decisions"] for b in behaviors),
                "repeat4_decisions": sum(b["repeat4_decisions"] for b in behaviors),
                "median_episode_action_latency_s": statistics.median(
                    b["latency_median_s"]
                    for b in behaviors
                    if b["latency_median_s"] is not None
                ),
            }
    report = {
        "status": "complete",
        "matched_pairs": len(pairs),
        "games": games,
        "suites": suites,
        "pairs": pairs,
        "limits": [
            "Two fixed evaluation seeds per game; descriptive comparison, not statistical proof.",
            "Training successes used fixed-step teacher control; evaluation is unpaused and model-only.",
            "First playing observation is an observation timestamp, not exact native start-button latency.",
            "A higher native score is progress, not necessarily a complete game win.",
            "No evaluated trajectory is included in SFT.",
        ],
    }
    dump(root / "comparison.json", report)
    lines = [
        "# Success-demonstration SFT: matched real-game evaluation",
        "",
        "PPO policy838 was saved and stopped. The after arm uses the new shared main/sub-agent LoRA plus a newly fit coordinate head.",
        "",
        "Each game has two matching seeds. Scores below are raw native scores in seed order; normalized means are comparable within each game.",
        "",
        "| Game | Before raw | After raw | Mean normalized delta |",
        "| --- | --- | --- | --- |",
    ]
    lines += [
        f"| {g['game']} | {g['before_raw']} | {g['after_raw']} | {g['delta']:+.6f} |"
        for g in games
    ]
    lines += ["", "## Scope and limitations", ""] + ["- " + s for s in report["limits"]]
    (root / "comparison.md").write_text("\n".join(lines) + "\n")
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=ROOT / "runs/general-success-sft-v1")
    a = ap.parse_args()
    report = compare(a.root)
    print(
        json.dumps(
            {
                "status": report["status"],
                "suites": report["suites"],
                "games": report["games"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
