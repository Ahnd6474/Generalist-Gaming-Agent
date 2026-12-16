"""Paired native-game results and four-candidate GRPO audit."""

from __future__ import annotations

import argparse
import collections
import json
import statistics
from pathlib import Path

from scripts.summarize_object_tracking import details
from scripts.summarize_public_tools import behavior
from training import ROOT


def read(path):
    return json.loads(path.read_text())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, default=ROOT / "runs/tool-grpo-v2")
    args = ap.parse_args()
    run = args.run
    protocol = read(run / "protocol.json")
    expected = {(g, s) for g in protocol["eval_games"] for s in protocol["eval_seeds"]}
    results = {a: read(run / (a + ".json")) for a in ["before", "after"]}
    for result in results.values():
        assert result["status"] == "complete" and result["weights_unchanged"]
        assert result["source_sha256"] == protocol["source_sha256"]
        assert len(result["episodes"]) == len(expected)
        assert {(r["game"], r["seed"]) for r in result["episodes"]} == expected
        assert all(
            r["status"] == "complete" and r["driver_error"] is None
            for r in result["episodes"]
        )
    assert results["before"]["grounding"] == results["after"]["grounding"]
    games = []
    pairs = []
    for game in protocol["eval_games"]:
        g = {"game": game, "seconds": protocol["eval_seconds"][game]}
        for arm, result in results.items():
            es = [
                next(
                    r
                    for r in result["episodes"]
                    if r["game"] == game and r["seed"] == seed
                )
                for seed in protocol["eval_seeds"]
            ]
            g[arm] = {
                "normalized_mean": statistics.mean(r["score"] for r in es),
                "raw": [r["raw_best"] for r in es],
                "started_observed": sum(
                    r["first_playing_observation_s"] is not None for r in es
                ),
            }
        games.append(g)
        for seed in protocol["eval_seeds"]:
            pair = {"game": game, "seed": seed, "arms": {}}
            rank = protocol["eval_seeds"].index(seed)
            for arm, result in results.items():
                ep = next(
                    r
                    for r in result["episodes"]
                    if r["game"] == game and r["seed"] == seed
                )
                folder = (
                    run / ("rank-" + str(rank)) / (arm + "-" + game + "-" + str(seed))
                )
                ledger = read(folder / "tool-credit.json")
                pair["arms"][arm] = {
                    **ep,
                    "behavior": behavior(folder),
                    "object_tracking": details(folder),
                    "credit": {
                        "calls": len(ledger["calls"]),
                        "cost": ledger["total_call_cost"],
                        "effect_intervals": sum(
                            bool(r["effect_owner_sample_ids"])
                            for r in ledger["intervals"]
                        ),
                        "delayed_rejections": sum(
                            "delayed_rejection_cost" in c for c in ledger["calls"]
                        ),
                    },
                }
            pairs.append(pair)
    groups = [
        json.loads(line) for line in (run / "groups.jsonl").read_text().splitlines()
    ]
    assert len(groups) == len(protocol["groups"])
    totals = {}
    for arm in ["before", "after"]:
        toolcalls = collections.Counter()
        services = collections.Counter()
        metrics = [p["arms"][arm] for p in pairs]
        for m in metrics:
            toolcalls.update(m["behavior"]["tool_calls"])
            services.update(m["behavior"]["tool_service_steps"])
        totals[arm] = {
            "tools": dict(toolcalls),
            "host_service_steps": dict(services),
            "model_calls": sum(m["model_calls"] for m in metrics),
            "invalid_decisions": sum(
                m["behavior"]["invalid_decisions"] for m in metrics
            ),
            "per_call_cost": sum(m["credit"]["cost"] for m in metrics),
            "median_episode_qwen_s": statistics.median(
                m["behavior"]["median_qwen_call_s"]
                for m in metrics
                if m["behavior"]["median_qwen_call_s"] is not None
            ),
        }
    suites = {
        name: {
            a: statistics.mean(g[a]["normalized_mean"] for g in subset) for a in results
        }
        for name, subset in [
            ("all8", games),
            ("collected6", [g for g in games if g["game"].startswith("general_")]),
            ("official2", [g for g in games if not g["game"].startswith("general_")]),
        ]
    }
    updates = [g["update"] for g in groups if g["update"].get("updated")]
    report = {
        "status": "complete",
        "evaluation_cases": 2 * len(expected),
        "training_candidates": 4 * len(groups),
        "games": games,
        "suites": suites,
        "totals": totals,
        "pairs": pairs,
        "groups": groups,
        "training": {
            "groups": len(groups),
            "updated_groups": len(updates),
            "optimizer_steps": sum(u["optimizer_steps"] for u in updates),
            "sampled_update_roles": dict(
                sum(
                    (collections.Counter(u["roles"]) for u in updates),
                    collections.Counter(),
                )
            ),
            "all_starts_matched": all(g["same_initial_public_state"] for g in groups),
            "weights_changed": results["before"]["language_sha256"]
            != results["after"]["language_sha256"],
        },
        "limits": [
            "Five groups/four candidates; small development pilot, not generalization proof.",
            "Candidates are full trajectories from the same initial game/seed, not branches from an arbitrary mid-game state.",
            "Outcome advantage is shared across each trajectory; call costs and effect ownership are audited but no causal marginal tool reward is claimed.",
            "Same fixed model sampling RNG1373000 for evaluation; distinct game seeds1375001/2 and paired before/after.",
            "Sampling/full-forward BF16 parity is checked; PPO uses the frozen teacher-forced old-policy denominator after parity verification, as in existing PPO.",
            "Old-policy target KL is early stopping, not a hard post-step bound; policy71 is a fixed penalty reference.",
            "No default policy promotion.",
        ],
    }
    (run / "comparison.json").write_text(json.dumps(report, indent=2))
    lines = [
        "# Interactive tool GRPO pilot",
        "",
        "|Game|Before1176|After GRPO|",
        "|---|---:|---:|",
    ]
    lines += [
        "|"
        + g["game"]
        + "|"
        + str(g["before"]["raw"])
        + "|"
        + str(g["after"]["raw"])
        + "|"
        for g in games
    ]
    lines += [
        "",
        json.dumps(suites, indent=2),
        "",
        json.dumps(totals, indent=2),
        "",
        json.dumps(report["training"], indent=2),
        "",
        *report["limits"],
    ]
    (run / "comparison.md").write_text("\n".join(lines) + "\n")
    print(
        json.dumps(
            {k: v for k, v in report.items() if k not in {"pairs", "groups"}}, indent=2
        )
    )


if __name__ == "__main__":
    main()
