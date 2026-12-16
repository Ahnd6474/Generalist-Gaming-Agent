"""Summarize registered paired host-tool experiments without hiding failed starts."""

from __future__ import annotations

import argparse
import collections
import json
import statistics
from pathlib import Path


def median(values):
    values = [x for x in values if x is not None]
    return statistics.median(values) if values else None


def behavior(folder):
    rows = [
        json.loads(line)
        for line in (folder / "transitions.jsonl").read_text().splitlines()
    ]
    selected, errors, successful, service = (
        collections.Counter(),
        collections.Counter(),
        collections.Counter(),
        collections.Counter(),
    )
    latencies, qwen, pixel = [], [], []
    invalid = 0
    physical_executed, physical_unexecuted = (
        collections.Counter(),
        collections.Counter(),
    )
    for row in rows:
        latencies.append(row["inference_s"])
        invalid += int(row["invalid"])
        source = row["action"].get("meta", {}).get("source", "")
        if source.startswith("host_tool_"):
            service[source] += 1
            if row.get("execution", {}).get("ok"):
                physical_executed[source] += 1
            else:
                physical_unexecuted[source] += 1
        if source in {"public_pixel_skill", "late_grounded_skill"}:
            pixel.append(row["inference_s"])
        qwen.extend(c["latency_s"] for c in row["calls"])
        for event in row["trace"].get("events", []):
            call = event.get("tool_call")
            if call:
                name = call.get("name", "unknown")
                if not isinstance(name, str):
                    name = "invalid_name:" + json.dumps(name, sort_keys=True)
                selected[name] += 1
                result = event.get("tool_result", {})
                if result.get("status") == "tool_error":
                    errors[name] += 1
                else:
                    successful[name] += 1
    return {
        "tool_calls": dict(selected),
        "tool_errors": dict(errors),
        "valid_tool_calls": dict(successful),
        "tool_service_steps": dict(service),
        "physical_tool_executed": dict(physical_executed),
        "physical_tool_unexecuted": dict(physical_unexecuted),
        "steps": len(rows),
        "invalid_decisions": invalid,
        "median_step_s": median(latencies),
        "median_qwen_call_s": median(qwen),
        "qwen_calls": len(qwen),
        "median_pixel_step_s": median(pixel),
    }


def summarize(run):
    protocol = json.loads((run / "protocol.json").read_text())
    expected = {(g, s) for g in protocol["games"] for s in protocol["seeds"]}
    arms = {}
    for arm in ["control", "after"]:
        result = json.loads((run / arm / "results.json").read_text())
        assert result["status"] == "complete" and result["weights_unchanged"]
        assert result["source_sha256"] == protocol["source_sha256"]
        rows = result["episodes"]
        assert (
            len(rows) == len(expected)
            and {(r["game"], r["seed"]) for r in rows} == expected
        )
        assert all(r["status"] == "complete" for r in rows)
        arms[arm] = {(r["game"], r["seed"]): r for r in rows}
    a, b = [
        json.loads((run / arm / "results.json").read_text())
        for arm in ["control", "after"]
    ]
    assert (
        a["language_sha256"] != b["language_sha256"]
        and a["head_sha256"] == b["head_sha256"]
    )
    assert a["grounding_verified"] == b["grounding_verified"]
    games, pairs = [], []
    totals = {arm: collections.Counter() for arm in arms}
    for game in protocol["games"]:
        game_row = {"game": game}
        for arm in arms:
            episodes = [arms[arm][game, seed] for seed in protocol["seeds"]]
            game_row[arm] = {
                "normalized_mean": statistics.mean(r["score"] for r in episodes),
                "raw": [r["raw_best"] for r in episodes],
                "started": sum(
                    r["first_playing_observation_s"] is not None for r in episodes
                ),
            }
        game_row["delta"] = (
            game_row["after"]["normalized_mean"]
            - game_row["control"]["normalized_mean"]
        )
        games.append(game_row)
        for seed in protocol["seeds"]:
            row = {"game": game, "seed": seed, "arms": {}}
            for arm in arms:
                ep = arms[arm][game, seed]
                metrics = behavior(run / arm / (game + "-" + str(seed)))
                row["arms"][arm] = {**ep, "behavior": metrics}
                totals[arm].update(metrics["tool_calls"])
            pairs.append(row)
    suites = {}
    for suite, subset in [
        ("all8", games),
        ("collected6", [r for r in games if r["game"].startswith("general_")]),
        ("official2", [r for r in games if not r["game"].startswith("general_")]),
    ]:
        suites[suite] = {
            arm: {
                "macro_score": statistics.mean(
                    r[arm]["normalized_mean"] for r in subset
                ),
                "started": sum(r[arm]["started"] for r in subset),
                "episodes": len(subset) * len(protocol["seeds"]),
                "qwen_calls": sum(
                    p["arms"][arm]["behavior"]["qwen_calls"]
                    for p in pairs
                    if p["game"] in {r["game"] for r in subset}
                ),
                "invalid_decisions": sum(
                    p["arms"][arm]["behavior"]["invalid_decisions"]
                    for p in pairs
                    if p["game"] in {r["game"] for r in subset}
                ),
                "median_episode_qwen_s": median(
                    [
                        p["arms"][arm]["behavior"]["median_qwen_call_s"]
                        for p in pairs
                        if p["game"] in {r["game"] for r in subset}
                    ]
                ),
                "median_episode_step_s": median(
                    [
                        p["arms"][arm]["behavior"]["median_step_s"]
                        for p in pairs
                        if p["game"] in {r["game"] for r in subset}
                    ]
                ),
            }
            for arm in arms
        }
    output = {
        "status": "complete",
        "checkpoint": protocol["candidate_checkpoint"],
        "cases_per_arm": len(expected),
        "suites": suites,
        "games": games,
        "tool_calls": {a: dict(v) for a, v in totals.items()},
        "pairs": pairs,
        "limitations": [
            "Two new evaluation seeds per game; only predeclared8-game subset.",
            "Tool-use SFT updates language LoRA; coordinate LoRA1080 and head remain fixed.",
            "Host pixel tools are heuristic; no oracle/native state enters the actor.",
            "Real-time clocks include model/tool latency; extra prompt and tool calls can reduce score.",
            "Same runtime and frozen grounding; language weights differ. Evaluation remains stochastic/timing dependent.",
        ],
    }
    (run / "comparison.json").write_text(json.dumps(output, indent=2))
    lines = [
        "# Tool-use SFT v1: fixed runtime and grounding1080",
        "",
        "| Game | Baseline raw | Tools raw | Normalized delta |",
        "|---|---:|---:|---:|",
    ]
    for r in games:
        lines.append(
            "|"
            + r["game"]
            + "|"
            + str(r["control"]["raw"])
            + "|"
            + str(r["after"]["raw"])
            + "|"
            + f"{r['delta']:+.6f}"
            + "|"
        )
    lines += [
        "",
        "## Suites",
        "",
        json.dumps(suites, indent=2),
        "",
        "## Model-selected host tools",
        "",
        json.dumps(output["tool_calls"], indent=2),
        "",
        "## Limits",
        "",
    ] + output["limitations"]
    (run / "comparison.md").write_text("\n".join(lines) + "\n")
    return {k: v for k, v in output.items() if k != "pairs"}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    print(json.dumps(summarize(ap.parse_args().run), indent=2))
