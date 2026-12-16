"""Read-only comparison of archived runtime, repaired-runtime control and the new SFT."""

from __future__ import annotations

import argparse
import collections
import itertools
import json
import statistics
from pathlib import Path

from training import ROOT
from training.graph_workflow import dump

OFFICIAL = {"off_line", "asteroid_capitalist", "blarglike", "cavebots"}


def median(values):
    return statistics.median(values) if values else None


def behavior(folder, row, card_boxes):
    path = folder / (row["game"] + "-" + str(row["seed"])) / "transitions.jsonl"
    transitions = [json.loads(s) for s in path.read_text().splitlines()]
    calls = [c for t in transitions for c in t["calls"]]
    times = [t["inference_s"] for t in transitions]
    ages, fast_times = [], []
    guard = collections.Counter()
    readings, cards = [], []
    pending_frame = None
    fresh_pixel_pointer_steps = 0
    raw_fallback_pointer_steps = 0
    for t in transitions:
        action = t["action"]
        meta = action.get("meta", {})
        if meta.get("visual_skill"):
            fast_times.append(t["inference_s"])
        for point in meta.get("guarded_coordinate_head", []):
            guard[point["reason"]] += 1
        if meta.get("source") == "planning_yield":
            pending_frame = t["observation"].get("frame")
        params = action.get("params", {})
        has_pointer = (
            action["tool"] in {"click", "move", "drag", "scroll"}
            and params.get("x") is not None
            and params.get("y") is not None
        ) or (
            action["tool"] == "sequence"
            and any(
                step.get("x") is not None and step.get("y") is not None
                for step in params.get("steps", [])
            )
        )
        if t["execution"].get("ok") and has_pointer:
            current = (meta.get("late_grounding") or {}).get(
                "public_frame", t["observation"].get("frame")
            )
            decisions = meta.get("guarded_coordinate_head", [])
            fresh = bool(meta.get("visual_skill")) or (
                bool(decisions) and all(d["reason"] == "accepted" for d in decisions)
            )
            if meta.get("source") == "late_grounded_skill" and not fresh:
                # A rejected head keeps the OLD model coordinate, not a fresh-pixel coordinate.
                base_frame = pending_frame
                raw_fallback_pointer_steps += 1
            else:
                base_frame = current
            if meta.get("visual_skill"):
                fresh_pixel_pointer_steps += 1
            end = t["execution"].get("run_frame", t["execution"].get("frame"))
            fps = t["observation"].get("info", {}).get("fps", 20)
            if base_frame is not None and end is not None:
                ages.append(max(0, end - base_frame) / fps)
        if meta.get("source") == "late_grounded_skill":
            pending_frame = None
        for key in ["reading_before", "reading_after"]:
            r = t.get(key)
            if r and r.get("metric_valid"):
                readings.append(r)
        if (
            row["game"] == "general_memory_v1"
            and action["tool"] == "click"
            and t["execution"].get("ok")
        ):
            p = action["params"]
            index = next(
                (
                    b["i"]
                    for b in card_boxes
                    if b["x"] <= p.get("x", -1) <= b["x"] + b["w"]
                    and b["y"] <= p.get("y", -1) <= b["y"] + b["h"]
                ),
                "outside",
            )
            cards.append(index)
    best = max(readings, key=lambda r: r.get("value") or 0) if readings else None
    return {
        "steps": len(transitions),
        "qwen_calls": len(calls),
        "tokens": row["tokens"],
        "main_calls": sum(c["role"] == "main" for c in calls),
        "subagent_calls": sum(c["role"] != "main" for c in calls),
        "invalid_decisions": sum(t["invalid"] for t in transitions),
        "planning_yields": sum(
            t["action"].get("meta", {}).get("source") == "planning_yield"
            for t in transitions
        ),
        "pixel_skill_steps": len(fast_times),
        "median_pixel_skill_step_s": median(fast_times),
        "median_step_s": median(times),
        "median_qwen_call_s": median([c["latency_s"] for c in calls]),
        "median_pointer_image_age_s": median(ages),
        "guard_reasons": dict(guard),
        "fresh_pixel_pointer_steps": fresh_pixel_pointer_steps,
        "raw_fallback_pointer_steps": raw_fallback_pointer_steps,
        "best_native_reading": best,
        "max_opponent_points": max(
            (r.get("details", {}).get("opponent", 0) for r in readings), default=0
        ),
        "memory_card_clicks": dict(collections.Counter(map(str, cards))),
        "consecutive_same_card_clicks": sum(
            a == b and a != "outside" for a, b in itertools.pairwise(cards)
        ),
        "first_playing_observation_s": row.get("first_playing_observation_s"),
        "episode_game_seconds": row.get("render_stats", {}).get("game_s"),
        "simulation_speed": row.get("render_stats", {}).get("speed"),
    }


def summarize(root):
    paths = {
        "prior838_original": ROOT / "runs/general-success-sft-v1/before",
        "prior959_original": ROOT / "runs/general-success-sft-v1/after",
        "same959_fixed_runtime": root / "control",
        "new_sft_fixed_runtime": root / "after",
    }
    geometry = json.loads(
        (
            ROOT / ".tools/general-success-sft-v1/memory-coordinate-diagnosis.json"
        ).read_text()
    )["public_card_boxes"]
    arms, details = {}, {}
    expected = None
    for label, folder in paths.items():
        result = json.loads((folder / "results.json").read_text())
        if (
            result["status"] != "complete"
            or not result.get("weights_unchanged")
            or len(result["episodes"]) != 32
        ):
            raise ValueError(label + " is incomplete")
        rows = {(r["game"], r["seed"]): r for r in result["episodes"]}
        if len(rows) != 32 or any(
            r["status"] != "complete" or r["driver_error"] for r in rows.values()
        ):
            raise ValueError(label + " has invalid cases")
        if expected is None:
            expected = set(rows)
        if set(rows) != expected:
            raise ValueError("case split differs between arms")
        arms[label] = rows
        details[label] = {
            key: behavior(folder, row, geometry) for key, row in rows.items()
        }
    # The same original assets/time limits and repaired core code apply to control and candidate.
    control_pins = json.loads((root / "control/runtime-protocol.json").read_text())[
        "source_sha256"
    ]
    for shard in [0, 1]:
        pins = json.loads(
            (
                root / "after" / ("runtime-protocol-shard" + str(shard) + ".json")
            ).read_text()
        )["source_sha256"]
        if pins != control_pins:
            raise ValueError("fixed runtime changed across the learning comparison")
    pairs = []
    for key in sorted(expected):
        lengths = {mapping[key]["seconds"] for mapping in arms.values()}
        if len(lengths) != 1:
            raise ValueError("episode duration protocol changed")
        pairs.append(
            {
                "game": key[0],
                "seed": key[1],
                "seconds": lengths.pop(),
                "arms": {
                    label: {
                        "score": mapping[key]["score"],
                        "raw_best": mapping[key]["raw_best"],
                        "policy_version": mapping[key]["policy_version"],
                        "behavior": details[label][key],
                    }
                    for label, mapping in arms.items()
                },
            }
        )
    games = []
    for game in sorted({k[0] for k in expected}):
        values = [p for p in pairs if p["game"] == game]
        means = {
            label: statistics.mean(p["arms"][label]["score"] for p in values)
            for label in arms
        }
        games.append(
            {
                "game": game,
                "suite": "official" if game in OFFICIAL else "collected",
                "means": means,
                "raw": {
                    label: [p["arms"][label]["raw_best"] for p in values]
                    for label in arms
                },
                "runtime_delta": means["same959_fixed_runtime"]
                - means["prior959_original"],
                "sft_delta": means["new_sft_fixed_runtime"]
                - means["same959_fixed_runtime"],
                "delta_vs838": means["new_sft_fixed_runtime"]
                - means["prior838_original"],
            }
        )
    suites = {}
    for suite in ["collected", "official"]:
        selected = [g for g in games if g["suite"] == suite]
        selected_pairs = [
            p for p in pairs if (p["game"] in OFFICIAL) == (suite == "official")
        ]
        value = {"games": len(selected), "episodes_per_arm": len(selected_pairs)}
        for label in arms:
            bs = [p["arms"][label]["behavior"] for p in selected_pairs]
            starts = [b["first_playing_observation_s"] for b in bs]
            value[label] = {
                "macro_score": statistics.mean(g["means"][label] for g in selected),
                "playing_observed_by10": sum(t is not None and t <= 10 for t in starts),
                "playing_ever_observed": sum(t is not None for t in starts),
                "steps": sum(b["steps"] for b in bs),
                "qwen_calls": sum(b["qwen_calls"] for b in bs),
                "subagent_calls": sum(b["subagent_calls"] for b in bs),
                "pixel_skill_steps": sum(b["pixel_skill_steps"] for b in bs),
                "invalid_decisions": sum(b["invalid_decisions"] for b in bs),
                "median_episode_step_s": median(
                    [b["median_step_s"] for b in bs if b["median_step_s"] is not None]
                ),
                "median_episode_qwen_call_s": median(
                    [
                        b["median_qwen_call_s"]
                        for b in bs
                        if b["median_qwen_call_s"] is not None
                    ]
                ),
            }
        value["learning_improved_games"] = sum(g["sft_delta"] > 1e-9 for g in selected)
        value["learning_regressed_games"] = sum(
            g["sft_delta"] < -1e-9 for g in selected
        )
        value["learning_tied_games"] = sum(
            abs(g["sft_delta"]) <= 1e-9 for g in selected
        )
        suites[suite] = value
    report = {
        "status": "complete",
        "cases_per_arm": 32,
        "arms": list(arms),
        "suites": suites,
        "games": games,
        "pairs": pairs,
        "runtime_core_sha256": control_pins,
        "limits": [
            "Two reused evaluation seeds per game; descriptive comparison, not an unseen-game guarantee.",
            "Runtime skill improvements include public-pixel heuristics, not just Qwen learning.",
            "Only the repaired-runtime control vs repaired-runtime new model isolates the SFT recipe.",
            "Fast skill latency is not full-Qwen token-generation latency.",
            "Reward/reader state and native DOM never enter the policy; runtime uses normal observations only.",
        ],
    }
    dump(root / "comparison.json", report)
    lines = [
        "# Runtime repairs and balanced-replay SFT",
        "",
        "| Game | 838 original | 959 original | 959 fixed runtime | New SFT fixed runtime |",
        "| --- | --- | --- | --- | --- |",
    ]
    for g in games:
        lines.append(
            "| "
            + g["game"]
            + " | "
            + " | ".join(str(g["raw"][label]) for label in arms)
            + " |"
        )
    lines += [
        "",
        "Raw native scores are in seed order; None means no valid gameplay score.",
        "",
    ] + ["- " + s for s in report["limits"]]
    (root / "comparison.md").write_text("\n".join(lines) + "\n")
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=ROOT / "runs/runtime-sft-v2")
    args = ap.parse_args()
    value = summarize(args.root)
    print(
        json.dumps(
            {
                "status": value["status"],
                "suites": value["suites"],
                "games": value["games"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
