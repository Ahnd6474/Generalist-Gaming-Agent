"""Report object-selection probes and all predeclared real games."""

from __future__ import annotations

import collections
import json
import math
import statistics

from scripts.summarize_public_tools import behavior
from training import ROOT
from training.augment_object_ids import frame
from training.object_tracking_eval import ARMS


def loads(path):
    return json.loads(path.read_text())


def details(folder):
    rows = [
        json.loads(x) for x in (folder / "transitions.jsonl").read_text().splitlines()
    ]
    counter = collections.Counter()
    previous_click = None
    tracker_times = []
    readings = []
    for row in rows:
        if row.get("reading_after"):
            readings.append(row["reading_after"])
        if row["action"].get("meta", {}).get("source") == "host_tool_paddle_track":
            counter["tracking_steps"] += 1
            tracker_times.append(row["inference_s"])
        if row.get("execution", {}).get("ok") and row["action"]["tool"] == "click":
            params = row["action"]["params"]
            current = (params.get("x"), params.get("y"))
            if None not in current:
                counter["executed_clicks"] += 1
                if previous_click and math.dist(previous_click, current) <= 6:
                    counter["consecutive_same_location_clicks"] += 1
                previous_click = current
        for event in row["trace"].get("events", []):
            result = event.get("tool_result", {})
            status = result.get("status")
            if status in [
                "already_inspected",
                "object_not_actionable",
                "no_motion_observed",
                "no_visible_paddle_capability",
            ]:
                counter[status] += 1
        for call in row["calls"]:
            try:
                value = json.loads(call["response"]["choices"][0]["message"]["content"])
            except (ValueError, KeyError, TypeError):
                continue
            for key in ["namespace_normalization", "host_alias_normalization"]:
                if call.get(key):
                    value = call[key]["normalized"]
            if not isinstance(value, dict):
                continue
            name = value.get("name", value.get("tool"))
            if name == "vision":
                try:
                    active = frame(call)
                except ValueError:
                    active = None
                if active is not None:
                    counter["vision_requested_with_prior_result_in_context"] += 1
            if name != "object_action":
                continue
            counter["object_action_requests"] += 1
            params = value.get("args", value.get("params", {}))
            try:
                objects = frame(call)[3]
            except ValueError:
                counter["object_request_without_vision_table"] += 1
                continue
            obj = next((o for o in objects if o["id"] == params.get("object_id")), None)
            if obj is None:
                counter["selected_unknown_id"] += 1
                continue
            counter["object_id_in_current_table"] += 1
            counter["selected_first_in_current_table"] += int(
                obj["id"] == objects[0]["id"]
            )
            if obj.get("selectable") is False:
                counter["selected_nonactionable_card"] += 1
            if obj.get("selectable") is True:
                counter["selected_actionable_card"] += 1
    return {
        **dict(counter),
        "tracker_median_step_s": statistics.median(tracker_times)
        if tracker_times
        else None,
        "final_reading": readings[-1] if readings else None,
        "semantic_wrong_first_selection_label_available": False,
    }


def main():
    run = ROOT / "runs/object-tracking-sft-v1"
    protocol = loads(run / "protocol.json")
    expected = {(g, s) for g in protocol["games"] for s in protocol["seeds"]}
    results = {a: loads(run / a / "results.json") for a in ARMS}
    for arm, value in results.items():
        assert value["status"] == "complete" and value["weights_unchanged"]
        assert value["source_sha256"] == protocol["source_sha256"]
        assert len(value["episodes"]) == len(expected)
        assert {(r["game"], r["seed"]) for r in value["episodes"]} == expected
        assert all(r["status"] == "complete" for r in value["episodes"])
    assert results[ARMS[0]]["language_sha256"] == results[ARMS[1]]["language_sha256"]
    assert results[ARMS[0]]["language_sha256"] != results[ARMS[2]]["language_sha256"]
    assert len({r["head_sha256"] for r in results.values()}) == 1
    assert all(
        r["grounding_verified"] == results[ARMS[0]]["grounding_verified"]
        for r in results.values()
    )
    games, pairs = [], []
    for game in protocol["games"]:
        item = {"game": game, "seconds": protocol["seconds"][game]}
        for arm in ARMS:
            episodes = [
                next(
                    r
                    for r in results[arm]["episodes"]
                    if r["game"] == game and r["seed"] == s
                )
                for s in protocol["seeds"]
            ]
            item[arm] = {
                "normalized_mean": statistics.mean(r["score"] for r in episodes),
                "raw": [r["raw_best"] for r in episodes],
                "started": sum(
                    r["first_playing_observation_s"] is not None for r in episodes
                ),
            }
        games.append(item)
        for seed in protocol["seeds"]:
            pair = {"game": game, "seed": seed, "arms": {}}
            for arm in ARMS:
                episode = next(
                    r
                    for r in results[arm]["episodes"]
                    if r["game"] == game and r["seed"] == seed
                )
                folder = run / arm / (game + "-" + str(seed))
                pair["arms"][arm] = {
                    **episode,
                    "behavior": behavior(folder),
                    "object_tracking": details(folder),
                }
            pairs.append(pair)
    totals = {}
    for arm in ARMS:
        metrics = [p["arms"][arm] for p in pairs]
        tools, counts = collections.Counter(), collections.Counter()
        for m in metrics:
            tools.update(m["behavior"]["tool_calls"])
            counts.update(
                {
                    k: v
                    for k, v in m["object_tracking"].items()
                    if isinstance(v, int) and not isinstance(v, bool)
                }
            )
        totals[arm] = {
            "tool_calls": dict(tools),
            "diagnostics": dict(counts),
            "qwen_calls": sum(m["behavior"]["qwen_calls"] for m in metrics),
            "invalid_decisions": sum(
                m["behavior"]["invalid_decisions"] for m in metrics
            ),
            "median_episode_qwen_s": statistics.median(
                m["behavior"]["median_qwen_call_s"]
                for m in metrics
                if m["behavior"]["median_qwen_call_s"] is not None
            ),
        }
    suites = {
        label: {
            arm: statistics.mean(g[arm]["normalized_mean"] for g in subset)
            for arm in ARMS
        }
        for label, subset in [
            ("all8", games),
            ("collected6", [g for g in games if g["game"].startswith("general_")]),
            ("official2", [g for g in games if not g["game"].startswith("general_")]),
        ]
    }
    probes = {
        label: loads(run / "train" / ("validation-" + label + ".json"))
        for label in ["before", "after"]
    }
    output = {
        "status": "complete",
        "cases": 48,
        "cases_per_arm": 16,
        "games": games,
        "suites": suites,
        "totals": totals,
        "probes": {
            label: {k: v for k, v in value.items() if k != "rows"}
            for label, value in probes.items()
        },
        "pairs": pairs,
        "limits": [
            "Two new seeds per game; descriptive eight-game subset, not statistical proof.",
            "Pong and Maze120s; others60s. Do not splice into prior60s Pong results.",
            "Unique spatial-goal object probes test nonfirst ID use; live first-item use alone is not a wrong-selection label.",
            "Main correction labels reuse successful native snapshots; additional Pong demos are scripted public-pixel control, not Qwen wins.",
            "Bounded requested vision refresh uses only normal observations; tracker has no hidden screenshots/private native state.",
            "Runtime arm is a bundle of changes, not individual-feature causal ablations.",
        ],
    }
    (run / "comparison.json").write_text(json.dumps(output, indent=2))
    lines = [
        "# Object selection / read guard / tracking SFT",
        "",
        "| Game |1176 old|1176 corrected|1272 corrected|",
        "|---|---:|---:|---:|",
    ]
    lines += [
        "|" + g["game"] + "|" + "|".join(str(g[a]["raw"]) for a in ARMS) + "|"
        for g in games
    ]
    lines += [
        "",
        json.dumps(suites, indent=2),
        "",
        json.dumps(totals, indent=2),
        "",
        json.dumps(output["probes"], indent=2),
        "",
        *output["limits"],
    ]
    (run / "comparison.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({k: v for k, v in output.items() if k != "pairs"}, indent=2))


if __name__ == "__main__":
    main()
