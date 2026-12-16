"""Compare physical game results, main post-return compliance, and head-only metrics."""

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.summarize_behavior_ab import behavior, read_rows


def extras(folder):
    head_calls = 0
    head_points = 0
    held_left = 0
    post_return = Counter()
    trace_statuses = Counter()
    for row in read_rows(folder / "transitions.jsonl"):
        trace_statuses[row.get("trace", {}).get("status", "missing")] += 1
        held_left += int(
            "left" in (row.get("observation", {}).get("held", {}).get("buttons") or [])
        )
        for call in row.get("calls", []):
            if call.get("coordinate_head"):
                head_calls += 1
                head_points += len(call["coordinate_head"]["predictions"])
            if call.get("role") != "main":
                continue
            returned = False
            for message in call.get("messages", []):
                if message["role"] != "user":
                    continue
                for line in message["content"].splitlines():
                    try:
                        value = json.loads(line)
                    except ValueError:
                        continue
                    if (
                        isinstance(value, dict)
                        and value.get("active_agent") == "main"
                        and value.get("returned_results")
                    ):
                        returned = True
            if returned:
                try:
                    action = json.loads(
                        call["response"]["choices"][0]["message"]["content"]
                    )
                except ValueError:
                    action = {}
                post_return[
                    action.get("op", "invalid")
                    if isinstance(action, dict)
                    else "invalid"
                ] += 1
    return {
        "head_calls": head_calls,
        "head_points": head_points,
        "held_left_observations": held_left,
        "post_return_operations": dict(post_return),
        "trace_statuses": dict(trace_statuses),
    }


def summarize(root):
    protocol = json.loads((root / "protocol.json").read_text())
    result = {
        "experiment": protocol["experiment"],
        "groups": [],
        "pairs": [],
        "probes": {},
    }
    indexed = {}
    for variant in ["before", "after-language", "after-head"]:
        folder = root / variant
        grouped = defaultdict(list)
        p = folder / "supervised-probe.json"
        if p.exists():
            probe = json.loads(p.read_text())
            result["probes"][variant] = {k: v for k, v in probe.items() if k != "rows"}
        for row in read_rows(folder / "evaluation.jsonl"):
            label = f"{row['game']}-{row['seed']}"
            item = {
                **row,
                "behavior": behavior(folder / label, row),
                "head_behavior": extras(folder / label),
            }
            grouped[row["game"]].append(item)
            indexed[(variant, row["game"], row["seed"])] = item
        for game, items in grouped.items():
            result["groups"].append(
                {
                    "variant": variant,
                    "game": game,
                    "count": len(items),
                    "raw_mean": mean(x.get("raw_best") or 0 for x in items),
                    "score_mean": mean(x["score"] for x in items),
                    "started": sum(x["behavior"]["started"] for x in items),
                    "playing_detected_by_10s": sum(
                        x.get("first_playing_observation_s") is not None
                        and x["first_playing_observation_s"] <= 10
                        for x in items
                    ),
                    "menu_s_mean": mean(x["behavior"]["menu_s"] for x in items),
                    "playing_s_mean": mean(x["behavior"]["playing_s"] for x in items),
                    "inference_s_mean": mean(
                        x["behavior"]["mean_inference_s"] for x in items
                    ),
                    "repeat_rate_mean": mean(
                        x["behavior"]["repeat_ge4_rate"] or 0 for x in items
                    ),
                    "head_calls": sum(x["head_behavior"]["head_calls"] for x in items),
                    "roles": dict(
                        sum((Counter(x["behavior"]["roles"]) for x in items), Counter())
                    ),
                    "episodes": items,
                }
            )
    for left, right in [
        ("before", "after-language"),
        ("before", "after-head"),
        ("after-language", "after-head"),
    ]:
        for game in protocol["evaluation_games"]:
            pairs = []
            for seed in protocol["eval_seeds"]:
                a = indexed.get((left, game, seed))
                b = indexed.get((right, game, seed))
                if a and b:
                    pairs.append(
                        {
                            "seed": seed,
                            "left_raw": a["raw_best"],
                            "right_raw": b["raw_best"],
                            "raw_delta": (b["raw_best"] or 0) - (a["raw_best"] or 0),
                            "score_delta": b["score"] - a["score"],
                        }
                    )
            if pairs:
                result["pairs"].append(
                    {
                        "left": left,
                        "right": right,
                        "game": game,
                        "count": len(pairs),
                        "raw_delta_mean": mean(x["raw_delta"] for x in pairs),
                        "score_delta_mean": mean(x["score_delta"] for x in pairs),
                        "seeds": pairs,
                    }
                )
    p = root / "train/final/policy.json"
    if p.exists():
        result["training_metadata"] = json.loads(p.read_text())
    for name in ["head-validation-before.json", "head-validation.jsonl"]:
        p = root / "train" / name
        if p.exists():
            result[name] = (
                read_rows(p) if name.endswith("jsonl") else json.loads(p.read_text())
            )
    passive = root / "passive-control/results.json"
    if passive.exists():
        result["passive_control"] = json.loads(passive.read_text())
    receipt = root / "completion-verification.json"
    if receipt.exists():
        result["verification"] = json.loads(receipt.read_text())
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=ROOT / "runs/main-point-sft-v1")
    args = ap.parse_args()
    result = summarize(args.root)
    (args.root / "comparison.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    )
    print(
        json.dumps(
            {
                "groups": [
                    {k: v for k, v in x.items() if k != "episodes"}
                    for x in result["groups"]
                ],
                "probes": result["probes"],
                "pairs": result["pairs"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
