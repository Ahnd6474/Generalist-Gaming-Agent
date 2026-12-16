"""Summarize the fixed paired A/B protocol without altering live experiment inputs."""

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]


def read_rows(path):
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def average(values):
    values = [x for x in values if isinstance(x, (int, float)) and math.isfinite(x)]
    return mean(values) if values else None


def behavior(folder, episode):
    values = read_rows(folder / "transitions.jsonl")
    roles = Counter()
    latencies, repeated, invalid, outside, memories = [], 0, 0, 0, 0
    run, max_run, previous, executed, late = 0, 0, None, 0, 0
    parts = Counter()
    tools, space, asteroid_space, firing = Counter(), 0, 0, 0
    for row in values:
        latencies.append(row.get("inference_s"))
        for call in row.get("calls", []):
            roles[call.get("role", "unknown")] += 1
            try:
                payload = json.loads(
                    call["response"]["choices"][0]["message"]["content"]
                )
                if isinstance(payload, dict) and payload.get("memory"):
                    memories += 1
            except (KeyError, ValueError, TypeError):
                pass
        for name in [
            "score_delta",
            "progress_reward",
            "startup_reward",
            "stagnation_reward",
            "inference_cost",
            "reward",
        ]:
            value = row.get(name)
            if isinstance(value, (int, float)):
                parts[name] += value
        action = row.get("action", {})
        signature = json.dumps(
            [action.get("tool"), action.get("params", {})], sort_keys=True
        )
        error = str(row.get("execution", {}).get("error") or "")
        if (
            row.get("reward_source") == "unexecuted"
            or "episode is stopped" in error
            or "episode-ended" in error
        ):
            late += 1
            continue
        executed += 1
        tools[action.get("tool", "unknown")] += 1
        params = action.get("params", {})
        has_space = params.get("key") == "Space" or "Space" in (
            params.get("keys") or []
        )
        space += int(has_space)
        if (
            episode.get("game") == "asteroid_capitalist"
            and row.get("reading_before", {}).get("state") == "playing"
        ):
            asteroid_space += int(
                has_space and row.get("reading_before", {}).get("state") == "playing"
            )
            sequence = params.get("steps") or []
            firing += int(
                action.get("tool") == "click"
                or any(
                    "left" in (x.get("buttons") or [])
                    for x in sequence
                    if isinstance(x, dict)
                )
            )
        run = run + 1 if previous == signature else 1
        previous = signature
        max_run = max(max_run, run)
        repeated += int(run >= 4)
        invalid += int(not row.get("execution", {}).get("ok", False))
        if action.get("tool") in {"click", "move", "move_mouse", "mouse"}:
            params = action.get("params", {})
            info = row.get("observation", {}).get("info", {})
            if all(isinstance(params.get(k), (int, float)) for k in ["x", "y"]):
                outside += int(
                    not (
                        0 <= params["x"] < info.get("width", float("inf"))
                        and 0 <= params["y"] < info.get("height", float("inf"))
                    )
                )
    state = episode.get("render_stats", {}).get("state_s", {})
    return {
        "started": state.get("playing", 0) > 0,
        "menu_s": state.get("menu", 0),
        "playing_s": state.get("playing", 0),
        "terminal_s": state.get("terminal", 0),
        "mean_inference_s": average(latencies),
        "executed_actions": executed,
        "repeat_ge4_actions": repeated,
        "max_consecutive_same_action": max_run,
        "repeat_ge4_rate": repeated / executed if executed else None,
        "invalid_executions": invalid,
        "late_unexecuted_responses": late,
        "out_of_frame_coordinates": outside,
        "roles": dict(roles),
        "tool_counts": dict(tools),
        "space_actions": space,
        "asteroid_playing_unsupported_space": asteroid_space,
        "asteroid_fire_actions": firing,
        "memory_writes": memories,
        "reward_parts": dict(parts),
    }


def grounding_error(result, dataset):
    by_id = {x["id"]: x for x in read_rows(dataset / "grounding-eval.jsonl")}
    squared = []
    for row in result["rows"]:
        try:
            payload = json.loads(row["response"])
            point = payload["params"]
            target = by_id[row["id"]]["target"]["params"]
            if payload.get("tool") != "click":
                continue
            squared.append(
                (point["x"] - target["x"]) ** 2 + (point["y"] - target["y"]) ** 2
            )
        except (KeyError, ValueError, TypeError):
            continue
    return {
        "valid_click_coordinates": len(squared),
        "center_euclidean_rmse_px": math.sqrt(mean(squared)) if squared else None,
        "coordinate_mse_px2": mean(squared) / 2 if squared else None,
        "coordinate_metric_scope": "valid click predictions only; hit count includes every case",
    }


def summarize(root):
    protocol = json.loads((root / "protocol.json").read_text())
    result = {
        "experiment": protocol["experiment"],
        "limits": protocol["evaluation_limits"],
        "parent_version": protocol["parent_version"],
        "parent_weights_sha256": protocol["parent_weights_sha256"],
        "groups": [],
        "pairs": [],
        "arms": {},
    }
    indexed = {}
    for arm in ["A", "B"]:
        folder = root / arm
        state_path = folder / "progress.json"
        state = json.loads(state_path.read_text()) if state_path.exists() else {}
        proof_path = folder / "initial-proof.json"
        proof = json.loads(proof_path.read_text()) if proof_path.exists() else {}
        assert not proof or (
            proof["weights"] == protocol["parent_weights_sha256"]
            and proof["optimizer"] == protocol["parent_optimizer_sha256"]
        )
        arm_result = {
            "progress": state,
            "initial_proof": proof,
            "grounding": {},
            "learning": read_rows(folder / "learning.jsonl"),
            "supervised_updates": read_rows(folder / "supervised-updates.jsonl"),
        }
        for phase in ["before", "after"]:
            p = folder / ("grounding-" + phase + ".json")
            if p.exists():
                d = json.loads(p.read_text())
                arm_result["grounding"][phase] = {
                    k: v for k, v in d.items() if k != "rows"
                }
                arm_result["grounding"][phase].update(
                    grounding_error(d, ROOT / protocol["correction_data"])
                )
        groups = defaultdict(list)
        for row in read_rows(folder / "evaluation.jsonl"):
            label = f"{row['stage']}-{row['runtime_arm']}-{row['game']}-{row['seed']}"
            enriched = {**row, "behavior": behavior(folder / label, row)}
            groups[(row["stage"], row["runtime_arm"], row["game"])].append(enriched)
            indexed[
                (arm, row["stage"], row["runtime_arm"], row["game"], row["seed"])
            ] = enriched
        for (stage, runtime, game), entries in groups.items():
            result["groups"].append(
                {
                    "trained_arm": arm,
                    "stage": stage,
                    "runtime_arm": runtime,
                    "game": game,
                    "count": len(entries),
                    "raw_mean": average([v.get("raw_best") or 0 for v in entries]),
                    "score_mean": average([v.get("score") for v in entries]),
                    "raw_missing_count": sum(
                        x.get("raw_best") is None for x in entries
                    ),
                    "start_successes": sum(x["behavior"]["started"] for x in entries),
                    "mean_menu_s": average([x["behavior"]["menu_s"] for x in entries]),
                    "mean_playing_s": average(
                        [x["behavior"]["playing_s"] for x in entries]
                    ),
                    "mean_inference_s": average(
                        [x["behavior"]["mean_inference_s"] for x in entries]
                    ),
                    "mean_repeat_ge4_rate": average(
                        [x["behavior"]["repeat_ge4_rate"] for x in entries]
                    ),
                    "roles": dict(
                        sum(
                            (Counter(x["behavior"]["roles"]) for x in entries),
                            Counter(),
                        )
                    ),
                    "episodes": entries,
                }
            )
        result["arms"][arm] = arm_result
    comparisons = [
        ("A_learning_own_runtime", ("A", "before", "A"), ("A", "after", "A")),
        ("B_learning_own_runtime", ("B", "before", "B"), ("B", "after", "B")),
        ("final_bundle_B_minus_A", ("A", "after", "A"), ("B", "after", "B")),
        ("runtime_only_at_parent730", ("A", "before", "A"), ("B", "before", "B")),
        (
            "learning_B_minus_A_common_B_runtime",
            ("A", "cross_after", "B"),
            ("B", "after", "B"),
        ),
        (
            "learning_B_minus_A_common_A_runtime",
            ("A", "after", "A"),
            ("B", "cross_after", "A"),
        ),
    ]
    for name, left, right in comparisons:
        for game in protocol["evaluation_games"]:
            values = []
            for seed in protocol["eval_seeds"]:
                a = indexed.get((*left, game, seed))
                b = indexed.get((*right, game, seed))
                if a and b:
                    values.append(
                        {
                            "seed": seed,
                            "left_raw": a["raw_best"],
                            "right_raw": b["raw_best"],
                            "raw_delta": (b["raw_best"] or 0) - (a["raw_best"] or 0),
                            "score_delta": b["score"] - a["score"],
                            "left_started": a["behavior"]["started"],
                            "right_started": b["behavior"]["started"],
                        }
                    )
            if values:
                result["pairs"].append(
                    {
                        "comparison": name,
                        "game": game,
                        "count": len(values),
                        "raw_delta_mean": average([x["raw_delta"] for x in values]),
                        "score_delta_mean": average([x["score_delta"] for x in values]),
                        "seeds": values,
                    }
                )
    passive = root / "passive-control/results.json"
    if passive.exists():
        result["passive_control"] = json.loads(passive.read_text())
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT / "runs/ppo-ab-behavior-v1")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = summarize(args.root)
    out = args.out or args.root / "comparison.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(
        json.dumps(
            {
                "path": str(out),
                "arms": {
                    a: {
                        k: d["progress"].get(k)
                        for k in [
                            "status",
                            "phase",
                            "train_round",
                            "sft_step",
                            "ppo_updates",
                            "ppo_optimizer_steps",
                        ]
                    }
                    for a, d in result["arms"].items()
                },
                "groups": [
                    {k: v for k, v in d.items() if k != "episodes"}
                    for d in result["groups"]
                ],
                "pairs": result["pairs"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
