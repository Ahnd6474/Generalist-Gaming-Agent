"""Portable game-cycle configuration, asset validation and analysis."""

from __future__ import annotations

import hashlib
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path

TRAIN_GAMES = [
    "general_pong_v1",
    "general_breakout_v1",
    "general_invaders_v1",
    "general_gravity_v1",
    "general_maze_v1",
    "general_laser_v1",
    "general_memory_v1",
    "general_target_v1",
    "general_dive_v1",
    "general_tower_v2",
    "external_2048_v2",
    "general_mines_v1",
    "off_line",
    "asteroid_capitalist",
    "blarglike",
]


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".partial")
    temp.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temp.replace(path)


def safe_file(root, name):
    p = (Path(root) / name).resolve()
    if not p.is_relative_to(Path(root).resolve()) or not p.is_file():
        raise ValueError("missing/outside runtime: " + name)
    return p


def check_config(cfg):
    if cfg.get('interaction_tools') and (cfg.get('agent_harness')!='tool_contract_v4'
        or cfg.get('preserve_automatic_controllers') is not False
        or cfg.get('action_policy')!='model-owned-actions-v1'):
        raise ValueError('tool learning requires model-owned actions without autonomous game controllers')
    if cfg.get("agent_harness", "legacy") not in {
        "legacy",
        "tool_contract_v1",
        "tool_contract_v2",
        "tool_contract_v3",
        "tool_contract_v4",
    }:
        raise ValueError("unknown model-facing agent harness")
    if cfg.get("training_stage", "sft_ppo") not in {"sft_eval", "sft_ppo", "ppo", "evaluate"}:
        raise ValueError("training_stage must be sft_eval, sft_ppo, ppo, or evaluate")
    if (
        cfg.get("training_stage", "sft_ppo") in {"sft_eval", "sft_ppo"}
        and cfg["warmup_epochs"] < 1
    ):
        raise ValueError("supervised stage requires positive SFT epochs")
    if cfg.get("sft_checkpoint_steps", 10) < 1:
        raise ValueError("SFT checkpoint interval must be positive")
    games = cfg["train_games"]
    if not games or len(games) != len(set(games)):
        raise ValueError("nonempty unique training games required")
    if "cavebots" in games:
        raise ValueError("keep declared held-out Cavebots separate")
    if cfg["require_all_games"] and set(games) != set(TRAIN_GAMES):
        raise ValueError("all15 training games are required; do not silently subset")
    if cfg["group_size"] != 4 or cfg["world_size"] not in {1, 2}:
        raise ValueError("G4 and1/2 GPUs required")
    if len(set(cfg["eval_seeds"])) != len(cfg["eval_seeds"]):
        raise ValueError("duplicate evaluation seeds")
    train_seeds = {cfg["train_seed"] + i for i in range(cfg["cycles"])}
    if train_seeds & set(cfg["eval_seeds"]):
        raise ValueError("train/evaluation seed overlap")
    if not set(games) <= set(cfg["eval_games"]):
        raise ValueError("evaluate every trained game")
    subset = cfg.get("evaluation_subset", cfg["eval_games"])
    if not subset or len(subset) != len(set(subset)) or not set(subset) <= set(cfg["eval_games"]):
        raise ValueError("evaluation subset must be nonempty, unique and declared")
    if cfg.get("training_stage") == "evaluate" and not cfg.get("initial_checkpoint"):
        raise FileNotFoundError("evaluation-only mode requires the actual trained checkpoint")
    if cfg["reference_kind"] not in {"base", "policy71", "checkpoint"}:
        raise ValueError("explicit frozen base, policy71 or checkpoint reference required")
    if cfg["reference_kind"] == "checkpoint" and not (
        cfg.get("reference_checkpoint") and cfg.get("reference_sha256") and cfg.get("reference_policy_version") is not None
    ):
        raise FileNotFoundError("fixed checkpoint reference needs actual weights, digest and policy version")
    if cfg["reference_kind"] == "policy71" and not cfg.get("reference_checkpoint"):
        raise FileNotFoundError("policy71 requires actual weights")
    if cfg["initialization"] not in {"fresh", "checkpoint"}:
        raise ValueError("invalid initialization")
    if cfg["initialization"] == "checkpoint" and not cfg.get("initial_checkpoint"):
        raise FileNotFoundError("initial checkpoint missing; logs are not weights")
    for key in ["learning_rate", "kl_beta", "target_kl", "max_seconds"]:
        if (
            not isinstance(cfg[key], (float, int))
            or not math.isfinite(cfg[key])
            or cfg[key] <= 0
        ):
            raise ValueError("positive finite setting required: " + key)
    if cfg.get("training_stage", "sft_ppo") in {"sft_eval", "sft_ppo"} and (
        not math.isfinite(cfg["warmup_lr"]) or cfg["warmup_lr"] <= 0
    ):
        raise ValueError("SFT learning rate must be positive and finite")
    return cfg


def preflight(runtime, cfg):
    """Fail before model loading if any requested game or score reader is absent."""
    check_config(cfg)
    runtime = Path(runtime).resolve()
    cert = json.loads(
        safe_file(runtime, "runtime-manifest.json").read_text(encoding="utf-8")
    )
    if cert["schema"] != "gga-game-runtime-v1":
        raise ValueError("not a game execution bundle")
    for name, expected in cert["files_sha256"].items():
        if sha(safe_file(runtime, name)) != expected:
            raise ValueError("runtime SHA differs: " + name)
    known = set(cert["available_games"])
    requested = set(cfg["train_games"]) | set(cfg["eval_games"])
    missing = sorted(requested - known)
    if missing:
        raise FileNotFoundError("executable games missing: " + str(missing))
    return {
        "status": "passed",
        "train_games": cfg["train_games"],
        "eval_games": cfg["eval_games"],
        "runtime_manifest_sha256": sha(runtime / "runtime-manifest.json"),
        "files": len(cert["files_sha256"]),
        "assets_are_not_sft_labels": True,
    }


def mixed_order(records, seed):
    """Round-robin games inside the shared update; never finish one game first."""
    import random

    rng = random.Random(seed)
    groups = defaultdict(list)
    for i, record in enumerate(records):
        groups[record["game"]].append(i)
    for values in groups.values():
        rng.shuffle(values)
    keys = sorted(groups)
    result = []
    while any(groups.values()):
        rng.shuffle(keys)
        for key in keys:
            if groups[key]:
                result.append(groups[key].pop())
    return result


def check_group(rows, game, seed):
    if len(rows) != 4 or {r["candidate"] for r in rows} != set(range(4)):
        raise ValueError("missing/duplicate candidates")
    if any(r["game"] != game or r["seed"] != seed for r in rows):
        raise ValueError("cross-game candidate comparison forbidden")
    if any(r["initial_fingerprint"] != rows[0]["initial_fingerprint"] for r in rows):
        return False, "unmatched native initial state"
    if any(not r.get("valid") for r in rows):
        return False, "invalid episode or reward ledger"
    return True, None


def select_experience(samples, eligible, limit, seed):
    """Bound update compute while preserving all stored experience and roles.

    Returns inverse inclusion probabilities for the role-stratified subsample.
    Native rewards and actual behavior log-probabilities are never rewritten.
    """
    import random

    groups = defaultdict(list)
    for sample in samples:
        if sample.id in eligible:
            groups[sample.role].append(sample)
    if limit < len(groups):
        raise ValueError("response limit must cover every observed role")
    total = sum(map(len, groups.values()))
    if total <= limit:
        return [(sample, 1.0) for pool in groups.values() for sample in pool]
    quotas = {role: 1 for role in groups}
    while sum(quotas.values()) < limit:
        role = max(groups, key=lambda r: (len(groups[r]) - quotas[r], r))
        quotas[role] += 1
    rng = random.Random(seed)
    result = []
    for role in sorted(groups):
        pool = list(groups[role])
        rng.shuffle(pool)
        count = quotas[role]
        result.extend((sample, len(pool) / count) for sample in pool[:count])
    return result


def episode_metrics(folder):
    from action_audit import summarize

    folder = Path(folder)
    ep = json.loads((folder / "episode.json").read_text(encoding="utf-8"))
    rows = [
        json.loads(line)
        for line in (folder / "transitions.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    calls = [call for row in rows for call in row.get("calls", [])]
    tools, roles = Counter(), Counter()
    for call in calls:
        roles[call.get("role", "?")] += 1
        try:
            value = json.loads(call["response"]["choices"][0]["message"]["content"])
        except (ValueError, KeyError, TypeError):
            tools["unparsed"] += 1
            continue
        if value.get("op") == "tool":
            tools[str(value.get("name"))] += 1
        elif value.get("op") == "call":
            tools["subagent:" + str(value.get("agent"))] += 1
    latencies = sorted(c.get("latency_s", 0) for c in calls)
    last = rows[-1].get("reading_after", {}).get("details", {}) if rows else {}
    return {
        "game": ep["game"],
        "seed": ep["seed"],
        "policy_version": ep["policy_version"],
        "status": ep["status"],
        "raw_score": ep.get("raw_best"),
        "normalized_score": ep.get("objective_score", ep.get("score")),
        "started": ep.get("first_playing_observation_s") is not None,
        "started_s": ep.get("first_playing_observation_s"),
        "tools": dict(tools),
        "roles": dict(roles),
        "model_calls": len(calls),
        "action_audit": summarize(rows),
        "decision_steps": len(rows),
        "action_counts": dict(
            Counter(r.get("action", {}).get("tool", "unknown") for r in rows)
        ),
        "non_skip_steps": sum(
            r.get("action", {}).get("tool") not in {None, "skip"}
            and r.get("execution", {}).get("ok", False)
            for r in rows
        ),
        "valid_action_steps": sum(
            r.get("trace", {}).get("status") == "complete"
            and r.get("execution", {}).get("ok", False)
            for r in rows
        ),
        "fallback_steps": sum(
            r.get("trace", {}).get("status") == "fallback" for r in rows
        ),
        "fallback_errors": dict(
            Counter(
                str(r.get("trace", {}).get("error", "unknown"))[:300]
                for r in rows
                if r.get("trace", {}).get("status") == "fallback"
            )
        ),
        "tokens": ep.get("tokens", 0),
        "latency_mean_s": statistics.mean(latencies) if latencies else None,
        "latency_p95_s": latencies[
            min(len(latencies) - 1, math.ceil(len(latencies) * 0.95) - 1)
        ]
        if latencies
        else None,
        "repeated_steps": sum(r.get("repeat_count", 0) >= 3 for r in rows),
        "rejected_inputs": sum(
            not r.get("execution", {}).get("ok", False)
            and not str(r.get("execution", {}).get("error", "")).startswith(
                "episode-ended"
            )
            for r in rows
        ),
        "last_details": {k: v for k, v in last.items() if k != "private_delta"},
        "preview_images": [
            r["observation"]["image"]
            for r in rows[:: max(1, len(rows) // 8)]
            if r.get("observation", {}).get("image")
        ][:8],
        "folder": str(folder),
        "reward_valid": ep.get("mc_reward_validity", {}).get("valid", ep.get("delta_ppo", {}).get("valid", True)),
        "reward_validity": ep.get("mc_reward_validity"),
        "legacy_delta_valid": ep.get("delta_ppo", {}).get("valid", True),
    }


def write_evaluation(out, rows, label="지도학습 후"):
    """A standalone measured result, never a fabricated before/after comparison."""
    import html

    root = Path(out).resolve()
    lines = [
        "# " + label + " 실제 게임 평가",
        "",
        "학습 전 점수와의 비교가 없는 단일 평가다. 공식 Kaggle 점수가 아니다.",
        "",
        "| 게임 | 원점수 | 시작 성공 | 유효 행동 | 비-skip | fallback |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for game in sorted({r["game"] for r in rows}):
        group = [r for r in rows if r["game"] == game]
        lines.append(
            f"| {game} | {[r['raw_score'] for r in group]} | {sum(r['started'] for r in group)}/{len(group)} | "
            f"{sum(r.get('valid_action_steps', 0) for r in group)} | {sum(r.get('non_skip_steps', 0) for r in group)} | {sum(r.get('fallback_steps', 0) for r in group)} |"
        )
    dump(
        root / "evaluation.json",
        {
            "label": label,
            "episodes": rows,
            "comparison_available": False,
            "official_kaggle_score": False,
        },
    )
    (root / "analysis.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    body = [
        "<!doctype html><meta charset='utf-8'><title>SFT 평가</title><style>body{font:16px sans-serif;margin:30px}pre{white-space:pre-wrap}img{max-width:220px;margin:4px}</style>",
        "<pre>" + html.escape("\n".join(lines)) + "</pre>",
    ]
    for row in rows:
        body.append(
            "<details><summary>"
            + html.escape(f"{row['game']} seed={row['seed']} score={row['raw_score']}")
            + "</summary><pre>"
            + html.escape(
                json.dumps(
                    {
                        k: v
                        for k, v in row.items()
                        if k not in {"preview_images", "folder"}
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
            + "</pre>"
        )
        for name in row.get("preview_images", []):
            path = (Path(row["folder"]) / name).resolve()
            if path.is_relative_to(root) and path.is_file():
                body.append(
                    '<img loading="lazy" src="'
                    + html.escape(path.relative_to(root).as_posix(), quote=True)
                    + '">'
                )
        body.append("</details>")
    (root / "analysis.html").write_text("\n".join(body), encoding="utf-8")
    from action_audit import analyze, write_report

    if any(root.rglob("transitions.jsonl")):
        write_report(root / "action-audit", analyze(root))


def compare(before, after):
    b = {(r["game"], r["seed"]): r for r in before}
    a = {(r["game"], r["seed"]): r for r in after}
    if len(a) != len(after) or len(b) != len(before) or a.keys() != b.keys():
        raise ValueError("before/after games and seeds must match exactly")
    output = []
    for game in sorted({k[0] for k in b}):
        keys = sorted(k for k in b if k[0] == game)
        left, right = [b[k] for k in keys], [a[k] for k in keys]
        valid = all(
            r["status"] == "complete" and r.get("reward_valid", True)
            for r in left + right
        )
        mean = lambda values: statistics.mean(values)
        delta = (
            mean([r["normalized_score"] or 0 for r in right])
            - mean([r["normalized_score"] or 0 for r in left])
            if valid
            else None
        )
        output.append(
            {
                "game": game,
                "seeds": [k[1] for k in keys],
                "before_raw": [r["raw_score"] for r in left],
                "after_raw": [r["raw_score"] for r in right],
                "normalized_delta": delta,
                "valid_comparison": valid,
                "before_started": sum(r["started"] for r in left),
                "after_started": sum(r["started"] for r in right),
                "before_details": [r["last_details"] for r in left],
                "after_details": [r["last_details"] for r in right],
                "before_repeated_steps": sum(r["repeated_steps"] for r in left),
                "after_repeated_steps": sum(r["repeated_steps"] for r in right),
            }
        )
    return output


def write_analysis(out, before, after, *, labels=("학습 전", "학습 후")):
    result = compare(before, after)
    dump(
        Path(out) / "comparison.json",
        {
            "games": result,
            "before": before,
            "after": after,
            "official_kaggle_score": False,
        },
    )
    lines = [
        "# 실제 게임 전후 평가",
        "",
        "동일 게임·평가 시드·실시간 예산의 소규모 자체 평가다. 공식 Kaggle 점수가 아니다.",
        "",
        "| 게임 | 전 원점수 | 후 원점수 | 정규화 변화 | 시작 전/후 |",
        "|---|---|---|---:|---|",
    ]
    for r in result:
        change = (
            f"{r['normalized_delta']:+.6f}"
            if r["valid_comparison"]
            else "무효/분석 필요"
        )
        lines.append(
            f"| {r['game']} | {r['before_raw']} | {r['after_raw']} | {change} | {r['before_started']}/{r['after_started']} |"
        )
    lines += [
        "",
        "comparison.json과 각 episode의 transitions.jsonl에서 실제 입력·도구 호출·반환·점수 변화·생존·반복 행동·지연을 확인한다. preview_images는 그 episode의 저장된 원본 관측이다. 무효 보상 판은 개선으로 집계하지 않는다.",
    ]
    (Path(out) / "analysis.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    import html

    body = [
        "<!doctype html><meta charset='utf-8'><title>실제 게임 전후 분석</title><style>body{font:16px sans-serif;max-width:1400px;margin:32px auto}table{border-collapse:collapse}td,th{border:1px solid #bbb;padding:8px}img{max-width:200px;max-height:230px;margin:4px}pre{white-space:pre-wrap}</style><h1>실제 게임 전후 평가</h1><p>동일한 게임·평가 시드의 자체 실시간 비교. 공식 Kaggle 점수가 아닙니다.</p><table><tr><th>게임</th><th>전</th><th>후</th><th>정규화 변화</th></tr>"
    ]
    for r in result:
        body.append(
            "<tr>"
            + "".join(
                "<td>" + html.escape(str(v)) + "</td>"
                for v in [
                    r["game"],
                    r["before_raw"],
                    r["after_raw"],
                    r["normalized_delta"],
                ]
            )
            + "</tr>"
        )
    body.append("</table>")
    root = Path(out).resolve()
    for phase, rows in zip(labels,(before,after)):
        body.append("<h2>" + phase + "</h2>")
        for row in rows:
            body.append(
                "<details><summary>"
                + html.escape(
                    f"{row['game']} seed={row['seed']} score={row['raw_score']}"
                )
                + "</summary><pre>"
                + html.escape(
                    json.dumps(
                        {
                            k: row.get(k)
                            for k in [
                                "started_s",
                                "last_details",
                                "tools",
                                "roles",
                                "repeated_steps",
                                "rejected_inputs",
                                "latency_mean_s",
                                "latency_p95_s",
                            ]
                        },
                        ensure_ascii=False,
                        indent=2,
                    )
                )
                + "</pre>"
            )
            for name in row.get("preview_images", []):
                p = (Path(row["folder"]) / name).resolve()
                if p.is_relative_to(root) and p.is_file():
                    body.append(
                        '<img loading="lazy" src="'
                        + html.escape(p.relative_to(root).as_posix(), quote=True)
                        + '">'
                    )
            body.append("</details>")
    (root / "analysis.html").write_text("\n".join(body), encoding="utf-8")
    return result
