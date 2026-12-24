"""Read-only attribution of physical skips from saved public/native traces.

Unknown evidence stays unknown. A source tag, parsed reply or tool event is
required before attributing a skip to the model or a host mechanism.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


def parsed_reply(call):
    try:
        response = call["response"]
        choices = response["choices"]
        if len(choices) != 1 or choices[0].get("finish_reason") in {
            "length",
            "content_filter",
        }:
            return None
        message = choices[0]["message"]
        functions = message.get("tool_calls")
        if functions:
            if len(functions) != 1:
                return None
            function = functions[0]["function"]
            return {
                "op": "tool",
                "name": function["name"],
                "args": json.loads(function["arguments"]),
            }
        text = message["content"].strip()
        if text.startswith("<think>"):
            if "</think>" not in text:
                return None
            text = text.split("</think>", 1)[1].strip()
        if text.startswith("```"):
            lines = text.splitlines()
            if lines[0].lower() not in {"```", "```json"} or lines[-1] != "```":
                return None
            text = "\n".join(lines[1:-1])
        value = json.loads(text)
        json.dumps(value, allow_nan=False)
        return value if isinstance(value, dict) else None
    except (ValueError, KeyError, TypeError, AttributeError):
        return None


def classify_step(row):
    action = row.get("action", {})
    meta = action.get("meta", {})
    trace = row.get("trace") or meta.get("delegation", {})
    execution = row.get("execution", {})
    source = meta.get("source", "")
    events = trace.get("events", [])
    value = {
        "source": source,
        "category": "unknown",
        "reason": "insufficient trace evidence",
    }
    if (
        row.get("reward_source") == "unexecuted"
        or str(execution.get("error", "")).startswith("episode-ended")
        or source == "native_terminal_gap"
    ):
        return {
            **value,
            "category": "unexecuted",
            "reason": execution.get("error", source),
        }
    if action.get("tool") != "skip":
        return {
            **value,
            "category": "input" if execution.get("ok") else "rejected_input",
            "reason": action.get("tool", "unknown"),
        }
    if trace.get("status") == "fallback" or "fallback" in source:
        return {
            **value,
            "category": "runtime_fallback",
            "reason": trace.get("error", meta.get("error", "unknown")),
        }
    if source == "host_tool_duplicate_read_yield":
        return {
            **value,
            "category": "repeated_inspection",
            "reason": "duplicate vision yielded instead of a physical action",
        }
    if source == "planning_yield" or trace.get("deferred_pointer"):
        return {
            **value,
            "category": "pointer_refresh",
            "reason": "model pointing request deferred to the next public observation",
        }
    if source in {
        "host_tool_object_lost",
        "host_tool_object_not_actionable",
        "host_tool_maze_lost",
    }:
        return {**value, "category": "grounding_refused", "reason": source}
    if source in {"host_tool_wait", "host_tool_track_wait", "host_tool_maze_wait"}:
        return {**value, "category": "tool_wait", "reason": source}
    if source == "host_tool_experiment_wait":
        return {**value, "category": "experiment_wait", "reason": "bounded observation after an actor-defined primitive"}
    if source in {
        "host_tool_track_yield",
        "host_tool_maze_yield",
        "host_tool_object_yield",
    }:
        return {**value, "category": "tool_handoff", "reason": source}
    skill = meta.get("visual_skill", "")
    if skill.startswith("wait_for_"):
        return {**value, "category": "visual_wait", "reason": skill}
    for event in reversed(events):
        result = event.get("tool_result") or {}
        if result.get("status") == "already_inspected":
            return {
                **value,
                "category": "repeated_inspection",
                "reason": "tool event reports an already-inspected observation",
            }
    calls = row.get("calls", [])
    if calls:
        choice = parsed_reply(calls[-1])
        if choice and (
            (choice.get("op") == "tool" and choice.get("name") == "skip")
            or (choice.get("tool") == "skip" and choice.get("op", "act") == "act")
        ):
            return {
                **value,
                "category": "model_skip",
                "reason": "last raw model reply explicitly requested skip",
            }
    # New runtime annotations are useful for zero-call host-service steps; old
    # rows with no source/reply remain unknown rather than being guessed.
    recorded = meta.get("action_origin", {})
    if recorded.get("category") in {
        "model_skip",
        "tool_wait",
        "tool_handoff",
        "repeated_inspection",
        "pointer_refresh",
        "visual_wait",
        "grounding_refused",
        "experiment_wait",
    }:
        return {**value, **recorded}
    return value


def summarize(rows):
    causes, sources, errors, choices = Counter(), Counter(), Counter(), Counter()
    examples = defaultdict(list)
    seen_menu = False
    began_playing = bool(
        rows and rows[0].get("reading_before", {}).get("state") == "playing"
    )
    menu_exit = False
    first_input = None
    repeated_reads = 0
    max_read_chain = 0
    read_chain = 0
    accepted_inputs = 0
    truncated_calls = 0
    observation_echoes = 0
    for index, row in enumerate(rows):
        attribution = classify_step(row)
        category = attribution["category"]
        causes[category] += 1
        sources[attribution["source"] or "missing"] += 1
        before, after = row.get("reading_before", {}), row.get("reading_after", {})
        seen_menu |= before.get("state") == "menu" or after.get("state") == "menu"
        menu_exit |= before.get("state") == "menu" and after.get("state") in {
            "playing",
            "terminal",
        }
        if category == "input":
            accepted_inputs += 1
            first_input = (
                first_input if first_input is not None else row.get("elapsed_s", index)
            )
        if category == "runtime_fallback":
            errors[attribution["reason"]] += 1
        for call in row.get("calls", []):
            raw_choices = (call.get("response") or {}).get("choices", [])
            raw_choice = raw_choices[0] if len(raw_choices) == 1 else {}
            raw_content = raw_choice.get("message", {}).get("content", "")
            truncated_calls += raw_choice.get("finish_reason") == "length"
            observation_echoes += isinstance(
                raw_content, str
            ) and raw_content.lstrip().startswith(('{"game":', '{"game" :'))
            reply = parsed_reply(call)
            name = (
                (
                    reply.get(
                        "name",
                        reply.get("tool", reply.get("agent", reply.get("op", "?"))),
                    )
                )
                if reply
                else "unparsed"
            )
            choices[str(name)] += 1
            read_only = bool(
                reply
                and reply.get("op") == "tool"
                and (
                    name in {"vision", "crop", "help", "effect"}
                    or name == "notes"
                    and "value" not in reply.get("args", {})
                )
            )
            read_chain = read_chain + 1 if read_only else 0
            max_read_chain = max(max_read_chain, read_chain)
        repeated_reads += sum(
            bool((e.get("tool_result") or {}).get("cache_hit"))
            for e in row.get("trace", {}).get("events", [])
        )
        if len(examples[category]) < 3:
            examples[category].append(
                {
                    "step": row.get("step", index),
                    "source": attribution["source"],
                    "reason": attribution["reason"],
                    "menu_before": before.get("state") == "menu",
                    "action": row.get("action"),
                    "last_model_reply": parsed_reply(row["calls"][-1])
                    if row.get("calls")
                    else None,
                }
            )
    return {
        "decisions": len(rows),
        "categories": dict(causes),
        "sources": dict(sources),
        "fallback_errors": dict(errors),
        "model_choices": dict(choices),
        "accepted_non_skip_inputs": accepted_inputs,
        "truncated_calls": truncated_calls,
        "observation_echo_calls": observation_echoes,
        "first_accepted_non_skip_s": first_input,
        "already_playing_initially": began_playing,
        "menu_observed": seen_menu,
        "observed_menu_exit": menu_exit,
        "max_consecutive_read_calls": max_read_chain,
        "cached_read_repeats": repeated_reads,
        "examples": dict(examples),
        "official_kaggle_score": False,
    }


def analyze(root, *, phase=None, include_partial=False):
    root = Path(root)
    episodes = []
    for path in sorted(root.rglob("transitions.jsonl")):
        if phase and not path.parent.name.startswith(phase + "-"):
            continue
        ep_path = path.parent / "episode.json"
        if not ep_path.is_file():
            if not include_partial:
                continue
            metadata = {"status": "partial"}
        else:
            metadata = json.loads(ep_path.read_text(encoding="utf-8"))
            if metadata.get("status") != "complete" and not include_partial:
                continue
        rows = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        episodes.append(
            {
                "game": metadata.get("game", "unknown"),
                "seed": metadata.get("seed"),
                "status": metadata.get("status"),
                "folder": str(path.parent),
                **summarize(rows),
            }
        )
    if not episodes:
        raise FileNotFoundError(
            "no matching complete transitions.jsonl episodes; choose the actual gameplay output directory"
        )
    return {
        "source": str(root.resolve()),
        "phase": phase,
        "episodes": episodes,
        "skip_categories": dict(
            sum(
                (
                    Counter(
                        {
                            k: v
                            for k, v in e["categories"].items()
                            if k not in {"input", "rejected_input", "unexecuted"}
                        }
                    )
                    for e in episodes
                ),
                Counter(),
            )
        ),
        "episodes_count": len(episodes),
        "official_kaggle_score": False,
        "classification": "source tags, actual tool events and raw model replies; insufficient evidence stays unknown",
    }


def write_report(out, result):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "skip-audit.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    lines = [
        "# Skip 원인 분석",
        "",
        "실제 trace 근거로 분류한다. unknown은 모델 선택으로 간주하지 않는다.",
        "",
        "| 게임 | 모델 skip | 도구 대기/인계 | 반복 조회 | 포인터 갱신 | 시각 대기/거부 | fallback | unknown | 메뉴→플레이 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    grouped = defaultdict(list)
    for episode in result["episodes"]:
        grouped[episode["game"]].append(episode)
    for game, episodes in sorted(grouped.items()):
        counts = sum((Counter(e["categories"]) for e in episodes), Counter())
        lines.append(
            f"| {game} | {counts['model_skip']} | {counts['tool_wait'] + counts['tool_handoff']} | {counts['repeated_inspection']} | {counts['pointer_refresh']} | {counts['visual_wait'] + counts['grounding_refused']} | {counts['runtime_fallback']} | {counts['unknown']} | {sum(e['observed_menu_exit'] for e in episodes)}/{sum(e['menu_observed'] for e in episodes)} |"
        )
    (out / "skip-audit.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out / "skip-audit.md"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--phase")
    parser.add_argument("--include-partial", action="store_true")
    args = parser.parse_args()
    result = analyze(
        args.source, phase=args.phase, include_partial=args.include_partial
    )
    print(write_report(args.out, result).read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
