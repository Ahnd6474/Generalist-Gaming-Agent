"""Paired frozen-Qwen replay of role prompts on recorded public-game requests."""

from __future__ import annotations

import argparse
import base64
import copy
import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "generalist-gaming-agent")]
from gga.protocol import validate

from submission.delegation_prompts import (
    PROMPT_VERSION,
    allowed_operations,
    build_role_prompt,
    role_instruction,
)
from submission.graph_interface import structured_response
from training.graph_workflow import append, dump
from training.joint_policy import JointQwenPolicy, parameter_digest


def reconstruct(folder, call):
    messages = copy.deepcopy(call["messages"])
    images = iter(call["images"])
    for message in messages:
        if message["role"] != "user":
            continue
        parts = message["content"].split("<image>")
        content = []
        for i, part in enumerate(parts):
            if part:
                content.extend(
                    {"type": "text", "text": line} for line in part.splitlines() if line
                )
            if i < len(parts) - 1:
                image = (folder / next(images)).resolve()
                if not image.is_relative_to(folder.resolve()):
                    raise ValueError("image outside recorded episode")
                content.append(
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": "data:image/jpeg;base64,"
                            + base64.b64encode(image.read_bytes()).decode()
                        },
                    }
                )
        message["content"] = content
    return {
        "model": "Qwen/Qwen3.5-4B",
        "messages": messages,
        "max_tokens": 96,
        "chat_template_kwargs": {"enable_thinking": False},
        "metadata": {"agent_role": call["role"]},
    }


def contract_data(request):
    text = request["messages"][1]["content"][-1]["text"]
    return json.loads(text.rsplit("\n", 1)[-1])


def upgrade(request, event):
    value = copy.deepcopy(request)
    old = value["messages"][0]["content"]
    callees = json.loads(
        re.search(r"^Allowed callees: (.*)\.$", old, re.MULTILINE).group(1)
    )
    tools = (
        json.loads(old.split("Available GAME tools:\n", 1)[1])
        if "Available GAME tools:\n" in old
        else []
    )
    role = value["metadata"]["agent_role"]
    value["messages"][0]["content"] = build_role_prompt(role, callees, tools)
    last = value["messages"][1]["content"][-1]
    data = json.loads(last["text"])
    data.update(
        frame_id=event["frame_id"],
        parent_frame_id=event["parent_id"],
        allowed_operations=allowed_operations(role, callees),
        allowed_callees=callees,
        role_instruction=role_instruction(role),
        output_format='JSON only; first characters must be {"op":. No prose or reasoning.',
    )
    last["text"] = json.dumps(data, ensure_ascii=False)
    value["metadata"].update(
        prompt_version=PROMPT_VERSION, frame_id=str(event["frame_id"])
    )
    return value, callees, tools


def panel(source):
    pools = defaultdict(list)
    children = []
    for folder in sorted(source.glob("train-*")):
        for line in (folder / "transitions.jsonl").read_text().splitlines():
            t = json.loads(line)
            events = {e["sample_id"]: e for e in t["trace"]["events"]}
            for call in t["calls"]:
                event = events[call["sample_id"]]
                case = {
                    "id": f"{folder.name}-{t['step']}-{call['sample_id']}",
                    "folder": folder,
                    "call": call,
                    "event": event,
                    "game": folder.name.split("-")[2],
                }
                if call["role"] != "main":
                    children.append(case)
                    continue
                try:
                    response = structured_response(call["response"])
                except (ValueError, TypeError):
                    # Malformed historical replies are not main-return cases or
                    # valid-action controls. Do not abort panel construction.
                    continue
                op = response.get("op", "act" if "tool" in response else None)
                if op == "return":
                    pools[(case["game"], "historical_main_return")].append(case)
                elif op == "act" and t["trace"]["status"] == "complete":
                    pools[(case["game"], "historical_valid_action")].append(case)
                context = json.loads(call["messages"][1]["content"].rsplit("\n", 1)[-1])
                if context.get("returned_results"):
                    pools[(case["game"], "after_subagent_reply")].append(case)
    rng = random.Random(20261211)
    chosen = []
    seen = set()
    for category, n in [
        ("historical_main_return", 8),
        ("historical_valid_action", 4),
        ("after_subagent_reply", 2),
    ]:
        for game in sorted({k[0] for k in pools}):
            candidates = [c for c in pools[(game, category)] if c["id"] not in seen]
            for c in rng.sample(candidates, min(n, len(candidates))):
                chosen.append({**c, "category": category})
                seen.add(c["id"])
    for c in children:
        chosen.append({**c, "category": "subagent_control"})
    return chosen


def classify(response, request, callees, tools):
    role = request["metadata"]["agent_role"]
    try:
        value = structured_response(response)
        op = value.get("op", "act" if "tool" in value else None)
        if op not in allowed_operations(role, callees):
            return {
                "valid": False,
                "op": op,
                "reason": "main_return"
                if role == "main" and op == "return"
                else "role_operation",
            }
        if op == "act":
            tool = value.get("tool")
            if tool not in {t["name"] for t in tools}:
                raise ValueError("unavailable tool")
            first = request["messages"][1]["content"][0]["text"]
            game = json.JSONDecoder().raw_decode(first)[0]["game"]
            validate(tool, value.get("params", {}), game["width"], game["height"])
        elif op == "call":
            if (
                value.get("agent") not in callees
                or not isinstance(value.get("task"), str)
                or not value["task"].strip()
            ):
                raise ValueError("invalid sub-agent call")
            if not isinstance(value.get("context", {}), dict):
                raise ValueError("invalid call context")
        elif not isinstance(value.get("result"), dict):
            raise ValueError("invalid sub-agent result")
        return {"valid": True, "op": op, "tool": value.get("tool")}
    except (ValueError, TypeError, KeyError, AttributeError) as exc:
        return {"valid": False, "op": None, "reason": str(exc)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--source", type=Path, default=ROOT / "runs/joint-official-main-v1")
    p.add_argument(
        "--checkpoint", type=Path, default=ROOT / "runs/joint-official-main-v1/final"
    )
    args = p.parse_args()
    cases = panel(args.source)
    args.out.mkdir(parents=True, exist_ok=False)
    import torch

    torch.cuda.set_per_process_memory_fraction(0.43)
    policy = JointQwenPolicy(
        ROOT / ".tools/models/Qwen3.5-4B", temperature=0.6, max_pixels=65536, rank=8
    )
    policy.restore(args.checkpoint)
    before = parameter_digest(policy.model)
    dump(
        args.out / "manifest.json",
        {
            "selection_seed": 20261211,
            "cases": [
                {k: str(c[k]) for k in ["id", "folder", "category", "game"]}
                for c in cases
            ],
            "checkpoint": str(args.checkpoint),
            "policy_version": policy.version,
            "trainable_sha256": before,
            "temperature": 0.6,
            "max_tokens": 96,
            "prompt_version": PROMPT_VERSION,
            "note": "Paired replay of recorded requests, not a gameplay score or an unseen test.",
            "source_sha256": {
                f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest()
                for f in [
                    "submission/delegation.py",
                    "submission/delegation_prompts.py",
                ]
            },
        },
    )
    # Compile once outside the measured panel; no optimizer updates.
    warm = reconstruct(cases[0]["folder"], cases[0]["call"])
    policy.complete(warm)
    policy.samples.clear()
    policy.calls = []
    results = []
    for i, case in enumerate(cases):
        old = reconstruct(case["folder"], case["call"])
        new, callees, tools = upgrade(old, case["event"])
        pair = {}
        for variant, request in (
            [("v1", old), ("v2", new)] if i % 2 == 0 else [("v2", new), ("v1", old)]
        ):
            torch.manual_seed(17000 + i)
            torch.cuda.manual_seed_all(17000 + i)
            policy.calls = []
            response = policy.complete(request)
            result = classify(response, request, callees, tools)
            pair[variant] = {
                **result,
                "response": response,
                "latency_s": policy.calls[-1]["latency_s"],
            }
            policy.samples.clear()
            policy.calls = []
        record = {
            "case": case["id"],
            "role": case["call"]["role"],
            "category": case["category"],
            "game": case["game"],
            "after_subagent": bool(contract_data(old).get("returned_results")),
            **pair,
        }
        results.append(record)
        append(args.out / "paired.jsonl", record)
        print(
            "PROMPT_PAIR",
            i + 1,
            len(cases),
            record["role"],
            pair["v1"].get("op"),
            pair["v2"].get("op"),
            flush=True,
        )
    after = parameter_digest(policy.model)
    assert before == after
    report = {
        "cases": len(results),
        "policy_version": policy.version,
        "weights_unchanged": True,
        "variants": {},
    }
    for variant in ["v1", "v2"]:
        main_rows = [x for x in results if x["role"] == "main"]
        child_rows = [x for x in results if x["role"] != "main"]
        report["variants"][variant] = {
            "main_cases": len(main_rows),
            "main_return_errors": sum(
                x[variant].get("reason") == "main_return" for x in main_rows
            ),
            "main_valid_outputs": sum(x[variant]["valid"] for x in main_rows),
            "main_operations": dict(Counter(x[variant].get("op") for x in main_rows)),
            "main_skip_outputs": sum(
                x[variant].get("tool") == "skip" for x in main_rows
            ),
            "child_cases": len(child_rows),
            "child_valid_outputs": sum(x[variant]["valid"] for x in child_rows),
            "child_return_outputs": sum(
                x[variant].get("op") == "return" for x in child_rows
            ),
            "invalid_reasons": dict(
                Counter(
                    x[variant].get("reason") for x in results if not x[variant]["valid"]
                )
            ),
            "post_child_main_return_errors": sum(
                x["after_subagent"] and x[variant].get("reason") == "main_return"
                for x in main_rows
            ),
        }
    dump(args.out / "report.json", report)
    print("PROMPT_COMPLETE", json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
