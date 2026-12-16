"""Tool curriculum from public success snapshots and actual replayed host-tool results.

These are counterfactual decision pairs, NOT newly collected tool-success games.
Native teacher actions provide continuation labels; host results are recomputed.
Evaluation trajectories and seeds are never read.
"""

from __future__ import annotations

import argparse
import collections
import copy
import hashlib
import json
import random
from pathlib import Path

from gga.protocol import Action, tools

from submission.llm_interface import LLMConfig
from submission.public_tools import PublicToolbox
from training import ROOT
from training.graph_workflow import dump, sft_request
from training.prepare_behavior_compat import observation
from training.tool_agent import ToolDelegatingAgent


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def lines(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines()]


def scene(root, row):
    value = json.loads(row["messages"][1]["content"].splitlines()[0])
    obs = observation((root / row["images"][0]).read_bytes(), value["game"])
    for key in [
        "elapsed_s",
        "frame",
        "held",
        "program",
        "program_left_s",
        "last_action",
    ]:
        if key in value:
            setattr(obs, key, copy.deepcopy(value[key]))
    return obs, value


def setup(obs, state):
    agent = ToolDelegatingAgent(object(), LLMConfig(model="Qwen/Qwen3.5-4B"))
    agent._reset()
    agent._begin_step(obs)
    agent.decision_id = 1
    agent.stack[0].memory = state.get("memory", "")
    agent.recent.extend(
        copy.deepcopy(state.get("recent_requests_not_confirmed_execution", []))
    )
    agent.toolbox.observe(obs)
    # Old teacher advice is NOT copied into tool-use examples: the student must
    # use the visible image / computed tool result, not a hidden action hint.
    return agent


def build(source, out, limit=12):
    original = json.loads((source / "manifest.json").read_text())
    for rel, sha in original["files_sha256"].items():
        if digest(source / rel) != sha:
            raise ValueError("success data changed: " + rel)
    out.mkdir(parents=True, exist_ok=False)
    cases = {"train": [], "validation": []}
    counts, audits = collections.Counter(), collections.Counter()
    unique = set()
    for split, split_rows in cases.items():
        values = lines(source / (split + ".jsonl"))
        mains = [
            r for r in values if r["role"] == "main" and r["target"]["op"] == "act"
        ]
        all_by = {
            (r["game"], r["source"]["seed"], r["source"]["decision"]): r for r in mains
        }
        grouped = collections.defaultdict(list)
        for r in mains:
            grouped[(r["game"], r["source"]["seed"])].append(r)
        chosen = []
        for key, group in sorted(grouped.items()):
            group.sort(key=lambda r: (r["source"]["decision"], r["id"]))
            # Include startup, point / sequence / wait diversity, and later states.
            picked = {r["id"]: r for r in group[:2]}
            for tool in ["click", "move", "sequence", "skip", "press_key"]:
                pool = [r for r in group if r["target"]["tool"] == tool]
                random.Random(str(key) + tool).shuffle(pool)
                for r in pool[:3]:
                    picked[r["id"]] = r
            rest = list(group)
            random.Random(str(key)).shuffle(rest)
            for r in rest:
                if len(picked) >= limit:
                    break
                picked[r["id"]] = r
            chosen.extend(list(picked.values())[:limit])

        def emit(
            agent,
            obs,
            row,
            kind,
            target,
            proof=None,
            *,
            split=split,
            split_rows=split_rows,
        ):
            target = copy.deepcopy(target)
            target.pop("memory", None)
            request = agent.build_agent_request(
                obs, tools(obs.info["width"], obs.info["height"]), agent.stack[-1], 0
            )
            packed = sft_request(out, request)
            ident = hashlib.sha256(
                json.dumps([row["id"], kind, target], sort_keys=True).encode()
            ).hexdigest()
            if ident in unique:
                return
            unique.add(ident)
            record = {
                **packed,
                "id": ident,
                "role": agent.stack[-1].agent,
                "game": row["game"],
                "split": split,
                "kind": kind,
                "target": target,
                "points": [],
                "source": {
                    "seed": row["source"]["seed"],
                    "decision": row["source"]["decision"],
                    "source_row": row["id"],
                    "source_manifest_sha256": digest(source / "manifest.json"),
                    "method": "public snapshot + actual host-tool replay; not an executed counterfactual native success",
                },
                "verification": proof or {"public_request": True},
            }
            split_rows.append(record)
            counts[(split, kind)] += 1

        def returned(agent, name, result):
            agent._tool_return(agent.stack[-1], name, result)
            agent.last_trace = {"events": [{"operation": "tool"}]}
            return agent

        for row in chosen:
            obs, state = scene(source, row)
            target = copy.deepcopy(row["target"])
            target.pop("memory", None)
            a = setup(obs, state)
            primary = False
            # All requests are real tool inputs; failures are deliberately supplied
            # at the interface, not falsely labelled as native failed games.
            for kind, name, args, corrected in [
                (
                    "recover_schema",
                    "vision",
                    {"query": "target"},
                    {"op": "tool", "name": "vision", "args": {}},
                ),
                (
                    "recover_missing_object",
                    "object_action",
                    {"object_id": "expired-o0", "mode": "click"},
                    {"op": "tool", "name": "vision", "args": {}},
                ),
            ]:
                b = setup(obs, state)
                try:
                    result, physical = b.toolbox.call(name, args, obs)
                except (ValueError, TypeError) as exc:
                    result, physical = (
                        {"status": "tool_error", "error": str(exc)[:180]},
                        None,
                    )
                assert physical is None
                emit(
                    returned(b, name, result),
                    obs,
                    row,
                    kind,
                    corrected,
                    {"replayed_tool_result": result, "interface_error_injected": True},
                )
            # Vision is warranted only when it can localize the labelled object.
            if target["tool"] in {"click", "move"}:
                params = target["params"]
                if "x" in params and "y" in params:
                    candidates = [
                        o
                        for o in a.toolbox.objects
                        if o["box"][0] <= params["x"] <= o["box"][2]
                        and o["box"][1] <= params["y"] <= o["box"][3]
                    ]
                    if candidates:
                        obj = min(
                            candidates,
                            key=lambda o: (
                                (o["box"][2] - o["box"][0])
                                * (o["box"][3] - o["box"][1])
                            ),
                        )
                        primary = True
                        emit(
                            a,
                            obs,
                            row,
                            "vision_call",
                            {"op": "tool", "name": "vision", "args": {}},
                        )
                        result, physical = a.toolbox.call("vision", {}, obs)
                        assert physical is None
                        returned(a, "vision", result)
                        continuation = target
                        if obj["kind"] == "card" and target["tool"] == "click":
                            continuation = {
                                "op": "tool",
                                "name": "object_action",
                                "args": {"object_id": obj["id"], "mode": "click"},
                            }
                            _result2, deferred = a.toolbox.call(
                                "object_action", continuation["args"], obs
                            )
                            assert deferred.tool == "skip"
                            # This tests the physical mapping on a later public frame
                            # with the SAME screenshot; it is a protocol test, not a
                            # claim that a moving game remained static.
                            later = copy.copy(obs)
                            later.frame += obs.info["grid_frames"]
                            later.elapsed_s += obs.info["grid_frames"] / obs.info["fps"]
                            a.toolbox.observe(later)
                            physical, _ = a.toolbox.service(later)
                            assert physical.tool == "click"
                            assert (
                                obj["box"][0] <= physical.params["x"] <= obj["box"][2]
                            )
                            assert (
                                obj["box"][1] <= physical.params["y"] <= obj["box"][3]
                            )
                            audits[(split, "object_center_verified")] += 1
                        emit(
                            a,
                            obs,
                            row,
                            "vision_resume",
                            continuation,
                            {
                                "actual_tool_result": result,
                                "selected_object_contains_teacher_point": obj["id"],
                                "no_future_label_in_request": True,
                            },
                        )
            if target["tool"] == "sequence":
                steps = target["params"].get("steps", [])
                if len(steps) == 1 and set(steps[0]) <= {
                    "keys",
                    "buttons",
                    "duration_ms",
                }:
                    args = {
                        k: steps[0][k]
                        for k in ["keys", "buttons", "duration_ms"]
                        if k in steps[0]
                    }
                    b = setup(obs, state)
                    try:
                        result, physical = b.toolbox.call("input_program", args, obs)
                    except (ValueError, TypeError):
                        audits[(split, "non_equivalent_program_excluded")] += 1
                    else:
                        if physical.params["steps"] == [
                            {
                                "duration_ms": steps[0]["duration_ms"],
                                "keys": steps[0].get("keys", []),
                                "buttons": steps[0].get("buttons", []),
                            }
                        ]:
                            primary = True
                            emit(
                                setup(obs, state),
                                obs,
                                row,
                                "input_program_call",
                                {"op": "tool", "name": "input_program", "args": args},
                                {
                                    "validated_physical_params": physical.params,
                                    "exact_teacher_program": True,
                                },
                            )
            prevrow = all_by.get(
                (row["game"], row["source"]["seed"], row["source"]["decision"] - 1)
            )
            if prevrow:
                prev, _previous_state = scene(source, prevrow)
                b = setup(obs, state)
                b.toolbox = PublicToolbox()
                b.toolbox.observe(prev)
                pt = prevrow["target"]
                b.toolbox.record_action(Action(pt["tool"], pt["params"], {}), prev)
                b.toolbox.observe(obs)
                result, physical = b.toolbox.call("effect", {}, obs)
                assert physical is None
                if result.get("status") == "measured":
                    b.stack.append(
                        b._frame(
                            "skill",
                            "Measure the visible effect of the previous physical action; report pixel change only, not success.",
                        )
                    )
                    emit(
                        b,
                        obs,
                        row,
                        "effect_call",
                        {"op": "tool", "name": "effect", "args": {}},
                    )
                    summary = (
                        "Screen pixel change: "
                        + str(result["screen_change"])
                        + ". This does not establish game success."
                    )
                    emit(
                        returned(b, "effect", result),
                        obs,
                        row,
                        "effect_resume",
                        {"op": "return", "result": {"summary": summary}},
                        {
                            "actual_tool_result": result,
                            "native_source_previous_action": prevrow["id"],
                        },
                    )
            nxtrow = all_by.get(
                (row["game"], row["source"]["seed"], row["source"]["decision"] + 1)
            )
            if target["tool"] == "skip" and nxtrow:
                nxt, nxtstate = scene(source, nxtrow)
                delta = round((nxt.elapsed_s - obs.elapsed_s) * 1000)
                if 100 <= delta <= 1000:
                    b = setup(obs, state)
                    args = {"timeout_ms": delta}
                    result, physical = b.toolbox.call("wait_change", args, obs)
                    assert physical.tool == "skip"
                    primary = True
                    emit(
                        setup(obs, state),
                        obs,
                        row,
                        "wait_call",
                        {"op": "tool", "name": "wait_change", "args": args},
                        {"equivalent_to_source_skip_interval_ms": delta},
                    )
                    b.toolbox.observe(nxt)
                    service, feedback = b.toolbox.service(nxt)
                    assert service is None and feedback is not None
                    c = setup(nxt, nxtstate)
                    c.toolbox = b.toolbox
                    emit(
                        returned(c, "wait_change", feedback["result"]),
                        nxt,
                        nxtrow,
                        "wait_resume",
                        nxtrow["target"],
                        {
                            "actual_tool_result": feedback["result"],
                            "native_source_skip": row["id"],
                        },
                    )
            if not primary:
                emit(setup(obs, state), obs, row, "direct_no_tool", target)
            # Small protocol curriculum for explicit shared-memory subtasks. These
            # tasks are declared, not treated as universally beneficial game tools.
            if row["source"]["decision"] == 0:
                note = obs.info["controls"][:60]
                b = setup(obs, state)
                b.stack.append(
                    b._frame(
                        "skill",
                        "Store a short excerpt of the visible public controls in shared notes, then return.",
                    )
                )
                emit(
                    b,
                    obs,
                    row,
                    "notes_write",
                    {
                        "op": "tool",
                        "name": "notes",
                        "args": {"key": "controls", "value": note},
                    },
                )
                result, physical = b.toolbox.call(
                    "notes", {"key": "controls", "value": note}, obs
                )
                emit(
                    returned(b, "notes", result),
                    obs,
                    row,
                    "notes_resume",
                    {
                        "op": "return",
                        "result": {
                            "summary": "Stored the visible public controls in shared notes."
                        },
                    },
                    {"actual_tool_result": result},
                )
                c = setup(obs, state)
                c.stack.append(
                    c._frame(
                        "skill",
                        "Retrieve the controls note and report its contents; do not guess missing facts.",
                    )
                )
                c.toolbox = b.toolbox
                emit(
                    c,
                    obs,
                    row,
                    "notes_read",
                    {"op": "tool", "name": "notes", "args": {"key": "controls"}},
                )
                result, physical = c.toolbox.call("notes", {"key": "controls"}, obs)
                emit(
                    returned(c, "notes", result),
                    obs,
                    row,
                    "notes_read_resume",
                    {"op": "return", "result": {"summary": note}},
                    {"actual_tool_result": result},
                )
                bad = setup(obs, state)
                try:
                    bad.toolbox.call(
                        "input_program",
                        {"keys": ["INVALID_UNDOCUMENTED"], "duration_ms": 500},
                        obs,
                    )
                except ValueError as exc:
                    result = {"status": "tool_error", "error": str(exc)[:180]}
                    emit(
                        returned(bad, "input_program", result),
                        obs,
                        row,
                        "recover_input",
                        target,
                        {
                            "actual_tool_result": result,
                            "interface_error_injected": True,
                        },
                    )
    images = {}
    for split, values in cases.items():
        values.sort(key=lambda r: r["id"])
        (out / (split + ".jsonl")).write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in values)
        )
        images[split] = {p for r in values for p in r["images"]}
    overlap = images["train"] & images["validation"]
    assert not overlap, overlap
    manifest = {
        "status": "ready",
        "scope": "replayed host-tool decision pairs on public successful snapshots, not new native tool-success trajectories",
        "source_manifest_sha256": digest(source / "manifest.json"),
        "source": str(source),
        "counts": {s: len(v) for s, v in cases.items()},
        "kinds": {str(k): v for k, v in counts.items()},
        "audits": {str(k): v for k, v in audits.items()},
        "image_overlap": len(overlap),
        "seeds": {
            s: sorted({r["source"]["seed"] for r in v}) for s, v in cases.items()
        },
        "files_sha256": {
            str(p.relative_to(out)): digest(p)
            for p in sorted(out.rglob("*"))
            if p.is_file()
        },
        "evaluation_trajectories_read": False,
    }
    assert not set(manifest["seeds"]["train"]) & set(manifest["seeds"]["validation"])
    dump(out / "manifest.json", manifest)
    return manifest


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--source", type=Path, default=ROOT / ".tools/general-success-curated-v1"
    )
    ap.add_argument("--out", type=Path, default=ROOT / ".tools/tool-use-data-v2")
    ap.add_argument("--limit", type=int, default=12)
    args = ap.parse_args()
    print(json.dumps(build(args.source, args.out, args.limit), indent=2))
