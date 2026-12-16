"""Object-order/ID invariance, current-result use and public paddle-control SFT."""

from __future__ import annotations

import argparse
import collections
import copy
import hashlib
import json
import random
from pathlib import Path

from gga.protocol import Action, tools

from scripts.eval_delegation_prompt import reconstruct
from submission.grounded_tools import GroundedToolbox
from submission.llm_interface import LLMConfig
from training import ROOT
from training.graph_workflow import dump, sft_request
from training.grounded_tool_agent import GroundedToolAgent
from training.tool_sft_data import scene


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rows(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines()]


GOALS = {
    "upper_left": "Select the selectable hidden card with the smallest cell row, then the smallest cell column.",
    "lower_right": "Select the selectable hidden card with the largest cell row, then the largest cell column.",
    "right_upper": "Select the selectable hidden card with the largest cell column, then the smallest cell row.",
    "match": "Choose the single selectable hidden card with the same observed face_group as the single revealed unmatched card.",
}


def choose(objects, goal):
    available = [o for o in objects if o["kind"] == "card" and o.get("selectable")]
    if not available:
        return None
    if goal == "upper_left":
        return min(available, key=lambda o: tuple(o["cell"]))
    if goal == "lower_right":
        return max(available, key=lambda o: tuple(o["cell"]))
    if goal == "right_upper":
        return min(available, key=lambda o: (-o["cell"][1], o["cell"][0]))
    opened = [
        o
        for o in objects
        if o["kind"] == "card" and o.get("state") == "revealed" and o.get("face_group")
    ]
    if len(opened) != 1:
        return None
    matching = [o for o in available if o.get("face_group") == opened[0]["face_group"]]
    return matching[0] if len(matching) == 1 else None


def setup(obs, state, box=None, role="main", task=""):
    a = GroundedToolAgent(object(), LLMConfig(model="Qwen/Qwen3.5-4B"))
    a._reset()
    a._begin_step(obs)
    a.decision_id = 1
    a.stack[0].memory = state.get("memory", "")
    a.recent.extend(
        copy.deepcopy(state.get("recent_requests_not_confirmed_execution", []))
    )
    if box is None:
        a.toolbox.observe(obs)
    else:
        a.toolbox = copy.deepcopy(box)
    if role != "main":
        a.stack.append(a._frame(role, task))
    elif task:
        a.stack[0].task = task
    return a


def attach_vision(a, obs):
    result, physical = a.toolbox.call("vision", {}, obs)
    assert physical is None
    a._tool_return(a.stack[-1], "vision", result)
    a.last_trace = {"events": [{"operation": "tool"}]}
    return result


def variant(box, row_id, key, number, target_id=None):
    b = copy.deepcopy(box)
    rng = random.Random(row_id + key + str(number))
    mapping = {
        o["id"]: "v_"
        + hashlib.sha256((row_id + key + str(number) + o["id"]).encode()).hexdigest()[
            :8
        ]
        for o in b.objects
    }
    for obj in b.objects:
        obj["id"] = mapping[obj["id"]]
    rng.shuffle(b.objects)
    position = None
    if target_id is not None:
        wanted = next(o for o in b.objects if o["id"] == mapping[target_id])
        b.objects.remove(wanted)
        position = [0, len(b.objects) // 3, 2 * len(b.objects) // 3, len(b.objects)][
            number % 4
        ]
        b.objects.insert(position, wanted)
    b.last_vision = None
    b.vision_lease_until = -1
    b.auto_snapshot = None
    return b, mapping, position


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / ".tools/object-tracking-data-v1")
    ap.add_argument(
        "--source", type=Path, default=ROOT / ".tools/general-success-curated-v1"
    )
    args = ap.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    source = args.source
    manifest = json.loads((source / "manifest.json").read_text())
    for rel, digest in manifest["files_sha256"].items():
        if sha(source / rel) != digest:
            raise ValueError("source changed")
    records = {"train": [], "validation": []}
    counts = collections.Counter()
    seen_images = set()
    identifiers = set()

    def emit(split, a, obs, row, kind, target, selection=None, proof=None):
        target = copy.deepcopy(target)
        target.pop("memory", None)
        request = a.build_agent_request(
            obs, tools(obs.info["width"], obs.info["height"]), a.stack[-1], 0
        )
        packed = sft_request(out, request)
        if split == "validation" and any(x in seen_images for x in packed["images"]):
            counts["validation_image_overlap_excluded"] += 1
            return
        if split == "train":
            seen_images.update(packed["images"])
        identifier = hashlib.sha256(
            json.dumps([packed, target, kind], sort_keys=True).encode()
        ).hexdigest()
        if identifier in identifiers:
            return
        identifiers.add(identifier)
        records[split].append(
            {
                **packed,
                "id": identifier,
                "role": a.stack[-1].agent,
                "game": row["game"],
                "kind": kind,
                "split": split,
                "target": target,
                "points": [],
                "source": {
                    "seed": row["source"]["seed"],
                    "decision": row["source"]["decision"],
                    "source_row": row["id"],
                    "method": "public state/history + actual tool replay; counterfactual decision pairs",
                },
                "selection": selection,
                "verification": proof or {},
            }
        )
        counts[(split, kind)] += 1

    for split in ["train", "validation"]:
        values = rows(source / (split + ".jsonl"))
        mains = [
            r for r in values if r["role"] == "main" and r["target"]["op"] == "act"
        ]
        groups = collections.defaultdict(dict)
        for row in mains:
            groups[(row["game"], row["source"]["seed"])].setdefault(
                row["source"]["decision"], row
            )
        memory = {}
        for (game, seed), by in groups.items():
            if game != "general_memory_v1":
                continue
            box = GroundedToolbox()
            ordered = [by[d] for d in sorted(by)]
            for index, row in enumerate(ordered):
                obs, state = scene(source, row)
                box.observe(obs)
                memory[(seed, row["source"]["decision"])] = copy.deepcopy(box)
                if (
                    index % 3 == 0
                    and sum(
                        o["kind"] == "card" and o.get("selectable") for o in box.objects
                    )
                    >= 3
                ):
                    for goal, goal_text in GOALS.items():
                        target_obj = choose(box.objects, goal)
                        if target_obj is None:
                            continue
                        for number in range(4):
                            modified, mapping, position = variant(
                                box, row["id"], goal, number, target_obj["id"]
                            )
                            a = setup(
                                obs, state, modified, role="skill", task=goal_text
                            )
                            result = attach_vision(a, obs)
                            expected = mapping[target_obj["id"]]
                            target = {
                                "op": "tool",
                                "name": "object_action",
                                "args": {"object_id": expected, "mode": "click"},
                            }
                            proof, physical = a.toolbox.call(
                                "object_action", target["args"], obs
                            )
                            assert physical is not None and physical.tool == "skip"
                            selection = {
                                "goal": goal,
                                "expected_id": expected,
                                "target_position": position,
                                "first_id": result["objects"][0]["id"],
                                "selectable_ids": [
                                    o["id"]
                                    for o in result["objects"]
                                    if o.get("selectable") and o["kind"] == "card"
                                ],
                            }
                            emit(
                                split,
                                a,
                                obs,
                                row,
                                "object_select",
                                target,
                                selection,
                                {
                                    "actual_tool_result": proof,
                                    "unique_public_goal": True,
                                    "list_order_and_ids_augmented": True,
                                },
                            )
                target = row["target"]
                box.record_action(Action(target["tool"], target["params"], {}), obs)

        for (game, seed), by in sorted(groups.items()):
            ordered = [by[d] for d in sorted(by)]
            chosen = {r["id"]: r for r in ordered[:2]}
            for name in ["click", "move", "skip", "press_key", "sequence"]:
                pool = [r for r in ordered if r["target"]["tool"] == name]
                random.Random(str((seed, name))).shuffle(pool)
                for row in pool[:8]:
                    chosen[row["id"]] = row
            for row in chosen.values():
                obs, state = scene(source, row)
                box = (
                    memory.get((seed, row["source"]["decision"]))
                    if game == "general_memory_v1"
                    else None
                )
                a = setup(obs, state, box)
                target = copy.deepcopy(row["target"])
                target.pop("memory", None)
                is_paddle = "paddle" in obs.info.get("description", "").lower()
                if (
                    is_paddle
                    and target["tool"] == "move"
                    and a.toolbox.paddle_available
                ):
                    emit(
                        split,
                        a,
                        obs,
                        row,
                        "track_call",
                        {
                            "op": "tool",
                            "name": "track_paddle",
                            "args": {"duration_ms": 10000},
                        },
                        proof={"public_paddle_capability_verified": True},
                    )
                elif (
                    target["tool"] in {"press_key", "hold_keys", "sequence"}
                    or row["source"]["decision"] == 0
                    and target["tool"] != "move"
                ) and game != "general_memory_v1":
                    emit(split, a, obs, row, "direct_game", target)
                # Main continuation labels after inspecting this observation.
                a = setup(obs, state, box)
                vision = attach_vision(a, obs)
                continuation = target
                selected = None
                if target["tool"] == "click" and "x" in target["params"]:
                    p = target["params"]
                    selected = next(
                        (
                            o
                            for o in a.toolbox.objects
                            if o["kind"] == "card"
                            and o.get("selectable")
                            and o["box"][0] <= p["x"] <= o["box"][2]
                            and o["box"][1] <= p["y"] <= o["box"][3]
                        ),
                        None,
                    )
                    if not selected and game == "general_memory_v1":
                        selected = choose(a.toolbox.objects, "match") or choose(
                            a.toolbox.objects, "upper_left"
                        )
                    if selected:
                        continuation = {
                            "op": "tool",
                            "name": "object_action",
                            "args": {"object_id": selected["id"], "mode": "click"},
                        }
                if (
                    is_paddle
                    and target["tool"] == "move"
                    and a.toolbox.paddle_available
                ):
                    continuation = {
                        "op": "tool",
                        "name": "track_paddle",
                        "args": {"duration_ms": 10000},
                    }
                if target["tool"] == "skip":
                    continuation = {
                        "op": "tool",
                        "name": "wait_change",
                        "args": {"timeout_ms": 200},
                    }
                emit(
                    split,
                    a,
                    obs,
                    row,
                    "read_resume",
                    continuation,
                    proof={"actual_vision_result": vision, "already_inspected": True},
                )
                if game == "general_memory_v1" and selected:
                    # No duplicate "direct act" label for this pre-inspection request.
                    emit(
                        split,
                        setup(obs, state, box),
                        obs,
                        row,
                        "vision_call",
                        {"op": "tool", "name": "vision", "args": {}},
                    )
                    bad = next(
                        (
                            o
                            for o in a.toolbox.objects
                            if o["kind"] == "card" and not o.get("selectable")
                        ),
                        None,
                    )
                    if bad:
                        result, physical = a.toolbox.call(
                            "object_action",
                            {"object_id": bad["id"], "mode": "click"},
                            obs,
                        )
                        assert (
                            physical is None
                            and result["status"] == "object_not_actionable"
                        )
                        a._tool_return(a.stack[-1], "object_action", result)
                        emit(
                            split,
                            a,
                            obs,
                            row,
                            "recover_object",
                            continuation,
                            proof={
                                "actual_rejection": result,
                                "use_current_result_without_repeat_vision": True,
                            },
                        )
                if target["tool"] == "skip" and row["source"]["decision"] + 1 in by:
                    b = setup(obs, state, box)
                    attach_vision(b, obs)
                    result, physical = b.toolbox.call("vision", {}, obs)
                    assert (
                        physical.tool == "skip"
                        and result["status"] == "already_inspected"
                    )
                    b._tool_return(b.stack[-1], "vision", result)
                    nxt = by[row["source"]["decision"] + 1]
                    nextobs, _nextstate = scene(source, nxt)
                    if 0 < nextobs.elapsed_s - obs.elapsed_s <= 1:
                        b.toolbox.observe(nextobs)
                        # Only a source skip is replaced by the duplicate-read skip.
                        # The following public snapshot is therefore a valid
                        # source continuation, not a made-up game response.
                        follow = copy.deepcopy(nxt["target"])
                        follow.pop("memory", None)
                        if (
                            is_paddle
                            and follow["tool"] == "move"
                            and b.toolbox.paddle_available
                        ):
                            follow = {
                                "op": "tool",
                                "name": "track_paddle",
                                "args": {"duration_ms": 10000},
                            }
                        emit(
                            split,
                            b,
                            nextobs,
                            nxt,
                            "read_resume",
                            follow,
                            proof={
                                "source_skip_replaced_by_duplicate_read_yield": True
                            },
                        )

    # Actual scripted public-pixel tracker calls; component demos, not Qwen wins.
    demos = [
        ("train", ROOT / ".tools/object-tracking-sft-v1/pong-demo-train0"),
        ("train", ROOT / ".tools/object-tracking-sft-v1/pong-demo-train1"),
        ("validation", ROOT / ".tools/object-tracking-sft-v1/pong-demo-validation"),
    ]
    demo_records = []
    for split, folder in demos:
        summary = json.loads((folder / "summary.json").read_text())
        if summary["status"] != "complete":
            raise ValueError("tracking demonstration failed")
        demo_records.append({"split": split, **summary})
        for row in rows(folder / "teacher-calls.jsonl"):
            request = reconstruct(folder, row)
            request["max_tokens"] = 128
            obs, state = scene(folder, row)
            pseudo = {
                **row,
                "id": hashlib.sha256(
                    json.dumps(row, sort_keys=True).encode()
                ).hexdigest(),
                "game": summary["game"],
                "source": {"seed": summary["seed"], "decision": row["call"]},
            }
            a = setup(obs, state)
            # Rebuild from public state so old experiment metadata is excluded.
            kind = (
                "track_call"
                if row["target"].get("name") == "track_paddle"
                else "direct_game"
            )
            if kind == "track_call" and not a.toolbox.paddle_available:
                continue
            emit(
                split,
                a,
                obs,
                pseudo,
                kind,
                row["target"],
                proof={
                    "native_public_pixel_component_demo": True,
                    "not_Qwen_performance": True,
                },
            )
        transitions = rows(folder / "transitions.jsonl")
        for row in transitions[::8]:
            public = row["observation"]
            from training.prepare_behavior_compat import observation

            obs = observation((folder / public["image"]).read_bytes(), public["info"])
            for field in [
                "elapsed_s",
                "frame",
                "held",
                "program",
                "program_left_s",
                "last_action",
            ]:
                setattr(obs, field, public[field])
            a = setup(obs, {})
            if not a.toolbox.paddle_available:
                continue
            pseudo = {
                "id": hashlib.sha256(
                    json.dumps(public, sort_keys=True).encode()
                ).hexdigest(),
                "game": summary["game"],
                "source": {"seed": summary["seed"], "decision": row["step"]},
            }
            emit(
                split,
                a,
                obs,
                pseudo,
                "track_call",
                {"op": "tool", "name": "track_paddle", "args": {"duration_ms": 10000}},
                proof={
                    "public_snapshot_from_component_demo": True,
                    "counterfactual_main_control_request": True,
                },
            )

    image_sets = {}
    for split, values in records.items():
        values.sort(key=lambda r: r["id"])
        (out / (split + ".jsonl")).write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in values)
        )
        image_sets[split] = {x for r in values for x in r["images"]}
        prompts = collections.defaultdict(set)
        for r in values:
            prompts[
                json.dumps(r["messages"], sort_keys=True) + json.dumps(r["images"])
            ].add(json.dumps(r["target"], sort_keys=True))
        bad = {k for k, v in prompts.items() if len(v) > 1}
        if bad:
            counts[(split, "conflicting_prompts_excluded")] += len(bad)
            records[split] = [
                r
                for r in values
                if json.dumps(r["messages"], sort_keys=True) + json.dumps(r["images"])
                not in bad
            ]
            values = records[split]
            (out / (split + ".jsonl")).write_text(
                "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in values)
            )
            image_sets[split] = {x for r in values for x in r["images"]}
    assert not image_sets["train"] & image_sets["validation"]
    result = {
        "status": "ready",
        "scope": "public object-state/ID-order correction, read-resume decision pairs and separately labelled scripted tracking demos",
        "counts": {s: len(v) for s, v in records.items()},
        "kinds": {
            str((s, k)): sum(r["kind"] == k for r in v)
            for s, v in records.items()
            for k in sorted({r["kind"] for r in v})
        },
        "generation_audit": {str(k): v for k, v in counts.items()},
        "source_manifest_sha256": sha(source / "manifest.json"),
        "seeds": {
            s: sorted({r["source"]["seed"] for r in v}) for s, v in records.items()
        },
        "image_overlap": 0,
        "demos": demo_records,
        "evaluation_trajectories_read": False,
        "files_sha256": {
            str(p.relative_to(out)): sha(p)
            for p in sorted(out.rglob("*"))
            if p.is_file()
        },
    }
    assert not set(result["seeds"]["train"]) & set(result["seeds"]["validation"])
    dump(out / "manifest.json", result)
    print(
        json.dumps({k: v for k, v in result.items() if k != "files_sha256"}, indent=2)
    )


if __name__ == "__main__":
    main()
