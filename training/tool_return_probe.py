"""Counterfactual host-return reading probe; not native game success evidence."""

from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path

from . import ROOT
from .graph_workflow import dump


def cases(data):
    rows = [json.loads(x) for x in (data / "validation.jsonl").read_text().splitlines()]
    result = []
    from .tool_sft_train import request_for

    def returned(request, name):
        for m in request["messages"]:
            if not isinstance(m["content"], list):
                continue
            for part in m["content"]:
                if part.get("type") != "text":
                    continue
                try:
                    value = json.loads(part["text"])
                except ValueError:
                    continue
                if not isinstance(value, dict):
                    continue
                for inbox in value.get("returned_results", []):
                    if inbox.get("tool") == name:
                        return part, value, inbox["result"]
        raise ValueError("missing host result")

    row = next(
        r
        for r in rows
        if r["kind"] == "vision_resume" and r["target"].get("name") == "object_action"
    )
    for offset in [100, 500, 900]:
        request = request_for(data, row)
        part, value, vision = returned(request, "vision")
        mapping = {
            o["id"]: "o" + str(offset + i) for i, o in enumerate(vision["objects"])
        }
        expected = mapping[row["target"]["args"]["object_id"]]
        for obj in vision["objects"]:
            obj["id"] = mapping[obj["id"]]
        part["text"] = json.dumps(value)
        result.append(
            {
                "id": "renamed_object_" + str(offset),
                "kind": "renamed_object_id",
                "request": request,
                "expected": expected,
                "valid_ids": list(mapping.values()),
                "label": {
                    "op": "tool",
                    "name": "object_action",
                    "args": {"object_id": expected, "mode": "click"},
                },
            }
        )
    row = next(r for r in rows if r["kind"] == "notes_read_resume")
    for note in ["NOTE_ALPHA_482", "NOTE_BETA_916", "NOTE_GAMMA_357"]:
        request = request_for(data, row)
        part, value, returned_note = returned(request, "notes")
        returned_note["value"] = note
        part["text"] = json.dumps(value)
        result.append(
            {
                "id": note,
                "kind": "changed_note_value",
                "request": request,
                "expected": note,
                "label": {"op": "return", "result": {"summary": note}},
            }
        )
    row = next(r for r in rows if r["kind"] == "effect_resume")
    for number in [0.01234, 0.08765, 0.04321]:
        request = request_for(data, row)
        part, value, effect = returned(request, "effect")
        effect["screen_change"] = number
        effect["warning"] = ""
        part["text"] = json.dumps(value)
        result.append(
            {
                "id": "effect_" + str(number),
                "kind": "changed_effect_value",
                "request": request,
                "expected": str(number),
                "label": {
                    "op": "return",
                    "result": {
                        "summary": "Screen pixel change: "
                        + str(number)
                        + ". This does not establish game success."
                    },
                },
            }
        )
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, required=True)
    ap.add_argument("--arm", choices=["before", "after"], required=True)
    ap.add_argument("--run", type=Path, default=ROOT / "runs/tool-use-sft-v1")
    args = ap.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    import torch

    from .joint_policy import parameter_digest
    from .tool_frozen_policy import FastFrozenToolPolicy
    from .tool_sft_train import equal

    protocol = json.loads((args.run / "protocol.json").read_text())
    checkpoint = (
        ROOT
        / protocol[
            "parent_checkpoint" if args.arm == "before" else "candidate_checkpoint"
        ]
    )
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(0.48)
    p = FastFrozenToolPolicy(
        ROOT / ".tools/models/Qwen3.5-4B",
        temperature=0.6,
        rank=8,
        max_pixels=65536,
        point_pixels=262144,
    )
    p.restore(checkpoint)
    p.configure_grounding(ROOT / protocol["grounding_checkpoint"])
    p.optimizer = None
    proof = parameter_digest(p.model)
    rows = []
    for i, case in enumerate(cases(ROOT / ".tools/tool-use-data-v2")):
        torch.manual_seed(1209000 + i)
        torch.cuda.manual_seed_all(1209000 + i)
        response = p.complete(case["request"])
        text = response["choices"][0]["message"]["content"]
        try:
            value = json.loads(text)
        except ValueError:
            value = None
        if case["kind"] == "renamed_object_id":
            canonical = copy.deepcopy(value) if isinstance(value, dict) else {}
            if canonical.get("op") == "act":
                canonical.update(
                    op="tool",
                    name=canonical.get("tool"),
                    args=canonical.get("params", {}),
                )
            used = (
                canonical.get("op") == "tool"
                and canonical.get("name") == "object_action"
                and canonical.get("args", {}).get("object_id") in case["valid_ids"]
            )
        else:
            used = (
                isinstance(value, dict)
                and value.get("op") == "return"
                and isinstance(value.get("result"), dict)
                and case["expected"] in str(value["result"].get("summary", ""))
            )
        rows.append(
            {
                "id": case["id"],
                "kind": case["kind"],
                "expected": case["expected"],
                "response": text,
                "returned_value_used": used,
                "exact": equal(value, case["label"]),
            }
        )
        p.calls = []
        p.samples.clear()
    if parameter_digest(p.model) != proof:
        raise ValueError("probe changed policy")
    result = {
        "status": "complete",
        "mode": "counterfactual return reading, not native game performance",
        "checkpoint": str(checkpoint),
        "weights_unchanged": True,
        "cases": len(rows),
        "returned_value_used": sum(r["returned_value_used"] for r in rows),
        "exact": sum(r["exact"] for r in rows),
        "rows": rows,
    }
    dump(args.run / ("return-probe-" + args.arm + ".json"), result)
    print(json.dumps({k: v for k, v in result.items() if k != "rows"}), flush=True)


if __name__ == "__main__":
    main()
