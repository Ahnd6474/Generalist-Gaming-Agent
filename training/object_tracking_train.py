"""Balanced tool-selection / continuation / recovery SFT with fixed1080 grounding."""

from __future__ import annotations

import argparse
import collections
import copy
import hashlib
import json
import math
import os
import random
import signal
import time
from pathlib import Path

from . import ROOT


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_data(root):
    manifest = json.loads((root / "manifest.json").read_text())
    if manifest["status"] != "ready":
        raise ValueError("unready tool curriculum")
    for rel, checksum in manifest["files_sha256"].items():
        if sha(root / rel) != checksum:
            raise ValueError("changed tool data: " + rel)
    values = {
        s: [json.loads(x) for x in (root / (s + ".jsonl")).read_text().splitlines()]
        for s in ["train", "validation"]
    }
    seen = {}
    for split, rows in values.items():
        seen[split] = set()
        prompts = collections.defaultdict(set)
        for r in rows:
            if r["game"] == "cavebots":
                raise ValueError("heldout Cavebots in training data")
            prompts[
                json.dumps(r["messages"], sort_keys=True) + json.dumps(r["images"])
            ].add(json.dumps(r["target"], sort_keys=True))
            seen[split].update(r["images"])
        conflicts = [k for k, v in prompts.items() if len(v) > 1]
        if conflicts:
            raise ValueError(
                "ambiguous same-request supervision: " + str(len(conflicts))
            )
    if seen["train"] & seen["validation"]:
        raise ValueError("train/validation image overlap")
    return values


def vision_objects(row):
    from .augment_object_ids import frame

    return frame(copy.deepcopy(row))[3]


def selection_metrics(row, value):
    objects = vision_objects(row)
    selection = row["selection"]
    selected = None
    if isinstance(value, dict):
        name = value.get("name", value.get("tool"))
        params = value.get("args", value.get("params", {}))
        if name == "object_action" and isinstance(params, dict):
            selected = next(
                (o for o in objects if o["id"] == params.get("object_id")), None
            )
        elif (
            name == "click"
            and isinstance(params, dict)
            and all(k in params for k in ["x", "y"])
        ):
            selected = next(
                (
                    o
                    for o in objects
                    if o["box"][0] <= params["x"] <= o["box"][2]
                    and o["box"][1] <= params["y"] <= o["box"][3]
                ),
                None,
            )
    return {
        "selection_correct": selected is not None
        and selected["id"] == selection["expected_id"],
        "first_wrong_selected": selected is not None
        and selected["id"] == selection["first_id"]
        and selected["id"] != selection["expected_id"],
        "selected_actionable": selected is not None
        and selected.get("selectable", False)
        and selected["kind"] == "card",
        "selected_id": selected["id"] if selected else None,
        "goal": selection["goal"],
        "target_position": selection["target_position"],
    }


def pick(rows, kind, step, rng, role=None):
    pool = [
        r for r in rows if r["kind"] == kind and (role is None or r["role"] == role)
    ]
    if not pool:
        raise ValueError("missing curriculum " + str((kind, role)))
    games = sorted({r["game"] for r in pool})
    game = games[step % len(games)]
    return rng.choice([r for r in pool if r["game"] == game])


def batch(tool, old, prior, step, rng):
    selected = [
        ("tool", pick(tool, "object_select", step, rng, role="main")),
        ("tool", pick(tool, "object_select", step, rng, role="skill")),
        ("tool", pick(tool, "read_resume", step, rng)),
        ("tool", pick(tool, "track_call", step, rng)),
        ("tool", pick(tool, "direct_game", step, rng)),
        (
            "tool",
            pick(
                tool,
                "vision_call" if step % 2 == 0 else "recover_object",
                step // 2,
                rng,
            ),
        ),
    ]
    groups = collections.defaultdict(list)
    for row in prior:
        groups[(row["game"], row["kind"])].append(row)
    key = sorted(groups)[step % len(groups)]
    selected.append(("prior", rng.choice(groups[key])))
    roles = ["main", "perceive", "coach", "critic", "skill"]
    role = roles[step % 5]
    pool = [r for r in old if r["role"] == role]
    games = sorted({r["game"] for r in pool})
    game = games[(step // 5) % len(games)]
    selected.append(("old", rng.choice([r for r in pool if r["game"] == game])))
    return selected


def request_for(root, row):
    from scripts.eval_delegation_prompt import reconstruct

    if "OBJECT/READ CONTRACT" in row["messages"][0]["content"] or row["role"] not in {
        "main",
        "skill",
    }:
        request = reconstruct(root, row)
        request["max_tokens"] = 128
        return request
    from gga.protocol import tools

    from .object_tracking_data import setup
    from .tool_sft_data import scene

    obs, state = scene(root, row)
    a = setup(obs, state)
    active = {}
    for line in row["messages"][1]["content"].splitlines():
        try:
            value = json.loads(line)
        except ValueError:
            continue
        if isinstance(value, dict) and value.get("active_agent") == row["role"]:
            active = value
    if row["role"] != "main":
        a.stack.append(
            a._frame(
                row["role"], active.get("task", ""), active.get("task_context", {})
            )
        )
    a.stack[-1].inbox = copy.deepcopy(active.get("returned_results", []))
    return a.build_agent_request(
        obs, tools(obs.info["width"], obs.info["height"]), a.stack[-1], 0
    )


def equal(value, target):
    if not isinstance(value, dict):
        return False
    value = copy.deepcopy(value)
    target = copy.deepcopy(target)
    value.pop("memory", None)
    target.pop("memory", None)
    from submission.public_tools import SCHEMAS

    for obj in [value, target]:
        if obj.get("op") == "act" and obj.get("tool") in SCHEMAS:
            obj.update(op="tool", name=obj.pop("tool"), args=obj.pop("params", {}))
    return value == target


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=1)
    ap.add_argument(
        "--out", type=Path, default=ROOT / "runs/object-tracking-sft-v1/train"
    )
    ap.add_argument(
        "--data", type=Path, default=ROOT / ".tools/object-tracking-data-v2"
    )
    ap.add_argument("--steps", type=int, default=96)
    args = ap.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    import torch

    from .fast_grounded_policy import FastGroundedPolicy
    from .graph_workflow import append, dump
    from .joint_kl import FrozenReference, categorical_kl
    from .joint_policy import Sample, parameter_digest
    from .tool_frozen_policy import ToolFrozenGroundingPolicy

    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(0.48)
    args.out.mkdir(parents=True, exist_ok=False)
    values = load_data(args.data)
    roots = {
        "tool": args.data,
        "old": ROOT / ".tools/general-success-curated-v1",
        "prior": ROOT / ".tools/main-action-data-v4",
    }
    replay = {
        k: load_data(root)
        if k == "tool"
        else {
            s: [json.loads(x) for x in (root / (s + ".jsonl")).read_text().splitlines()]
            for s in ["train", "validation"]
        }
        for k, root in roots.items()
    }
    for key in ["old", "prior"]:
        manifest = json.loads((roots[key] / "manifest.json").read_text())
        if manifest["status"] != "ready":
            raise ValueError("unready replay data")
        for rel, checksum in manifest["files_sha256"].items():
            if sha(roots[key] / rel) != checksum:
                raise ValueError("replay data changed")
    stop = {"requested": False}
    for sig in [signal.SIGTERM, signal.SIGINT]:
        signal.signal(sig, lambda *_: stop.update(requested=True))
    state = {
        "status": "running",
        "phase": "loading",
        "pid": os.getpid(),
        "physical_gpu": args.gpu,
        "steps": 0,
    }

    def progress(phase, **kw):
        if stop["requested"]:
            raise InterruptedError("tool SFT stop requested")
        state.update(phase=phase, heartbeat_unix=time.time(), **kw)
        dump(args.out / "progress.json", state)

    parent = ROOT / "runs/tool-use-sft-v1/train/final"
    grounding = ROOT / "runs/runtime-sft-v2/train/final"
    cfg = json.loads((ROOT / "runs/general-training-v1/config.json").read_text())["kl"]
    protocol = {
        "parent": str(parent),
        "parent_sha256": sha(parent / "adapter/adapter_model.safetensors"),
        "grounding": str(grounding),
        "steps": args.steps,
        "batch": 8,
        "lr": 1e-5,
        "clip_grad": 1,
        "kl": cfg,
        "data_manifest_sha256": sha(args.data / "manifest.json"),
        "sampling": "2 main/skill object choices +1 read resume +1 tracking +1 direct +1 inspect/recovery +1 prior +1 graph role",
        "weights": "language LoRA only; grounding LoRA1080 + head1080 frozen",
        "new_native_tool_success_trajectories": False,
    }
    protocol["replay_manifest_sha256"] = {
        key: sha(roots[key] / "manifest.json") for key in ["old", "prior"]
    }
    dump(args.out / "protocol.json", protocol)
    p = ToolFrozenGroundingPolicy(
        ROOT / ".tools/models/Qwen3.5-4B",
        temperature=0.6,
        rank=8,
        max_pixels=65536,
        point_pixels=262144,
    )
    p.restore(parent)
    p.configure_grounding(grounding)
    p.optimizer = torch.optim.AdamW(
        [v for v in p.model.parameters() if v.requires_grad], lr=1e-5, weight_decay=0
    )
    p.reference = FrozenReference(p, ROOT / cfg["reference_checkpoint"], cfg)
    p.stats.update(
        algorithm="tool-use-SFT+fixed-policy71-KL",
        coordinate_mapping="frozen-policy1080-LoRA-and-head",
    )
    initial = parameter_digest(p.model)
    params = [v for v in p.model.parameters() if v.requires_grad]
    baselines = copy.deepcopy(p.baselines)
    rng = random.Random(2026121502)
    torch.manual_seed(2026121502)
    torch.cuda.manual_seed_all(2026121502)
    tokenizer = p.processor.tokenizer
    eos = tokenizer.convert_tokens_to_ids("<|im_end|>")
    token_max = collections.Counter()
    for split, rows in values.items():
        for row in rows:
            n = (
                len(
                    tokenizer.encode(
                        json.dumps(
                            row["target"], ensure_ascii=False, separators=(",", ":")
                        ),
                        add_special_tokens=False,
                    )
                )
                + 1
            )
            token_max[split] = max(token_max[split], n)
            if n > 128:
                raise ValueError("teacher token limit " + row["id"])
    dump(args.out / "token-audit.json", dict(token_max))

    def sample_for(folder, row):
        request = request_for(folder, row)
        inputs = {k: v.detach().cpu() for k, v in p.encode(request).items()}
        ids = tokenizer.encode(
            json.dumps(row["target"], ensure_ascii=False, separators=(",", ":")),
            add_special_tokens=False,
        ) + [eos]
        if len(ids) > 128:
            raise ValueError("replay exceeds output budget")
        return Sample(
            row["id"], p.version, row["role"], inputs, torch.tensor(ids), None
        )

    selected_probes = []
    pool = sorted(
        [
            r
            for r in values["validation"]
            if r["kind"] == "object_select"
            and r["selection"]["goal"] != "expert"
            and r["selection"]["target_position"] > 0
        ],
        key=lambda r: r["id"],
    )
    goal_groups = collections.defaultdict(list)
    for row in pool:
        goal_groups[row["selection"]["goal"]].append(row)
    if not goal_groups or any(len(v) < 8 for v in goal_groups.values()):
        raise ValueError("insufficient unique nonfirst object validation coverage")
    for index in range(24):
        goal = sorted(goal_groups)[index % len(goal_groups)]
        candidates = goal_groups[goal]
        selected_probes.append(
            candidates[(index // len(goal_groups)) % len(candidates)]
        )
    for kind in ["read_resume", "track_call"]:
        pool = sorted(
            [r for r in values["validation"] if r["kind"] == kind],
            key=lambda r: r["id"],
        )
        selected_probes += pool[:6]
    probes = [(r, sample_for(args.data, r)) for r in selected_probes]

    def validate(label, generate=False):
        progress("validation_" + label)
        rows = []
        rng_cpu = torch.get_rng_state()
        rng_cuda = torch.cuda.get_rng_state_all()
        try:
            for i, (row, sample) in enumerate(probes):
                with torch.no_grad():
                    logd = p.log_distribution(sample, training=False)
                    ce = float(
                        -logd.gather(-1, sample.tokens.to(logd.device)[:, None]).mean()
                    )
                measured = {
                    "id": row["id"],
                    "kind": row["kind"],
                    "role": row["role"],
                    "ce": ce,
                }
                if generate:
                    torch.manual_seed(1199000 + i)
                    torch.cuda.manual_seed_all(1199000 + i)
                    response = FastGroundedPolicy.complete(
                        p, request_for(args.data, row)
                    )
                    text = response["choices"][0]["message"]["content"]
                    try:
                        value = json.loads(text)
                    except ValueError:
                        value = None
                    target = row["target"]
                    if row.get("selection"):
                        measured.update(selection_metrics(row, value))
                    if row["kind"] == "read_resume":
                        measured["repeat_vision"] = (
                            isinstance(value, dict)
                            and value.get("name", value.get("tool")) == "vision"
                        )
                    if row["kind"] == "track_call":
                        measured["tracking_selected"] = (
                            isinstance(value, dict)
                            and value.get("name", value.get("tool")) == "track_paddle"
                        )

                    measured.update(
                        response=text,
                        exact=equal(value, target),
                        valid_json=isinstance(value, dict),
                        target=target,
                    )
                    if target["op"] == "tool":
                        measured["tool_choice_correct"] = isinstance(value, dict) and (
                            (
                                value.get("op") == "tool"
                                and value.get("name") == target["name"]
                            )
                            or (
                                value.get("op") == "act"
                                and value.get("tool") == target["name"]
                            )
                        )
                    p.calls = []
                    p.samples.clear()
                rows.append(measured)
                del logd
        finally:
            torch.set_rng_state(rng_cpu)
            torch.cuda.set_rng_state_all(rng_cuda)
        result = {
            "step": state["steps"],
            "mean_ce": sum(r["ce"] for r in rows) / len(rows),
            "rows": rows,
            "probe_cases": len(rows),
        }
        if generate:
            result.update(
                exact=sum(r["exact"] for r in rows),
                valid_json=sum(r["valid_json"] for r in rows),
                tool_choice_correct=sum(
                    r.get("tool_choice_correct", False) for r in rows
                ),
                tool_choice_cases=sum("tool_choice_correct" in r for r in rows),
            )
        if generate:
            for key in [
                "selection_correct",
                "first_wrong_selected",
                "selected_actionable",
                "repeat_vision",
                "tracking_selected",
            ]:
                result[key] = sum(r.get(key, False) for r in rows)
                result[key + "_cases"] = sum(key in r for r in rows)
        dump(args.out / ("validation-" + label + ".json"), result)
        return result

    from .point_head import pointer_slots

    coordinate_row = next(
        r
        for r in replay["old"]["validation"]
        if r["role"] == "main" and pointer_slots(r["target"])
    )
    coordinate_request = request_for(roots["old"], coordinate_row)
    coordinate_slot = pointer_slots(coordinate_row["target"])[0]
    fixed_features = p.features(
        coordinate_request, coordinate_row["target"], coordinate_slot
    )
    prior_grounding = json.loads((parent / "frozen_grounding.json").read_text())
    if Path(prior_grounding["checkpoint"]).resolve() != grounding.resolve():
        raise ValueError("previous policy grounding mismatch")
    fixed_digest = {
        k: hashlib.sha256(v.contiguous().numpy().tobytes()).hexdigest()
        for k, v in fixed_features.items()
    }
    dump(
        args.out / "grounding-equivalence.json",
        {
            "status": "verified",
            "source_row": coordinate_row["id"],
            "feature_sha256": fixed_digest,
            "same_grounding_source_as_parent": True,
        },
    )
    del fixed_features
    try:
        before = validate("before", generate=True)
        for step in range(args.steps):
            progress("tool_supervision", active_step=step)
            selected = batch(
                replay["tool"]["train"],
                replay["old"]["train"],
                replay["prior"]["train"],
                step,
                rng,
            )
            p.optimizer.zero_grad(set_to_none=True)
            metrics = []
            for group, row in selected:
                sample = sample_for(roots[group], row)
                ref = p.reference.distribution(sample)
                logd = p.log_distribution(sample, training=True)
                ce = -logd.gather(-1, sample.tokens.to(logd.device)[:, None]).mean()
                kl = categorical_kl(logd, ref).mean()
                loss = (ce + cfg["beta"] * kl) / len(selected)
                if not torch.isfinite(loss):
                    raise ValueError("nonfinite tool objective")
                grads = []
                hooks = [
                    v.register_hook(
                        lambda grad, grads=grads: grads.append(
                            grad.detach().float().norm()
                        )
                    )
                    for v in params
                ]
                try:
                    loss.backward()
                    norm = float(torch.stack(grads).norm()) if grads else 0
                finally:
                    for hook in hooks:
                        hook.remove()
                if norm <= 0 or not math.isfinite(norm):
                    raise ValueError("missing curriculum gradient")
                metrics.append(
                    {
                        "id": row["id"],
                        "group": group,
                        "game": row["game"],
                        "kind": row["kind"],
                        "role": row["role"],
                        "op": row["target"]["op"],
                        "ce": float(ce.detach()),
                        "reference_kl": float(kl.detach()),
                        "gradient_norm": norm,
                    }
                )
                del sample, ref, logd, ce, kl, loss
            grad = torch.nn.utils.clip_grad_norm_(params, 1, error_if_nonfinite=True)
            p.optimizer.step()
            if any(not torch.isfinite(v).all() for v in params):
                raise ValueError("nonfinite language weights")
            p.version += 1
            state["steps"] = step + 1
            if p.baselines != baselines:
                raise ValueError("SFT changed reward EMA")
            append(
                args.out / "updates.jsonl",
                {
                    "step": step + 1,
                    "version": p.version,
                    "grad_norm": float(grad),
                    "samples": metrics,
                },
            )
            print(
                "TOOL_SFT_STEP",
                step + 1,
                sum(r["ce"] for r in metrics) / len(metrics),
                flush=True,
            )
            if (step + 1) % 32 == 0:
                p.reference.verify()
                p.verify_grounding()
                validate(str(step + 1))
                p.save(
                    args.out / ("step-" + str(step + 1)), {"tool_sft_steps": step + 1}
                )
        after = validate("after", generate=True)
        p.reference.verify()
        grounding = p.verify_grounding()
        if parameter_digest(p.model) == initial:
            raise ValueError("no language update")
        extra = {
            "tool_sft_steps": args.steps,
            "parent_policy": 1176,
            "data_manifest_sha256": protocol["data_manifest_sha256"],
            "head_training": False,
            "grounding_frozen": grounding,
            "reference71_unchanged": True,
            "ce_before": before["mean_ce"],
            "ce_after": after["mean_ce"],
        }
        after_features = p.features(
            coordinate_request, coordinate_row["target"], coordinate_slot
        )
        if {
            k: hashlib.sha256(v.contiguous().numpy().tobytes()).hexdigest()
            for k, v in after_features.items()
        } != fixed_digest:
            raise ValueError("SFT changed fixed coordinate feature mapping")
        extra["fixed_input_grounding_features_unchanged"] = True
        p.save(args.out / "final", extra)
        dump(
            args.out / "summary.json",
            {
                "status": "complete",
                "policy_version": p.version,
                "checkpoint": str(args.out / "final"),
                **extra,
            },
        )
        progress("saved", status="complete", policy_version=p.version)
        print("TOOL_SFT_COMPLETE", p.version, flush=True)
    except BaseException as exc:
        state.update(status="failed", error=repr(exc), heartbeat_unix=time.time())
        dump(args.out / "progress.json", state)
        raise


if __name__ == "__main__":
    main()
