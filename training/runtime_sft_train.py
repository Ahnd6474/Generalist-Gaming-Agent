"""Balanced graph-role SFT followed by a pointer-head fit on post-SFT visual features.

Success trajectories are teacher-controlled native executions. The student receives
only public requests. Evaluation runs separately on original assets, in real time.
"""

from __future__ import annotations

import argparse
import collections
import copy
import hashlib
import json
import os
import random
import signal
import time
from pathlib import Path

from . import ROOT


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main_action_batch(groups, games, step, rng, count=4):
    """Rotate priority by each game's occurrence, not its fixed batch slot."""
    result = []
    for offset in range(count):
        index = step * count + offset
        game = games[index % len(games)]
        candidates = groups[("act", game)]
        startup = [r for r in candidates if r["source"]["decision"] == 0]
        direct = [r for r in startup if r.get("kind") == "success_main_direct_start"]
        startup = direct or startup
        occurrence = index // len(games)
        result.append(
            rng.choice(startup if occurrence % 2 == 0 and startup else candidates)
        )
    return result


def replay_example(rows, step, rng):
    """Cover native official starts/fire as well as synthetic UI within every eight batches."""
    groups = collections.defaultdict(list)
    for row in rows:
        groups[(row["game"], row["kind"])].append(row)
    keys = sorted(groups)
    return rng.choice(groups[keys[step % len(keys)]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--data", type=Path, default=ROOT / ".tools/general-success-curated-v1"
    )
    ap.add_argument("--out", type=Path, default=ROOT / "runs/runtime-sft-v2/train")
    ap.add_argument("--gpu", type=int, default=1)
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--head-steps", type=int, default=600)
    ap.add_argument("--resume", type=Path)
    ap.add_argument("--start-step", type=int, default=0)
    args = ap.parse_args()
    if bool(args.resume) != bool(args.start_step):
        raise ValueError(
            "resume checkpoint and completed start-step must be specified together"
        )
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    import torch
    from safetensors.torch import load_file

    from scripts.eval_delegation_prompt import reconstruct

    from .graph_workflow import append, dump
    from .grounded_policy import GroundedQwenPolicy
    from .joint_kl import FrozenReference, categorical_kl, cpu_copy
    from .joint_policy import Sample, parameter_digest
    from .main_point_sft import data
    from .point_head import (
        boxed_point_loss,
        pack_features,
        pointer_slots,
        state_digest,
        viewport,
    )

    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(0.48)
    args.out.mkdir(parents=True, exist_ok=bool(args.resume))
    if (args.out / "final").exists():
        raise ValueError("final checkpoint already exists")
    rng = random.Random(20261215)
    torch.manual_seed(20261215)
    torch.cuda.manual_seed_all(20261215)
    stop = {"requested": False}
    signal.signal(signal.SIGTERM, lambda *_: stop.update(requested=True))
    signal.signal(signal.SIGINT, lambda *_: stop.update(requested=True))
    state = {
        "status": "running",
        "phase": "loading",
        "pid": os.getpid(),
        "physical_gpu": args.gpu,
        "ce_steps": args.start_step,
        "head_steps": 0,
    }

    def progress(phase, **kw):
        if stop["requested"]:
            raise InterruptedError("SFT stop requested")
        state.update(phase=phase, heartbeat_unix=time.time(), **kw)
        dump(args.out / "progress.json", state)

    parent = ROOT / "runs/general-success-sft-v1/train/final"
    old_head = ROOT / "runs/main-point-sft-v1/train/final"
    cfg = json.loads((ROOT / "runs/general-training-v1/config.json").read_text())["kl"]
    values = data(args.data)
    replay_root = ROOT / ".tools/main-action-data-v4"
    replay = data(replay_root)
    protocol = {
        "parent": str(parent),
        "parent_sha256": sha(parent / "adapter/adapter_model.safetensors"),
        "head_transfer": str(old_head),
        "head_transfer_sha256": sha(old_head / "point_head.safetensors"),
        "data": str(args.data),
        "manifest_sha256": sha(args.data / "manifest.json"),
        "replay_manifest_sha256": sha(replay_root / "manifest.json"),
        "ce_steps": args.steps,
        "ce_batch": 8,
        "ce_lr": 1e-5,
        "head_steps": args.head_steps,
        "head_lr": 0.0005,
        "head_batch": 32,
        "kl": cfg,
        "objective": "per-call-mean CE + fixed-policy71 full-vocabulary KL penalty; no PPO",
        "sampling": "uniform games; 3 main act, 1 main call, 2 subagent return, 2 game/kind-balanced prior replay",
        "replay_sampling": "game-and-kind round-robin v2; policy959 used sequential v1",
        "eos": "explicit im_end training token",
        "head_scope": "MSE + .05 heatmap CE + .02 target-size-normalized box loss; no label xy/box in features",
    }
    protocol["resume"] = str(args.resume) if args.resume else None
    protocol["start_step"] = args.start_step
    protocol["startup_sampling"] = (
        "per-game alternating occurrences, all twelve games covered"
    )
    dump(
        args.out / ("protocol-resumed.json" if args.resume else "protocol.json"),
        protocol,
    )
    p = GroundedQwenPolicy(
        ROOT / ".tools/models/Qwen3.5-4B",
        temperature=0.6,
        max_pixels=65536,
        point_pixels=262144,
        rank=8,
    )
    p.restore(args.resume or parent)
    p.point_head.load_state_dict(load_file(old_head / "point_head.safetensors"))
    p.point_enabled = False
    initial_trunk = json.loads((parent / "policy.json").read_text())["trainable_sha256"]
    initial_head = state_digest(p.point_head)
    baselines = copy.deepcopy(p.baselines)
    if not args.resume:
        p.optimizer = torch.optim.AdamW(
            [x for x in p.model.parameters() if x.requires_grad],
            lr=1e-5,
            weight_decay=0,
        )
    p.reference = FrozenReference(p, ROOT / cfg["reference_checkpoint"], cfg)
    params = [x for x in p.model.parameters() if x.requires_grad]
    groups = collections.defaultdict(list)
    for row in values["train"]:
        key = (
            "act"
            if row["role"] == "main" and row["target"]["op"] == "act"
            else ("call" if row["role"] == "main" else row["role"])
        )
        groups[(key, row["game"])].append(row)
    games = sorted({r["game"] for r in values["train"]})
    roles = ["perceive", "coach", "critic", "skill"]
    tokenizer = p.processor.tokenizer
    eos = tokenizer.convert_tokens_to_ids("<|im_end|>")
    max_output = 128
    audits = collections.Counter()

    def sample_for(folder, row, version=None):
        request = reconstruct(folder, row)
        inputs = {k: v.detach().cpu() for k, v in p.encode(request).items()}
        ids = tokenizer.encode(
            json.dumps(row["target"], separators=(",", ":"), ensure_ascii=False),
            add_special_tokens=False,
        ) + [eos]
        if not 1 <= len(ids) <= max_output:
            raise ValueError(
                f"teacher exceeds runtime output budget: {row['id']} {row['game']} {len(ids)}"
            )
        return Sample(
            row["id"],
            p.version if version is None else version,
            row["role"],
            inputs,
            torch.tensor(ids),
            None,
        )

    # Audit all targets, not merely sampled targets; never truncate teacher JSON.
    for split in values:
        for row in values[split]:
            n = (
                len(
                    tokenizer.encode(
                        json.dumps(
                            row["target"], separators=(",", ":"), ensure_ascii=False
                        ),
                        add_special_tokens=False,
                    )
                )
                + 1
            )
            audits[(split, "max_tokens")] = max(audits[(split, "max_tokens")], n)
            if n > max_output:
                raise ValueError("target too long " + row["id"] + " " + str(n))
    dump(args.out / "token-audit.json", {str(k): v for k, v in audits.items()})
    # Deterministic held-out per-game role coverage, isolated seeds and viewport.
    probe_rows = []
    for game in games:
        candidates = [
            r
            for r in values["validation"]
            if r["game"] == game and r["target"]["op"] == "act"
        ]
        probe_rows.append(
            (
                args.data,
                min(candidates, key=lambda r: (r["source"]["decision"], r["id"])),
            )
        )
        candidates = [
            r for r in values["validation"] if r["game"] == game and r["role"] != "main"
        ]
        probe_rows.append((args.data, min(candidates, key=lambda r: r["id"])))
    probes = [(r, sample_for(folder, r)) for folder, r in probe_rows]

    def ce_validation(label):
        result = []
        with torch.no_grad():
            for row, sample in probes:
                logd = p.log_distribution(sample, training=False)
                ce = -logd.gather(-1, sample.tokens.to(logd.device)[:, None]).mean()
                result.append(
                    {
                        "id": row["id"],
                        "game": row["game"],
                        "role": row["role"],
                        "ce": float(ce),
                    }
                )
                del logd, ce
        measured = {
            "step": state["ce_steps"],
            "mean_call_ce": sum(r["ce"] for r in result) / len(result),
            "roles": {
                role: sum(r["ce"] for r in result if r["role"] == role)
                / sum(r["role"] == role for r in result)
                for role in {r["role"] for r in result}
            },
            "rows": result,
        }
        dump(args.out / ("ce-validation-" + label + ".json"), measured)
        return measured

    try:
        progress("ce_validation_before")
        if args.resume:
            ce_validation("resume-start")
            before_ce = json.loads((args.out / "ce-validation-before.json").read_text())
        else:
            before_ce = ce_validation("before")
        coverage = collections.Counter()
        startup_coverage = collections.Counter()
        if args.resume:
            old_updates = [
                json.loads(l)
                for l in (args.out / "ce-updates.jsonl").read_text().splitlines()
            ]
            prefix = [r for r in old_updates if r["step"] <= args.start_step]
            if len(prefix) != args.start_step:
                raise ValueError("incomplete resume prefix")
            for update in prefix:
                for sample in update["samples"]:
                    coverage[(sample["game"], sample["role"], sample["op"])] += 1
            optimizer_steps = {int(v["step"]) for v in p.optimizer.state.values()}
            if optimizer_steps != {args.start_step}:
                raise ValueError("resume Adam step mismatch")
        for step in range(args.start_step, args.steps):
            progress("graph_role_ce", active_step=step)
            selected = [
                (args.data, row)
                for row in main_action_batch(groups, games, step, rng, count=3)
            ]
            callgames = [g for g in games if groups[("call", g)]]
            selected.append(
                (
                    args.data,
                    rng.choice(groups[("call", callgames[step % len(callgames)])]),
                )
            )
            for offset in range(2):
                role = roles[(step * 2 + offset) % 4]
                available = [g for g in games if groups[(role, g)]]
                game = available[(step // 2 + offset) % len(available)]
                selected.append((args.data, rng.choice(groups[(role, game)])))
            for replay_offset in range(2):
                selected.append(
                    (
                        replay_root,
                        replay_example(replay["train"], step * 2 + replay_offset, rng),
                    )
                )
            p.optimizer.zero_grad(set_to_none=True)
            metrics = []
            for folder, row in selected:
                sample = sample_for(folder, row)
                reference = p.reference.distribution(sample)
                logd = p.log_distribution(sample, training=True)
                ce = -logd.gather(-1, sample.tokens.to(logd.device)[:, None]).mean()
                kl = categorical_kl(logd, reference).mean()
                loss = (ce + cfg["beta"] * kl) / len(selected)
                if not torch.isfinite(loss):
                    raise ValueError("nonfinite SFT objective")
                norms = []
                hooks = [
                    v.register_hook(
                        lambda g, norms=norms: norms.append(g.detach().float().norm())
                    )
                    for v in params
                ]
                try:
                    loss.backward()
                    norm = float(torch.stack(norms).norm()) if norms else 0
                finally:
                    for hook in hooks:
                        hook.remove()
                if norm <= 0 or not __import__("math").isfinite(norm):
                    raise ValueError("missing role gradient " + row["role"])
                metrics.append(
                    {
                        "id": row["id"],
                        "game": row["game"],
                        "role": row["role"],
                        "op": row["target"]["op"],
                        "ce": float(ce.detach()),
                        "reference_kl": float(kl.detach()),
                        "gradient_norm": norm,
                    }
                )
                coverage[(row["game"], row["role"], row["target"]["op"])] += 1
                if (
                    row["game"] in games
                    and row["role"] == "main"
                    and row["target"]["op"] == "act"
                    and row["source"].get("decision", 999) == 0
                ):
                    startup_coverage[row["game"]] += 1
                del reference, logd, ce, kl, loss, sample
            grad = torch.nn.utils.clip_grad_norm_(params, 1, error_if_nonfinite=True)
            p.optimizer.step()
            if any(not torch.isfinite(x).all() for x in params):
                raise ValueError("nonfinite SFT weights")
            p.version += 1
            state["ce_steps"] = step + 1
            if p.baselines != baselines:
                raise ValueError("supervised updates changed reward EMA")
            append(
                args.out
                / ("ce-updates-resumed.jsonl" if args.resume else "ce-updates.jsonl"),
                {
                    "step": step + 1,
                    "policy_version": p.version,
                    "grad_norm": float(grad),
                    "mean_call_ce": sum(m["ce"] for m in metrics) / len(metrics),
                    "samples": metrics,
                },
            )
            print(
                "SFT_STEP",
                step + 1,
                "CE",
                round(sum(m["ce"] for m in metrics) / len(metrics), 5),
                flush=True,
            )
            if (step + 1) % 40 == 0:
                p.reference.verify()
                ce_validation(str(step + 1))
                p.save(args.out / ("ce-step-" + str(step + 1)), {"sft_steps": step + 1})
        if any(startup_coverage[g] < 4 for g in games):
            raise ValueError("some game missed the startup supervision quota")
        after_ce = ce_validation("after")
        p.save(args.out / "after-graph-ce", {"sft_steps": state["ce_steps"]})
        p.reference.verify()
        trunk = parameter_digest(p.model)
        if trunk == initial_trunk:
            raise ValueError("SFT did not update language LoRA")
        caches = {}
        for split, per_game in [("train", 32), ("validation", 24)]:
            candidates = []
            for game in games:
                items = [r for r in values[split] if r["game"] == game and r["points"]]
                rng.shuffle(items)
                initial = sorted(
                    (r for r in items if r["source"]["decision"] <= 2),
                    key=lambda r: (r["source"]["decision"], r["id"]),
                )
                chosen = list(
                    {r["id"]: r for r in initial[:6] + items[:per_game]}.values()
                )[:per_game]
                candidates += [(args.data, r) for r in chosen]
            olditems = [r for r in replay[split] if r["points"]]
            priority = [r for r in olditems if r["kind"] == "native_start_after_return"]
            random.Random(318 + (split == "validation")).shuffle(olditems)
            balanced = []
            replay_groups = collections.defaultdict(list)
            for r in olditems:
                replay_groups[(r["game"], r["kind"])].append(r)
            keys = sorted(replay_groups)
            while any(replay_groups.values()):
                for key in keys:
                    if replay_groups[key]:
                        balanced.append(replay_groups[key].pop())
            selected_replay = list({r["id"]: r for r in priority + balanced}.values())[
                : 64 if split == "train" else 32
            ]
            candidates += [(replay_root, r) for r in selected_replay]
            cached = []
            for i, (folder, row) in enumerate(candidates):
                progress(
                    "post_ce_feature_cache",
                    split=split,
                    cached=len(cached),
                    cache_rows=len(candidates),
                )
                request = reconstruct(folder, row)
                size = viewport(request)
                for point, slot in zip(row["points"], pointer_slots(row["target"])):
                    features = p.features(request, row["target"], slot)
                    cached.append(
                        {
                            **features,
                            "id": row["id"],
                            "game": row["game"],
                            "target": torch.tensor(
                                [
                                    point["xy"][0] / (size[0] - 1),
                                    point["xy"][1] / (size[1] - 1),
                                ]
                            ),
                            "box": point["box"],
                            "size": size,
                            "decision": row["source"].get("decision"),
                            "kind": row["kind"],
                        }
                    )
            torch.save(
                {"trunk_sha256": trunk, "records": cached},
                args.out / (split + "-features.pt"),
            )
            caches[split] = cached
        if parameter_digest(p.model) != trunk:
            raise ValueError("feature caching changed trunk")
        head_opt = torch.optim.AdamW(
            p.point_head.parameters(), lr=0.0005, weight_decay=0.001
        )

        def head_validation():
            measurements = collections.defaultdict(list)
            p.point_head.eval()
            with torch.no_grad():
                for start in range(0, len(caches["validation"]), 16):
                    batch = caches["validation"][start : start + 16]
                    packed = pack_features(batch, p.model.device)
                    xy, _ = p.point_head(*packed)
                    for uv, row in zip(xy.cpu(), batch):
                        mse = float(((uv - row["target"]) ** 2).mean())
                        box = row["box"]
                        xx, yy = (
                            uv * torch.tensor([row["size"][0] - 1, row["size"][1] - 1])
                        ).tolist()
                        measurements[row["game"]].append(
                            {
                                "mse": mse,
                                "box_hit": None
                                if not box
                                else bool(
                                    box[0] <= xx <= box[2] and box[1] <= yy <= box[3]
                                ),
                                "startup": row["decision"] is not None
                                and row["decision"] <= 2,
                            }
                        )
            result = {}
            for game, records in measurements.items():
                boxed = [x for x in records if x["box_hit"] is not None]
                startup = [x for x in boxed if x["startup"]]
                result[game] = {
                    "mse": sum(x["mse"] for x in records) / len(records),
                    "cases": len(records),
                    "box_hits": sum(x["box_hit"] for x in boxed),
                    "box_cases": len(boxed),
                    "startup_hits": sum(x["box_hit"] for x in startup),
                    "startup_cases": len(startup),
                }
            box_games = [r for r in result.values() if r["box_cases"]]
            box_miss = sum(1 - r["box_hits"] / r["box_cases"] for r in box_games) / len(
                box_games
            )
            mse = sum(r["mse"] for r in result.values()) / len(result)
            return {
                "selection_score": mse + 0.02 * box_miss,
                "macro_box_miss": box_miss,
                "macro_game_mse": sum(r["mse"] for r in result.values()) / len(result),
                "games": result,
            }

        initial_val = head_validation()
        dump(args.out / "head-validation-before.json", initial_val)
        best_value = initial_val["selection_score"]
        best_weights = cpu_copy(p.point_head.state_dict())
        best_optimizer = cpu_copy(head_opt.state_dict())
        best_step = 0
        headgroups = collections.defaultdict(list)
        for r in caches["train"]:
            headgroups[r["game"]].append(r)
        headgames = sorted(headgroups)
        for step in range(args.head_steps):
            p.point_head.train()
            batch = [
                rng.choice(headgroups[headgames[(step * 32 + j) % len(headgames)]])
                for j in range(32)
            ]
            packed = pack_features(batch, p.model.device)
            xy, prob = p.point_head(*packed)
            targets = torch.stack([r["target"] for r in batch]).to(p.model.device)
            boxes = torch.tensor(
                [
                    [
                        r["box"][0] / (r["size"][0] - 1),
                        r["box"][1] / (r["size"][1] - 1),
                        r["box"][2] / (r["size"][0] - 1),
                        r["box"][3] / (r["size"][1] - 1),
                    ]
                    if r["box"]
                    else [float("nan")] * 4
                    for r in batch
                ],
                device=p.model.device,
            )
            loss, metrics = boxed_point_loss(
                xy,
                prob,
                packed[2],
                targets,
                torch.ones(len(batch), dtype=torch.bool, device=p.model.device),
                boxes=boxes,
                heatmap_weight=0.05,
                box_weight=0.02,
            )
            head_opt.zero_grad(set_to_none=True)
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(
                p.point_head.parameters(), 1, error_if_nonfinite=True
            )
            if not torch.isfinite(loss):
                raise ValueError("nonfinite point loss")
            head_opt.step()
            state["head_steps"] = step + 1
            append(
                args.out / "point-updates.jsonl",
                {
                    "step": step + 1,
                    "loss": float(loss.detach()),
                    "grad_norm": float(grad),
                    **metrics,
                },
            )
            if (step + 1) % 40 == 0:
                result = head_validation()
                append(args.out / "head-validation.jsonl", {"step": step + 1, **result})
                if result["selection_score"] < best_value:
                    best_value, best_step = result["selection_score"], step + 1
                    best_weights, best_optimizer = (
                        cpu_copy(p.point_head.state_dict()),
                        cpu_copy(head_opt.state_dict()),
                    )
                progress("coordinate_mse", validation=result, best_step=best_step)
        p.point_head.load_state_dict(best_weights)
        head_opt.load_state_dict(best_optimizer)
        p.point_trained, p.point_updates = True, best_step
        p.version += 1
        p.reference.verify()
        if parameter_digest(p.model) != trunk or p.baselines != baselines:
            raise ValueError("head stage changed language or reward state")
        if best_step == 0 or state_digest(p.point_head) == initial_head:
            raise ValueError("coordinate fit did not improve heldout macro MSE")
        final_head = head_validation()
        extra = {
            "parent": str(parent),
            "parent_policy": 959,
            "startup_supervised_calls": dict(startup_coverage),
            "resume_checkpoint": str(args.resume) if args.resume else None,
            "startup_sampling_fixed_from_step": args.start_step,
            "ce_steps": state["ce_steps"],
            "head_steps_executed": state["head_steps"],
            "best_head_step": best_step,
            "head_optimizer_matches_selected_weights": True,
            "game_ema_unchanged": True,
            "ce_before": before_ce["mean_call_ce"],
            "ce_after": after_ce["mean_call_ce"],
            "head_validation_before": initial_val,
            "head_validation_after": final_head,
            "main_and_subagent_coverage": {str(k): v for k, v in coverage.items()},
            "head_before": initial_head,
            "head_after": state_digest(p.point_head),
            "reference_unchanged": True,
            "reference_mode": "fixed-policy71 penalty-only for SFT",
            "data_manifest_sha256": protocol["manifest_sha256"],
        }
        p.save_grounded(args.out / "final", extra, head_opt)
        dump(
            args.out / "summary.json",
            {
                **state,
                "status": "complete",
                "phase": "saved",
                "policy_version": p.version,
                "checkpoint": str(args.out / "final"),
                **extra,
            },
        )
        progress("saved", status="complete", policy_version=p.version)
        print("SFT_COMPLETE", str(args.out / "final"), flush=True)
    except BaseException as exc:
        # Preserve progress and any fully saved periodic checkpoints; never label failure complete.
        state.update(status="failed", error=repr(exc), heartbeat_unix=time.time())
        dump(args.out / "progress.json", state)
        raise


if __name__ == "__main__":
    main()
