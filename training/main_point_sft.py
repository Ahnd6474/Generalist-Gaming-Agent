"""Bounded main post-return CE SFT, cached visual-head MSE, and real-time evaluation."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import random
import signal
import time
from collections import defaultdict
from pathlib import Path

import torch

from scripts.eval_delegation_prompt import reconstruct

from . import ROOT
from .distributed_context import DistributedContext
from .graph_workflow import append, dump
from .grounded_policy import GroundedQwenPolicy
from .joint_kl import FrozenReference, cpu_copy
from .joint_online import play_episode
from .joint_policy import Sample, parameter_digest
from .joint_ppo import update_ppo
from .point_head import (
    at_path,
    pack_features,
    point_loss,
    pointer_slots,
    state_digest,
    viewport,
)


def rows(path):
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def data(root):
    manifest = json.loads((root / "manifest.json").read_text())
    if manifest["status"] != "ready" or any(
        sha(root / n) != v for n, v in manifest["files_sha256"].items()
    ):
        raise ValueError("data incomplete or changed")
    result = {s: rows(root / f"{s}.jsonl") for s in ["train", "validation"]}
    if any(x["game"] == "cavebots" for values in result.values() for x in values):
        raise ValueError("heldout game in SFT")
    return result


def semantic(action):
    from .point_head import sanitize_action

    value = sanitize_action(action)
    value.pop("memory", None)
    return value


def supervised_probe(policy, dataset, values, path):
    selected = sorted(values, key=lambda x: x["id"])[:32]
    results = []
    for i, row in enumerate(selected):
        torch.manual_seed(919100 + i)
        torch.cuda.manual_seed_all(919100 + i)
        request = reconstruct(dataset, row)
        response = policy.complete(request)
        text = response["choices"][0]["message"]["content"]
        try:
            action = json.loads(text)
        except ValueError:
            action = {}
        correct = isinstance(action, dict) and semantic(action) == semantic(
            row["target"]
        )
        hit = []
        if correct:
            for label, slot in zip(row["points"], pointer_slots(action)):
                params = at_path(action, slot[0])
                box = label["box"]
                if box:
                    hit.append(
                        box[0] <= params[slot[1]] <= box[2]
                        and box[1] <= params[slot[2]] <= box[3]
                    )
        results.append(
            {
                "id": row["id"],
                "kind": row["kind"],
                "semantic_correct": correct,
                "point_hits": hit,
                "response": text,
            }
        )
        policy.samples.clear()
        policy.calls = []
    dump(
        path,
        {
            "total": len(results),
            "semantic_correct": sum(x["semantic_correct"] for x in results),
            "point_hits": sum(sum(x["point_hits"]) for x in results),
            "point_cases": sum(len(x["points"]) for x in selected),
            "rows": results,
        },
    )


def main(args):
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(
        21 * 1024**3 / torch.cuda.get_device_properties(0).total_memory
    )
    torch.manual_seed(20261214)
    torch.cuda.manual_seed_all(20261214)
    root = args.root.resolve()
    protocol = json.loads((root / "protocol.json").read_text())
    source = ROOT / protocol["dataset"]
    if sha(source / "manifest.json") != protocol["dataset_manifest_sha256"]:
        raise ValueError("pinned dataset manifest changed")
    if (
        sha(ROOT / protocol["parent"] / "adapter/adapter_model.safetensors")
        != protocol["parent_adapter_sha256"]
    ):
        raise ValueError("pinned parent checkpoint changed")
    values = data(source)
    label = args.label or args.phase
    out = root / label
    out.mkdir(exist_ok=True)
    state = {
        "phase": "loading",
        "pid": os.getpid(),
        "physical_gpu": int(os.environ["GGA_PHYSICAL_GPU"]),
        "status": "running",
        "ce_steps": 0,
        "head_steps": 0,
        "eval_done": [],
    }
    stop = {"flag": False}
    signal.signal(signal.SIGINT, lambda *_: stop.update(flag=True))
    signal.signal(signal.SIGTERM, lambda *_: stop.update(flag=True))

    def progress(phase, **kw):
        state.update(phase=phase, **kw, heartbeat_unix=time.time())
        dump(out / "progress.json", state)

    def guard():
        if stop["flag"]:
            raise InterruptedError("SFT experiment stopped")
        if time.time() > protocol["deadline_unix"]:
            raise TimeoutError("SFT experiment budget")
        if any(sha(ROOT / n) != v for n, v in protocol["source_sha256"].items()):
            raise ValueError("fixed experiment source changed")

    progress("loading")
    policy = GroundedQwenPolicy(
        ROOT / ".tools/models/Qwen3.5-4B",
        temperature=0.6,
        max_pixels=65536,
        rank=8,
        point_pixels=protocol["point_pixels"],
    )
    checkpoint = (
        ROOT / protocol["parent"]
        if args.phase == "train" or args.checkpoint is None
        else args.checkpoint
    )
    policy.restore(checkpoint)
    if (
        checkpoint.resolve() == (ROOT / protocol["parent"]).resolve()
        and parameter_digest(policy.model) != protocol["parent_weights_sha256"]
    ):
        raise ValueError("parent weights changed")
    if args.head:
        policy.load_head(checkpoint)
        policy.point_enabled = True
    dump(
        out / "initial-proof.json",
        {
            "checkpoint": str(checkpoint),
            "trunk_sha256": parameter_digest(policy.model),
            "head_enabled": policy.point_enabled,
            "head_sha256": state_digest(policy.point_head),
            "physical_gpu": state["physical_gpu"],
        },
    )
    ctx = None
    try:
        if args.phase == "train":
            # Deliberate objective change: preserve parent but use fresh SFT Adam moments.
            policy.optimizer = torch.optim.AdamW(
                [p for p in policy.model.parameters() if p.requires_grad],
                lr=protocol["ce_lr"],
                weight_decay=0,
            )
            policy.reference = FrozenReference(
                policy, ROOT / protocol["kl"]["reference_checkpoint"], protocol["kl"]
            )
            ctx = DistributedContext(0, 1, gradient_backend="nccl", timeout_s=1800)
            groups = defaultdict(list)
            for row in values["train"]:
                groups[row["kind"]].append(row)
            replay_root = ROOT / ".tools/behavior-corrections-v2"
            replay = [
                x
                for x in rows(replay_root / "train.jsonl")
                if x["kind"] in {"repetition_main", "repetition_critic"}
            ]
            rng = random.Random(20261214)
            baseline = dict(policy.baselines)
            initial_head = state_digest(policy.point_head)
            for step in range(protocol["ce_steps"]):
                guard()
                progress("main_ce", ce_active_step=step)
                selected = [
                    (source, rng.choice(groups["native_post_return_fire"])),
                    (
                        source,
                        rng.choice(
                            groups["post_return_button"] + groups["post_return_fire"]
                        ),
                    ),
                    (
                        source,
                        rng.choice(
                            groups["post_return_keyboard"]
                            + groups["post_return_productive_skip"]
                        ),
                    ),
                    (replay_root, replay[step // 4 % len(replay)])
                    if step % 4 == 0
                    else (source, rng.choice(groups["native_start_after_return"])),
                ]
                samples = []
                for j, (folder, row) in enumerate(selected):
                    inputs = {
                        k: v.detach().cpu()
                        for k, v in policy.encode(reconstruct(folder, row)).items()
                    }
                    tokens = torch.tensor(
                        policy.processor.tokenizer.encode(
                            json.dumps(row["target"], separators=(",", ":")),
                            add_special_tokens=False,
                        )
                    )
                    if not 1 <= tokens.numel() <= 96:
                        raise ValueError("teacher action exceeds generation contract")
                    samples.append(
                        Sample(
                            step * 100 + j,
                            policy.version,
                            row["role"],
                            inputs,
                            tokens,
                            None,
                        )
                    )
                update = update_ppo(
                    policy,
                    samples,
                    [None] * len(samples),
                    ctx,
                    lr=protocol["ce_lr"],
                    cfg=protocol["kl"],
                    ppo=protocol["ppo"],
                    objective="supervised",
                )
                if not update["updated"] or policy.baselines != baseline:
                    raise ValueError("invalid supervised update or game EMA changed")
                append(
                    out / "ce-updates.jsonl",
                    {"step": step, "row_ids": [r["id"] for _, r in selected], **update},
                )
                state["ce_steps"] = step + 1
                if (step + 1) % 16 == 0:
                    policy.save(out / f"ce-step-{step + 1:03d}", {"ce_step": step + 1})
                progress("main_ce_saved")
            policy.save(
                out / "after-main-ce",
                {"ce_steps": state["ce_steps"], "optimizer_reset_for_sft": True},
            )
            trunk_sha = parameter_digest(policy.model)
            # Cache only after CE: no stale trunk features and no target xy in the forward.
            caches = {}
            for split, limit in [
                ("train", protocol["head_train_points"]),
                ("validation", protocol["head_val_points"]),
            ]:
                candidates = [x for x in values[split] if x["points"]]
                random.Random(916000 + (split == "validation")).shuffle(candidates)
                records = []
                for row in candidates[:limit]:
                    guard()
                    progress(
                        "visual_feature_cache", cache_split=split, cached=len(records)
                    )
                    request = reconstruct(source, row)
                    size = viewport(request)
                    for point, slot in zip(row["points"], pointer_slots(row["target"])):
                        features = policy.features(request, row["target"], slot)
                        records.append(
                            {
                                **features,
                                "id": row["id"],
                                "target": torch.tensor(
                                    [
                                        point["xy"][0] / (size[0] - 1),
                                        point["xy"][1] / (size[1] - 1),
                                    ]
                                ),
                                "box": point["box"],
                                "size": size,
                                "kind": row["kind"],
                            }
                        )
                torch.save(
                    {"trunk_sha256": trunk_sha, "records": records},
                    out / f"{split}-features.pt",
                )
                caches[split] = records
            assert parameter_digest(policy.model) == trunk_sha
            head_opt = torch.optim.AdamW(
                policy.point_head.parameters(),
                lr=protocol["head_lr"],
                weight_decay=0.001,
            )
            best = None
            best_opt = None
            best_mse = float("inf")
            best_step = 0

            def validation():
                predictions = []
                targets = []
                hits = []
                policy.point_head.eval()
                with torch.no_grad():
                    for offset in range(0, len(caches["validation"]), 16):
                        batch = caches["validation"][offset : offset + 16]
                        packed = pack_features(batch, policy.model.device)
                        xy, _ = policy.point_head(*packed)
                        predictions.extend(xy.cpu().tolist())
                        targets.extend(x["target"].tolist() for x in batch)
                        for uv, x in zip(xy.cpu().tolist(), batch):
                            box = x["box"]
                            w, h = x["size"]
                            xx, yy = uv[0] * (w - 1), uv[1] * (h - 1)
                            if box:
                                hits.append(
                                    box[0] <= xx <= box[2] and box[1] <= yy <= box[3]
                                )
                mse = float(
                    torch.nn.functional.mse_loss(
                        torch.tensor(predictions), torch.tensor(targets)
                    )
                )
                return {"mse": mse, "box_hits": sum(hits), "box_cases": len(hits)}

            initial_validation = validation()
            dump(out / "head-validation-before.json", initial_validation)
            for step in range(protocol["head_steps"]):
                guard()
                policy.point_head.train()
                batch = rng.sample(
                    caches["train"],
                    min(protocol["head_batch_size"], len(caches["train"])),
                )
                packed = pack_features(batch, policy.model.device)
                target = torch.stack([x["target"] for x in batch]).to(
                    policy.model.device
                )
                xy, probabilities = policy.point_head(*packed)
                loss, metrics = point_loss(
                    xy,
                    probabilities,
                    packed[2],
                    target,
                    torch.ones(
                        len(batch), dtype=torch.bool, device=policy.model.device
                    ),
                    heatmap_weight=protocol["heatmap_weight"],
                )
                head_opt.zero_grad(set_to_none=True)
                loss.backward()
                grad = torch.nn.utils.clip_grad_norm_(
                    policy.point_head.parameters(), 1, error_if_nonfinite=True
                )
                if not torch.isfinite(loss) or not torch.isfinite(grad):
                    raise ValueError("nonfinite point training")
                head_opt.step()
                state["head_steps"] = step + 1
                append(
                    out / "point-updates.jsonl",
                    {
                        "step": step,
                        "loss": float(loss.detach()),
                        "grad_norm": float(grad),
                        **metrics,
                    },
                )
                if (step + 1) % 100 == 0:
                    result = validation()
                    append(out / "head-validation.jsonl", {"step": step + 1, **result})
                    if result["mse"] < best_mse:
                        best_mse, best_step = result["mse"], step + 1
                        best = cpu_copy(policy.point_head.state_dict())
                        best_opt = cpu_copy(head_opt.state_dict())
                    policy.reference.verify()
                    progress(
                        "point_mse", head_validation=result, best_head_step=best_step
                    )
            policy.point_head.load_state_dict(best)
            head_opt.load_state_dict(best_opt)
            policy.point_updates = best_step
            policy.point_trained = True
            policy.version += 1
            assert (
                parameter_digest(policy.model) == trunk_sha
                and state_digest(policy.point_head) != initial_head
            )
            policy.reference.verify()
            policy.point_enabled = False
            policy.save_grounded(
                out / "final",
                {
                    "head_steps_executed": state["head_steps"],
                    "best_head_step": best_step,
                    "head_before": initial_head,
                    "head_after": state_digest(policy.point_head),
                    "head_validation_before": initial_validation,
                    "head_validation_after": validation(),
                    "main_ce_steps": state["ce_steps"],
                    "game_ema_unchanged": policy.baselines == baseline,
                    "mse_scope": "point head trained on frozen post-CE Qwen visual features",
                },
                head_opt,
            )
            policy.point_enabled = True
            progress("supervised_validation")
            supervised_probe(
                policy, source, values["validation"], out / "supervised-probe.json"
            )
            dump(
                out / "summary.json",
                {**state, "status": "complete", "checkpoint": str(out / "final")},
            )
        else:
            guard()
            progress("supervised_validation")
            supervised_probe(
                policy, source, values["validation"], out / "supervised-probe.json"
            )
            policy.samples.clear()
            policy.calls = []
            frozen = parameter_digest(policy.model)
            head_frozen = state_digest(policy.point_head)
            cfg = copy.deepcopy(protocol["evaluation_config"])
            for game in protocol["evaluation_games"]:
                for seed in protocol["eval_seeds"][: 4 if game == "cavebots" else 2]:
                    guard()
                    progress("actual_game_evaluation", game=game, seed=seed)
                    config = {
                        **cfg,
                        "heldout_games": [game],
                        "eval_seeds": [seed],
                        "seconds": 120 if game == "cavebots" else 60,
                        "save_rollout_tensors": False,
                    }
                    name = f"{game}-{seed}"
                    row, _, _ = play_episode(
                        policy,
                        out,
                        config,
                        game_id=game,
                        seed=seed,
                        label=name,
                        learn=False,
                    )
                    if row["status"] != "complete" or row.get("driver_error"):
                        raise RuntimeError("actual game driver failure")
                    if (
                        parameter_digest(policy.model) != frozen
                        or state_digest(policy.point_head) != head_frozen
                    ):
                        raise ValueError("evaluation mutated physical policy")
                    row.update(
                        variant=label,
                        head_enabled=policy.point_enabled,
                        trunk_sha256=frozen,
                        head_sha256=head_frozen if policy.point_enabled else None,
                    )
                    dump(out / name / "episode.json", row)
                    append(out / "evaluation.jsonl", row)
                    state["eval_done"].append(name)
                    policy.samples.clear()
                    policy.calls = []
            dump(
                out / "summary.json",
                {
                    **state,
                    "variant": label,
                    "checkpoint": str(checkpoint),
                    "status": "complete",
                },
            )
        progress(
            "finished",
            status="complete",
            finished_unix=time.time(),
            policy_version=policy.version,
        )
    except BaseException as exc:
        progress("failed", status="failed", error=repr(exc))
        raise
    finally:
        if ctx is not None:
            ctx.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--phase", choices=["train", "evaluate"], required=True)
    ap.add_argument("--label")
    ap.add_argument("--checkpoint", type=Path)
    ap.add_argument("--head", action="store_true")
    main(ap.parse_args())
