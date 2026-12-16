"""Paired short PPO experiment from a frozen parent; each arm owns one GPU."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import signal
import time
from collections import defaultdict
from pathlib import Path

import torch
from transformers import AutoProcessor

from scripts.eval_delegation_prompt import reconstruct

from . import ROOT
from .distributed_context import DistributedContext, optimizer_digest
from .graph_workflow import append, dump
from .joint_kl import FrozenReference
from .joint_online import play_episode
from .joint_policy import JointQwenPolicy, Sample, parameter_digest
from .joint_ppo import update_ppo
from .long_state import CheckpointSlots


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def rows(path):
    return [json.loads(s) for s in path.read_text().splitlines() if s.strip()]


def data_records(root):
    meta = json.loads((root / "manifest.json").read_text())
    if meta["status"] != "ready":
        raise ValueError("correction data incomplete")
    if any(sha(root / n) != v for n, v in meta["files_sha256"].items()):
        raise ValueError("correction data changed")
    values = rows(root / "train.jsonl")
    if any(x["game"] == "cavebots" for x in values):
        raise ValueError("heldout leakage")
    return values, meta


def run(args):
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(
        21 * 1024**3 / torch.cuda.get_device_properties(0).total_memory
    )
    root = args.root.resolve()
    protocol = json.loads((root / "protocol.json").read_text())
    arm = args.arm
    out = root / arm
    out.mkdir(exist_ok=True)
    plan = protocol["arms"][arm]
    cfg = {**protocol["base_config"], **plan["config"]}
    cfg["ppo"] = protocol["ppo"]
    cfg["max_pixels"] = plan["pixels"]
    initial = ROOT / protocol["parent"]
    if (
        sha(initial / "adapter/adapter_model.safetensors")
        != protocol["parent_adapter_file_sha256"]
    ):
        raise ValueError("parent changed")
    p = None
    state_path = out / "progress.json"
    state = {
        "phase": "loading",
        "arm": arm,
        "pid": os.getpid(),
        "gpu": int(os.environ["GGA_PHYSICAL_GPU"]),
        "eval_done": [],
        "sft_step": 0,
        "train_round": 0,
        "ppo_updates": 0,
        "ppo_optimizer_steps": 0,
        "sft_updates": 0,
        "status": "running",
        "started_unix": time.time(),
    }
    slots = CheckpointSlots(out)
    previous = slots.load() if args.resume else None
    if previous:
        state.update(previous["long_state"])
    stop = {"requested": False}

    def signal_stop(sig, frame):
        stop["requested"] = True

    signal.signal(signal.SIGTERM, signal_stop)
    signal.signal(signal.SIGINT, signal_stop)

    def progress(phase, **kw):
        state.update(phase=phase, policy_version=getattr(p, "version", None), **kw)
        state["heartbeat_utc"] = (
            __import__("datetime").datetime.now(__import__("datetime").UTC).isoformat()
        )
        dump(state_path, state)

    def guard():
        if stop["requested"]:
            raise InterruptedError("experiment stop requested")
        if time.time() > protocol["deadline_unix"]:
            raise TimeoutError("short experiment wall budget")
        if any(sha(ROOT / n) != v for n, v in protocol["source_sha256"].items()):
            raise ValueError("experiment source changed")

    progress("loading")
    p = JointQwenPolicy(
        ROOT / ".tools/models/Qwen3.5-4B",
        temperature=cfg["temperature"],
        max_pixels=plan["pixels"],
        rank=cfg["rank"],
        lr=protocol["learning_rate"],
    )
    p.restore(
        previous["checkpoint"] if previous else initial, allow_resolution_change=True
    )
    if not previous and parameter_digest(p.model) != protocol["parent_weights_sha256"]:
        raise ValueError("initial parent weights mismatch")
    if (
        not previous
        and optimizer_digest(p.optimizer) != protocol["parent_optimizer_sha256"]
    ):
        raise ValueError("initial optimizer mismatch")
    p.reference = FrozenReference(
        p,
        ROOT / cfg["kl"]["reference_checkpoint"],
        cfg["kl"],
        allow_resolution_change=True,
    )
    p.stats.update(
        algorithm="PPO-Clip-short-AB",
        experiment_arm=arm,
        experiment_protocol_sha256=sha(root / "protocol.json"),
    )
    default_processor = p.processor
    processors = {plan["pixels"]: p.processor}
    if not previous:
        dump(
            out / "initial-proof.json",
            {
                "policy_version": p.version,
                "weights": parameter_digest(p.model),
                "optimizer": optimizer_digest(p.optimizer),
                "reference": p.stats["kl_reference"],
                "physical_gpu": state["gpu"],
                "input_max_pixels": plan["pixels"],
            },
        )
    ctx = DistributedContext(0, 1, gradient_backend="nccl", timeout_s=1800)

    def commit(phase):
        p.processor = default_processor
        state["policy_version"] = p.version
        state["phase"] = phase
        state["weights_sha256"] = parameter_digest(p.model)
        state["optimizer_sha256"] = optimizer_digest(p.optimizer)
        p.reference.verify()
        slots.commit(p, state)
        progress(phase)

    def runtime(which):
        c = {**protocol["base_config"], **protocol["arms"][which]["config"]}
        c["max_pixels"] = protocol["arms"][which]["pixels"]
        pixels = c["max_pixels"]
        if pixels not in processors:
            processors[pixels] = AutoProcessor.from_pretrained(
                ROOT / ".tools/models/Qwen3.5-4B",
                max_pixels=pixels,
                min_pixels=3136,
                local_files_only=True,
            )
        p.processor = processors[pixels]
        return c

    def warmup():
        # Unlabelled existing public screenshots only; no weight/optimizer updates.
        for game in ["off_line", "asteroid_capitalist", "blarglike", "cavebots"]:
            candidates = (
                sorted(
                    (ROOT / "runs/joint-official-ppo-v1").glob("train-*" + game + "*")
                )
                if game != "cavebots"
                else sorted(
                    (ROOT / "runs/joint-official-ppo-v1").glob(
                        "final-evaluation-cavebots-*"
                    )
                )
            )
            f = candidates[0]
            line = json.loads((f / "transitions.jsonl").read_text().splitlines()[0])
            call = line["calls"][0]
            req = reconstruct(f, call)
            req["max_tokens"] = 96
            req["metadata"] = {"agent_role": call["role"]}
            p.complete(req)
            p.samples.clear()
            p.calls = []
        p.reference.verify()

    def grounding(stage):
        path = out / f"grounding-{stage}.json"
        if path.exists():
            return
        dataset = ROOT / protocol["correction_data"]
        values = rows(dataset / "grounding-eval.jsonl")
        result = []
        for i, value in enumerate(values):
            torch.manual_seed(950000 + i)
            torch.cuda.manual_seed_all(950000 + i)
            request = reconstruct(dataset, value)
            request["max_tokens"] = 96
            request["metadata"] = {"agent_role": "main"}
            response = p.complete(request)
            text = response["choices"][0]["message"]["content"]
            try:
                v = json.loads(text)
            except ValueError:
                v = {}
            box = value["verification"]["box"]
            params = v.get("params", {}) if isinstance(v, dict) else {}
            hit = bool(
                isinstance(v, dict)
                and v.get("tool") == "click"
                and isinstance(params.get("x"), (int, float))
                and isinstance(params.get("y"), (int, float))
                and box[0] <= params["x"] <= box[2]
                and box[1] <= params["y"] <= box[3]
            )
            result.append({"id": value["id"], "response": text, "hit": hit})
            p.samples.clear()
            p.calls = []
        dump(
            path,
            {
                "stage": stage,
                "policy_version": p.version,
                "hits": sum(x["hit"] for x in result),
                "total": len(result),
                "rows": result,
            },
        )

    def evaluate(stage, which, game, seed, seconds):
        key = f"{stage}-{which}-{game}-{seed}"
        if key in state["eval_done"]:
            return
        guard()
        c = runtime(which)
        c.update(
            heldout_games=[game],
            eval_seeds=[seed],
            seconds=seconds,
            save_rollout_tensors=False,
        )
        progress(
            "evaluation",
            active={"stage": stage, "runtime": which, "game": game, "seed": seed},
        )
        frozen = parameter_digest(p.model)
        row, _, _ = play_episode(
            p, out, c, game_id=game, seed=seed, label=key, learn=False
        )
        if row["status"] != "complete":
            raise RuntimeError("evaluation driver failure")
        if parameter_digest(p.model) != frozen:
            raise ValueError("evaluation changed weights")
        row.update(
            stage=stage,
            runtime_arm=which,
            trained_arm=arm,
            weights_sha256=frozen,
            split="unseen_game_fresh_seed"
            if game == "cavebots"
            else "trained_game_fresh_seed",
        )
        dump(out / key / "episode.json", row)
        append(out / "evaluation.jsonl", row)
        p.samples.clear()
        p.calls = []
        state["eval_done"].append(key)
        commit("evaluation_saved")

    try:
        progress("warmup")
        warmup()
        commit("ready")
        for phase in ["before", "after"]:
            if phase == "after":
                # Apply B's verified corrections before PPO, never on evaluation screenshots.
                if arm == "B" and state["sft_step"] < protocol["sft_steps"]:
                    dataset = ROOT / protocol["correction_data"]
                    values, _proof = data_records(dataset)
                    groups = defaultdict(list)
                    for v in values:
                        groups[v["kind"]].append(v)
                    for v in groups.values():
                        random.Random(20261214).shuffle(v)
                    for step in range(state["sft_step"], protocol["sft_steps"]):
                        guard()
                        runtime(arm)
                        progress("correction_sft", sft_active_step=step)
                        chosen = [
                            groups["synthetic_coordinate"][
                                (step * 3 + i) % len(groups["synthetic_coordinate"])
                            ]
                            for i in range(3)
                        ]
                        for kind in [
                            "fresh_verified_start",
                            "repetition_main",
                            "repetition_critic",
                        ]:
                            chosen.append(groups[kind][step % len(groups[kind])])
                        samples = []
                        for i, v in enumerate(chosen):
                            inp = {
                                k: t.detach().cpu()
                                for k, t in p.encode(reconstruct(dataset, v)).items()
                            }
                            tokens = torch.tensor(
                                p.processor.tokenizer.encode(
                                    json.dumps(v["target"], separators=(",", ":")),
                                    add_special_tokens=False,
                                )
                            )
                            if not 1 <= tokens.numel() <= 96:
                                raise ValueError(
                                    "correction target exceeds generation contract"
                                )
                            samples.append(
                                Sample(
                                    10_000_000 + step * 100 + i,
                                    p.version,
                                    v["role"],
                                    inp,
                                    tokens,
                                    None,
                                )
                            )
                        update = update_ppo(
                            p,
                            samples,
                            [None] * len(samples),
                            ctx,
                            lr=protocol["sft_learning_rate"],
                            cfg=cfg["kl"],
                            ppo=protocol["ppo"],
                            objective="supervised",
                        )
                        append(
                            out / "supervised-updates.jsonl",
                            {
                                "step": step,
                                "row_ids": [v["id"] for v in chosen],
                                **update,
                            },
                        )
                        state["sft_step"] = step + 1
                        state["sft_updates"] += int(update["updated"])
                        commit("correction_saved")
                for round_index in range(
                    state["train_round"], protocol["training_episodes"] // 2
                ):
                    guard()
                    runtime(arm)
                    all_samples = []
                    all_returns = []
                    episode_rows = []
                    for offset in range(2):
                        index = 2 * round_index + offset
                        game = protocol["train_games"][
                            index % len(protocol["train_games"])
                        ]
                        seed = protocol["train_seed_start"] + index
                        c = {
                            **cfg,
                            "seconds": protocol["train_seconds"],
                            "train_seeds": [seed],
                            "ppo": protocol["ppo"],
                        }
                        progress(
                            "training_gameplay",
                            active={"round": round_index, "game": game, "seed": seed},
                        )
                        torch.manual_seed(seed + 2_000_000)
                        torch.cuda.manual_seed_all(seed + 2_000_000)
                        name = f"train-{index:03d}-{game}-{seed}"
                        # A crashed incomplete round gets a distinct attempt folder.
                        n = 1
                        base = name
                        while (out / name).exists():
                            n += 1
                            name = base + f"-attempt{n}"
                        if c.get("aligned_rollout"):
                            c["reward_balance"] = {
                                **c["reward_balance"],
                                "progress_scale": protocol["progress_scales"][game],
                            }
                        row, ss, rr = play_episode(
                            p, out, c, game_id=game, seed=seed, label=name, learn=True
                        )
                        if row["status"] != "complete":
                            raise RuntimeError("training driver failure")
                        all_samples += ss
                        all_returns += rr
                        episode_rows.append(row)
                        p.samples.clear()
                        p.calls = []
                    progress("ppo_update", active={"round": round_index})
                    if len(all_samples) > 256:
                        raise ValueError("pilot minibatch budget exceeded")
                    update = update_ppo(
                        p,
                        all_samples,
                        all_returns,
                        ctx,
                        lr=protocol["learning_rate"],
                        cfg=cfg["kl"],
                        ppo=protocol["ppo"],
                    )
                    append(
                        out / "learning.jsonl",
                        {"round": round_index, "episodes": episode_rows, **update},
                    )
                    state["train_round"] = round_index + 1
                    state["ppo_updates"] += int(update["updated"])
                    state["ppo_optimizer_steps"] += update.get("optimizer_steps", 0)
                    commit("ppo_saved")
            runtime(arm)
            grounding(phase)
            for game in protocol["evaluation_games"]:
                seeds = protocol["eval_seeds"][: 4 if game == "cavebots" else 2]
                seconds = (
                    protocol["cave_eval_seconds"]
                    if game == "cavebots"
                    else protocol["eval_seconds"]
                )
                for seed in seeds:
                    evaluate(phase, arm, game, seed, seconds)
        # Cross-runtime Cavebots comparison separates new execution feedback from weights.
        other = "B" if arm == "A" else "A"
        for seed in protocol["eval_seeds"]:
            evaluate(
                "cross_after", other, "cavebots", seed, protocol["cave_eval_seconds"]
            )
        runtime(arm)
        commit("finished")
        state.update(
            status="complete", phase="finished", active=None, finished_unix=time.time()
        )
        dump(state_path, state)
        dump(out / "summary.json", state)
    except BaseException as exc:
        state.update(status="failed", error=repr(exc), phase="failed")
        dump(state_path, state)
        raise
    finally:
        ctx.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--arm", choices=["A", "B"], required=True)
    ap.add_argument("--resume", action="store_true")
    run(ap.parse_args())
