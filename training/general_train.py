"""Two-GPU shared main/sub-agent PPO for the prepared ability-balanced curriculum."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from . import ROOT
from .general_curriculum import file_sha, scheduled_game, validate_config
from .graph_workflow import append, dump


def preflight(config):
    cfg = validate_config(json.loads(Path(config).read_text()))
    return {
        "ready": True,
        "games": sorted({g for v in cfg["abilities"].values() for g in v}),
        "parent": cfg["parent"],
        "world_size": cfg["world_size"],
        "algorithm": "shared-language token PPO; fully frozen grounding branch",
        "clock": cfg["rollout_mode"],
        "external_fraction": 0.75,
        "launches_training": False,
    }


def worker(args):
    # Mask before importing torch: each torchrun child sees exactly its assigned GPU.
    local = int(os.environ.get("LOCAL_RANK", "0"))
    devices = os.environ.get("CUDA_VISIBLE_DEVICES", "0,1").split(",")
    if len(devices) < int(os.environ.get("WORLD_SIZE", "1")):
        raise ValueError("two distinct visible GPUs required")
    os.environ["CUDA_VISIBLE_DEVICES"] = devices[local]
    os.environ.setdefault("PLAYWRIGHT_BROWSERS_PATH", str(ROOT / ".tools/playwright"))
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    import fcntl
    import shutil
    import signal

    import torch

    from .aligned_rollout import play_aligned_episode
    from .distributed_context import DistributedContext, optimizer_digest
    from .frozen_grounding_policy import FrozenGroundingPolicy
    from .general_rollout import play_general_episode
    from .joint_kl import FrozenReference
    from .joint_policy import parameter_digest
    from .joint_ppo import update_ppo

    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if world != 2:
        raise ValueError("launch with torchrun --nproc_per_node=2")
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(
        min(1.0, 24 * 1024**3 / torch.cuda.get_device_properties(0).total_memory)
    )
    ctx = DistributedContext(rank, world, gradient_backend="nccl", timeout_s=1800)
    cfg = json.loads(args.config.read_text())
    out = args.out.resolve()
    lock = None
    stop = {"requested": False}
    signal.signal(signal.SIGTERM, lambda *_: stop.update(requested=True))
    signal.signal(signal.SIGINT, lambda *_: stop.update(requested=True))
    try:
        ctx.stage("validate-ready", lambda: validate_config(cfg))

        def acquire():
            nonlocal lock
            if rank == 0:
                lock = (ROOT / "data/state/qwen_training.lock").open("a+")
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                out.mkdir(parents=True, exist_ok=False)
            return True

        ctx.stage("exclusive-new-run", acquire)
        rank_out = out / f"rank-{rank}"
        rank_out.mkdir(exist_ok=True)
        if args.smoke:
            cfg.update(
                episodes=(
                    json.loads((args.resume / "policy.json").read_text())["extra"][
                        "next_episode"
                    ]
                    if args.resume
                    else 0
                )
                + 2,
                max_decisions=2,
                seconds=2.0,
                budget_hours=0.5,
            )
            cfg["runtime"].update(max_calls=3, max_depth=2, max_tokens=96)
        torch.manual_seed(cfg["seed"])
        torch.cuda.manual_seed_all(cfg["seed"])
        started = time.time()
        deadline = started + cfg["budget_hours"] * 3600
        snapshot_sources = {
            n: file_sha(ROOT / n)
            for n in [
                "training/general_games.py",
                "training/general_curriculum.py",
                "training/general_rollout.py",
                "training/general_train.py",
                "training/frozen_grounding_policy.py",
                "training/joint_ppo.py",
                "training/joint_policy.py",
                "training/joint_kl.py",
                "training/env.py",
                "submission/delegation.py",
                "submission/delegation_prompts.py",
            ]
        }
        cfg = ctx.broadcast(cfg if rank == 0 else None)

        def load():
            policy = FrozenGroundingPolicy(
                ROOT / cfg["model"],
                revision=cfg["revision"],
                max_pixels=cfg["max_pixels"],
                point_pixels=cfg["point_pixels"],
                temperature=cfg["temperature"],
                lr=cfg["lr"],
                rank=cfg["rank"],
            )
            policy.restore(args.resume or ROOT / cfg["parent"])
            if args.resume:
                binding = json.loads(
                    (args.resume / "frozen_grounding.json").read_text()
                )
                if (
                    Path(binding["checkpoint"]).resolve()
                    != (ROOT / cfg["grounding_parent"]).resolve()
                ):
                    raise ValueError("resume grounding differs")
            else:
                # New reward scales and task mix: keep model827, start fresh Adam/EMA.
                policy.optimizer = torch.optim.AdamW(
                    [p for p in policy.model.parameters() if p.requires_grad],
                    lr=cfg["lr"],
                    weight_decay=0.0,
                )
                policy.baselines = {}
            policy.configure_grounding(ROOT / cfg["grounding_parent"])
            policy.reference = FrozenReference(
                policy, ROOT / cfg["kl"]["reference_checkpoint"], cfg["kl"]
            )
            return policy

        policy, _ = ctx.stage("load-parent-and-frozen-branches", load)
        ctx.same("initial-text-weights", parameter_digest(policy.model))
        ctx.same("initial-grounding", policy.verify_grounding())
        ctx.same("initial-Adam", optimizer_digest(policy.optimizer))
        if args.resume and policy.restored_distributed_rng:
            states = policy.restored_distributed_rng
            if len(states) != world:
                raise ValueError("resume RNG world size differs")
            torch.set_rng_state(states[rank]["torch_rng"])
            torch.cuda.set_rng_state_all(states[rank]["cuda_rng"])
        else:
            torch.manual_seed(cfg["seed"] + rank)
            torch.cuda.manual_seed_all(cfg["seed"] + rank)
        if rank == 0:
            dump(out / "config.json", cfg)
            dump(
                out / "protocol.json",
                {
                    "smoke": args.smoke,
                    "source_sha256": snapshot_sources,
                    "parent": cfg["parent"],
                    "resume": str(args.resume) if args.resume else None,
                    "fixed_grounding": policy.verify_grounding(),
                    "started_unix": started,
                    "deadline_unix": deadline,
                    "fresh_optimizer": args.resume is None,
                },
            )
        index = 0
        updates = 0
        reason = None
        if args.resume:
            meta = json.loads((args.resume / "policy.json").read_text())
            index = meta["extra"]["next_episode"]
            updates = meta["extra"]["updates"]

        def checkpoint(label, next_episode):
            policy.distributed_rng_states = ctx.gather(
                {
                    "torch_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state_all(),
                }
            )

            def save():
                if rank == 0:
                    partial = out / (label + ".partial")
                    policy.save(
                        partial, {"next_episode": next_episode, "updates": updates}
                    )
                    partial.rename(out / label)

            ctx.stage("checkpoint-" + label, save)
            ctx.same("checkpoint-weights", parameter_digest(policy.model))

        def evaluate(label):
            tasks = [(g, s) for g in cfg["eval_games"] for s in cfg["eval_seeds"]]

            def run():
                result = []
                before = parameter_digest(policy.model)
                for j, (game, seed) in enumerate(tasks):
                    if j % world != rank:
                        continue
                    ecfg = {
                        **cfg,
                        "train_games": [],
                        "heldout_games": cfg["eval_games"],
                        "train_seeds": [],
                        "eval_seeds": cfg["eval_seeds"],
                        "seconds": cfg["eval_seconds"],
                        "max_decisions": 128,
                        "reward_balance": {
                            "progress_scale": 1,
                            "progress_cap": 0.2,
                            "stagnation_penalty": 0,
                            "stagnation_image_threshold": 0.006,
                        },
                        "call_cost": 0.00001,
                        "token_cost": 0.0000001,
                        "time_cost": 0.000001,
                        "invalid_cost": 0.001,
                    }
                    row, _, _ = play_aligned_episode(
                        policy,
                        rank_out,
                        ecfg,
                        game_id=game,
                        seed=seed,
                        label=f"{label}-{game}-{seed}",
                        learn=False,
                    )
                    if row["status"] != "complete":
                        raise RuntimeError("real-time evaluation failed")
                    result.append(row)
                    policy.samples.clear()
                    policy.calls = []
                if parameter_digest(policy.model) != before:
                    raise ValueError("evaluation changed weights")
                return result

            def run_external():
                values = []
                before = parameter_digest(policy.model)
                eval_cfg = {**cfg, "seconds": cfg["eval_external_seconds"]}
                for j, game in enumerate(cfg["eval_external_games"]):
                    if j % world != rank:
                        continue
                    row, _, _ = play_general_episode(
                        policy,
                        rank_out,
                        eval_cfg,
                        game_id=game,
                        seed=cfg["eval_seeds"][0],
                        label=f"{label}-external-{game}",
                        learn=False,
                    )
                    if row["status"] != "complete":
                        raise RuntimeError("external evaluation failed")
                    values.append(row)
                    policy.samples.clear()
                    policy.calls = []
                if parameter_digest(policy.model) != before:
                    raise ValueError("external evaluation changed weights")
                return values

            local_result, _ = ctx.stage(label, run)
            all_results = [row for group in ctx.gather(local_result) for row in group]
            if rank == 0:
                dump(
                    out / (label + ".json"),
                    {
                        "mode": "real-time official-game evaluation",
                        "episodes": all_results,
                    },
                )

            ext, _ = ctx.stage(label + "-external", run_external)
            ext_rows = [row for group in ctx.gather(ext) for row in group]
            if rank == 0:
                dump(
                    out / (label + "-external.json"),
                    {
                        "mode": "fixed-step imported-game diagnostics; NOT realtime Kaggle scores",
                        "episodes": ext_rows,
                    },
                )

        def grounding_probe():
            from gga.protocol import tools

            from .main_action_data import main_request
            from .point_head import pack_features, pointer_slots
            from .prepare_behavior_compat import observation

            image = (
                ROOT / ".tools/general-prepare-v1/general_target_v1-train-initial.jpg"
            ).read_bytes()
            obs = observation(
                image,
                {
                    "description": "Click Start to begin target shooting.",
                    "controls": "Click the visible Start button.",
                    "width": 800,
                    "height": 900,
                    "remaining_s": 30,
                    "fps": 20,
                    "grid_frames": 4,
                    "watchdog_frames": 200,
                    "max_keys": 8,
                    "max_steps": 200,
                },
            )
            req = main_request(obs, tools(800, 900))
            action = {"op": "act", "tool": "click", "params": {"x": 100, "y": 100}}
            feature = policy.features(req, action, pointer_slots(action)[0])
            with torch.no_grad():
                xy, _ = policy.point_head(
                    *pack_features([feature], policy.model.device)
                )
            return xy[0].cpu().tolist()

        fixed_xy = None
        if args.smoke:
            fixed_xy, _ = ctx.stage(
                "frozen-grounding-point-probe-before", grounding_probe
            )
            ctx.same("point-before-parity", [round(x, 6) for x in fixed_xy])
        checkpoint("initial", index)
        if not args.smoke:
            evaluate("baseline")
        while index < cfg["episodes"]:
            reason = None
            if any(ctx.gather(stop["requested"])):
                reason = "requested_stop"
            if time.time() >= deadline - 60:
                reason = "wall_budget"
            if shutil.disk_usage(out).free < cfg["minimum_free_gib"] * 1024**3:
                reason = "disk_guard"
            if any(file_sha(ROOT / n) != v for n, v in snapshot_sources.items()):
                reason = "source_changed"
            reasons = ctx.gather(reason)
            if any(reasons):
                break
            episode = index + rank
            group, game = scheduled_game(episode, cfg["seed"])
            if args.smoke:
                group, game = [
                    ("timing", "general_gravity_v1"),
                    ("resources", "general_tower_v2"),
                ][rank]
            seed = cfg["train_seed_start"] + episode

            def rollout(game=game, seed=seed, episode=episode):
                value = play_general_episode(
                    policy,
                    rank_out,
                    cfg,
                    game_id=game,
                    seed=seed,
                    label=f"episode-{episode:06d}-{game}",
                    diagnostic=args.smoke,
                )
                if value[0]["status"] != "complete":
                    raise RuntimeError(str(value[0]["error"]))
                return value

            result, _ = ctx.stage("two-GPU-game-rollout", rollout)
            row, samples, returns = result
            progress = min(1.0, (time.time() - started) / (cfg["budget_hours"] * 3600))
            lr = cfg["lr"] + (cfg["lr_final"] - cfg["lr"]) * progress
            lr = ctx.broadcast(lr if rank == 0 else None)
            update = update_ppo(
                policy, samples, returns, ctx, lr=lr, cfg=cfg["kl"], ppo=cfg["ppo"]
            )
            ctx.same("frozen-grounding-after-step", policy.verify_grounding())
            policy.reference.verify()
            index += world
            if update["updated"]:
                updates += 1
            append(
                rank_out / "episodes.jsonl",
                {**row, "ability": group, "global_episode": episode},
            )
            if rank == 0:
                append(out / "updates.jsonl", update)
                dump(
                    out / "run-state.json",
                    {
                        "status": "running",
                        "training_active": True,
                        "next_episode": index,
                        "updates": updates,
                        "policy_version": policy.version,
                        "world_size": world,
                        "smoke": args.smoke,
                    },
                )
            policy.samples.clear()
            policy.calls = []
            if updates and updates % cfg["save_every"] == 0:
                checkpoint(f"checkpoint-{index:06d}", index)
            if not args.smoke and index % cfg["eval_every"] == 0:
                evaluate(f"evaluation-{index:06d}")
            if args.smoke:
                after_xy, _ = ctx.stage(
                    "frozen-grounding-point-probe-after", grounding_probe
                )
                ctx.same("point-after-parity", [round(x, 6) for x in after_xy])
                roles = update.get("roles", {})
                if (
                    not update["updated"]
                    or roles.get("main", 0) < 1
                    or not any(n > 0 for role, n in roles.items() if role != "main")
                ):
                    raise ValueError(
                        "smoke requires a real shared main/sub-agent PPO update"
                    )
                if max(abs(a - b) for a, b in zip(fixed_xy, after_xy)) > 1e-6:
                    raise ValueError(
                        "grounding mapping drifted while language PPO changed"
                    )
                if rank == 0:
                    dump(
                        out / "frozen-grounding-probe.json",
                        {
                            "before": fixed_xy,
                            "after": after_xy,
                            "unchanged_after_language_PPO": True,
                            "head_RL_trainable": False,
                            "text_weights_changed": update["weights_changed"],
                            "roles": roles,
                        },
                    )
                break
        checkpoint("final", index)
        if not args.smoke:
            evaluate("final-evaluation")
        if rank == 0:
            dump(
                out / "run-state.json",
                {
                    "status": "complete",
                    "training_active": False,
                    "next_episode": index,
                    "updates": updates,
                    "policy_version": policy.version,
                    "world_size": world,
                    "smoke": args.smoke,
                    "reason": reason or "episode_cap",
                },
            )
    except BaseException:
        if rank == 0 and out.exists():
            dump(
                out / "failure.json",
                {"status": "failed", "training_active": False, "time": time.time()},
            )
        raise
    finally:
        if lock is not None:
            lock.close()
        ctx.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--config", type=Path, default=ROOT / "config/general_training_v1.json"
    )
    ap.add_argument("--out", type=Path, default=ROOT / "runs/general-training-v1")
    ap.add_argument("--preflight", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--resume", type=Path)
    args = ap.parse_args()
    if args.preflight:
        print(json.dumps(preflight(args.config), indent=2))
        return
    worker(args)


if __name__ == "__main__":
    main()
