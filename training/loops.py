"""Offline updates, online collect/update cycles and frozen-policy evaluation."""

from __future__ import annotations

import json
import random
from dataclasses import replace
from pathlib import Path

from gga.protocol import Action

from .actions import ActionCatalog
from .dataset import EpisodeWriter, iter_sequences
from .env import BrowserEnv
from .learner import Learner, LearnerConfig
from .policy import CheckpointAgent
from .registry import get_game, list_games
from .replay import ReplayBuffer, Transition, context_features, load_replay


def _write(path, value):
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )


def _training_split(split):
    if split not in {"train", "sample"}:
        raise ValueError(
            "training split must be train or sample; validation/test are held out"
        )


def build_catalog(root: Path, split="train", limit=1024):
    _training_split(split)
    catalog = ActionCatalog.default()
    if limit < len(catalog) or limit > 4096:
        raise ValueError(f"max-actions must be in [{len(catalog)}, 4096]")
    for sequence in iter_sequences(root, 1, split=split):
        row = sequence["transitions"][0]
        if not row["action_accepted"]:
            continue
        info = row["observation"]["info"]
        catalog.add(
            Action(row["action"]["tool"], row["action"]["params"]),
            info["width"],
            info["height"],
            limit=limit,
        )
    return catalog


def _new_or_resume(args, catalog):
    if args.resume:
        learner = Learner.load(args.resume, device=args.device)
        if args.action_catalog and learner.catalog.to_dict() != catalog.to_dict():
            raise ValueError("action vocabulary differs from the checkpoint")
        if args.learning_rate is not None:
            learner.config = replace(learner.config, learning_rate=args.learning_rate)
            for group in learner.optimizer.param_groups:
                group["lr"] = args.learning_rate
        return learner
    return Learner(
        catalog,
        LearnerConfig(
            latent_size=args.latent_size,
            seed=args.seed,
            learning_rate=args.learning_rate
            if args.learning_rate is not None
            else 3e-4,
            reward_scale=args.reward_scale,
            world_weight=args.world_weight,
        ),
        device=args.device,
    )


def _prepare_output(args, mode, learner):
    path = args.output / "latest.pt"
    if path.exists() and (not args.resume or path.resolve() != args.resume.resolve()):
        raise FileExistsError(
            "output already has latest.pt; use a new directory or --resume that checkpoint"
        )
    args.output.mkdir(parents=True, exist_ok=True)
    learner.catalog.save(args.output / "actions.json")
    _write(
        args.output / "run.json",
        {
            "mode": mode,
            "status": "running",
            "device": str(learner.device),
            "algorithm": "discrete-iql-aux-world-model",
            "resume": str(args.resume) if args.resume else None,
            "arguments": {
                key: str(value) if isinstance(value, Path) else value
                for key, value in vars(args).items()
            },
            "config": learner.config.__dict__,
            "actions": len(learner.catalog),
        },
    )


def _load_data(args, learner, buffer, root):
    _training_split(args.split)
    stats = load_replay(root, learner.catalog, buffer, split=args.split)
    if not stats["loaded"] or not any(item.accepted for item in buffer.items):
        raise ValueError(
            f"no accepted, supported training transitions in split {args.split!r}"
        )
    if stats["coverage"] < args.min_action_coverage:
        raise ValueError(
            f"action coverage {stats['coverage']:.1%} is below {args.min_action_coverage:.1%}; increase --max-actions or supply --action-catalog"
        )
    return stats


def _record_metrics(handle, metrics, args):
    handle.write(json.dumps(metrics, allow_nan=False) + "\n")
    handle.flush()
    if metrics["update"] % args.log_every == 0:
        print(json.dumps(metrics, allow_nan=False), flush=True)


def _finish(args, learner, summary):
    learner.save(args.output / "latest.pt", metadata=summary)
    _write(args.output / "summary.json", summary)
    run = json.loads((args.output / "run.json").read_text(encoding="utf-8"))
    run["status"] = summary["status"]
    run["updates"] = learner.updates
    _write(args.output / "run.json", run)
    print(
        json.dumps(
            {**summary, "checkpoint": str(args.output / "latest.pt")}, allow_nan=False
        ),
        flush=True,
    )


def _validate_args(args):
    for name in ("batch_size", "replay_capacity", "checkpoint_every", "log_every"):
        if getattr(args, name) < 1:
            raise ValueError(f"{name} must be positive")
    if not 0 < args.min_action_coverage <= 1:
        raise ValueError("min-action-coverage must be in (0, 1]")


def train_offline(args):
    _validate_args(args)
    _training_split(args.split)
    if args.updates < 1:
        raise ValueError("updates must be positive")
    if args.action_catalog:
        catalog = ActionCatalog.load(args.action_catalog)
    elif args.resume:
        catalog = None
    else:
        catalog = build_catalog(args.data, args.split, args.max_actions)
    learner = _new_or_resume(args, catalog)
    buffer = ReplayBuffer(args.replay_capacity, args.seed)
    stats = _load_data(args, learner, buffer, args.data)
    _prepare_output(args, "offline", learner)
    summary = {
        "mode": "offline",
        "status": "complete",
        "data": stats,
        "replay_size": len(buffer),
    }
    try:
        with (args.output / "metrics.jsonl").open("a", encoding="utf-8") as metrics:
            for _ in range(args.updates):
                values = learner.update(buffer.sample(args.batch_size, learner.device))
                _record_metrics(metrics, values, args)
                if learner.updates % args.checkpoint_every == 0:
                    learner.save(args.output / "latest.pt", metadata=summary)
    except BaseException:
        summary["status"] = "interrupted"
        raise
    finally:
        summary["updates"] = learner.updates
        _finish(args, learner, summary)
    return 0


def _games(selection, store):
    ids = [
        row["id"]
        for row in list_games(store)
        if selection == "all" or row["split"] == selection
    ]
    if not ids:
        if selection in {"all", "sample", "train", "validation", "test"}:
            raise ValueError(f"no games registered in {selection!r}")
        ids = selection.split(",")
    return [get_game(game_id, store) for game_id in ids]


def train_online(args):
    _validate_args(args)
    if (
        args.steps < 1
        or args.updates_per_step < 1
        or args.warmup < 0
        or not 0 <= args.epsilon <= 1
    ):
        raise ValueError(
            "steps/updates-per-step must be positive; warmup >= 0 and epsilon in [0, 1]"
        )
    definitions = _games(args.games, args.store)
    for definition in definitions:
        _training_split(definition.split)
    catalog = (
        ActionCatalog.load(args.action_catalog)
        if args.action_catalog
        else ActionCatalog.default()
    )
    learner = _new_or_resume(args, catalog)
    buffer = ReplayBuffer(args.replay_capacity, args.seed)
    prefill = (
        _load_data(args, learner, buffer, args.prefill_data)
        if args.prefill_data
        else None
    )
    _prepare_output(args, "online", learner)
    policy = CheckpointAgent(learner=learner, deterministic=False)
    rng = random.Random(args.seed)
    summary = {
        "mode": "online",
        "status": "complete",
        "environment_steps": 0,
        "episodes": 0,
        "prefill": prefill,
    }
    try:
        with (args.output / "metrics.jsonl").open("a", encoding="utf-8") as metrics:
            while summary["environment_steps"] < args.steps:
                definition = definitions[summary["episodes"] % len(definitions)]
                seed = args.seed + summary["episodes"]
                with (
                    BrowserEnv(
                        definition,
                        max_seconds=args.seconds,
                        step_frames=args.step_frames,
                        seed=seed,
                    ) as env,
                    EpisodeWriter(
                        args.output / "episodes",
                        game_id=definition.spec.id,
                        provenance=definition.provenance,
                        split=definition.split,
                        seed=seed,
                        policy="online-iql",
                    ) as writer,
                ):
                    result = env.reset()
                    writer.start(result)
                    previous_image = result.observation.image
                    if result.terminated or result.truncated:
                        raise RuntimeError(
                            "game ended during loading; no online transitions can be collected"
                        )
                    while (
                        not (result.terminated or result.truncated)
                        and summary["environment_steps"] < args.steps
                    ):
                        observation = result.observation
                        if (
                            len(buffer) < max(1, args.warmup)
                            or rng.random() < args.epsilon
                        ):
                            index = rng.randrange(len(learner.catalog))
                            action = learner.catalog.decode(
                                index,
                                observation.info["width"],
                                observation.info["height"],
                            )
                            action.meta = {"source": "exploration", "action_id": index}
                            policy.previous = observation.image
                            policy.last_elapsed = observation.elapsed_s
                        else:
                            action = policy.step(observation, env.tools())
                            index = action.meta["action_id"]
                        following = env.step(action)
                        summary["environment_steps"] += 1
                        # The learner's step budget is also a time-limit boundary.
                        if (
                            summary["environment_steps"] == args.steps
                            and not following.terminated
                        ):
                            following = replace(following, truncated=True)
                        writer.append(action, following)
                        buffer.add(
                            Transition(
                                previous_image,
                                observation.image,
                                following.observation.image,
                                context_features(observation),
                                context_features(following.observation),
                                index,
                                following.reward,
                                following.terminated,
                                following.truncated,
                                following.observation.last_action.get("ok", False),
                                following.observation.elapsed_s - observation.elapsed_s,
                                following.info["reading"]["state"] != "unavailable",
                            )
                        )
                        previous_image = observation.image
                        result = following
                        if len(buffer) >= max(1, args.warmup):
                            for _ in range(args.updates_per_step):
                                values = learner.update(
                                    buffer.sample(args.batch_size, learner.device)
                                )
                                values["environment_step"] = summary[
                                    "environment_steps"
                                ]
                                values["replay_size"] = len(buffer)
                                _record_metrics(metrics, values, args)
                                if learner.updates % args.checkpoint_every == 0:
                                    learner.save(
                                        args.output / "latest.pt", metadata=summary
                                    )
                    summary["episodes"] += 1
    except BaseException:
        summary["status"] = "interrupted"
        raise
    finally:
        summary["updates"] = learner.updates
        summary["replay_size"] = len(buffer)
        _finish(args, learner, summary)
    return 0


def evaluate(args):
    if args.episodes < 1:
        raise ValueError("episodes must be positive")
    learner = Learner.load(
        args.checkpoint, device=args.device, optimizer=False, restore_rng=False
    )
    policy = CheckpointAgent(learner=learner)
    records = []
    args.output.mkdir(parents=True, exist_ok=True)
    for definition in _games(args.games, args.store):
        for episode in range(args.episodes):
            seed = args.seed + episode
            with (
                BrowserEnv(
                    definition,
                    max_seconds=args.seconds,
                    step_frames=args.step_frames,
                    seed=seed,
                ) as env,
                EpisodeWriter(
                    args.output / "episodes",
                    game_id=definition.spec.id,
                    provenance=definition.provenance,
                    split=definition.split,
                    seed=seed,
                    policy=f"checkpoint:{args.checkpoint}",
                ) as writer,
            ):
                result = env.reset()
                writer.start(result)
                while not (result.terminated or result.truncated):
                    action = policy.step(result.observation, env.tools())
                    result = env.step(action)
                    writer.append(action, result)
                records.append(
                    {
                        "game": definition.spec.id,
                        "seed": seed,
                        "score": result.info["normalized_score"],
                        "reading": result.info["reading"],
                        "episode": str(writer.path),
                    }
                )
    scores = [record["score"] for record in records if record["score"] is not None]
    summary = {
        "checkpoint": str(args.checkpoint),
        "updates": learner.updates,
        "episodes": records,
        "mean_local_score": sum(scores) / len(scores) if scores else None,
    }
    _write(args.output / "evaluation.json", summary)
    print(json.dumps(summary, ensure_ascii=False, allow_nan=False), flush=True)
    return 0
