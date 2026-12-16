"""Register external web games, verify readers and collect offline trajectories."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
from dataclasses import replace
from pathlib import Path

from gga.agent_worker import load_agent
from gga.protocol import Action

from . import ROOT
from .dataset import EpisodeWriter, iter_sequences
from .env import BrowserEnv
from .learn_cli import add_commands
from .registry import DEFAULT_STORE, fetch_zip, get_game, import_game, list_games


class RandomAgent:
    def __init__(self, seed):
        self.random = random.Random(seed)
        self.turn = 0
        self.last_elapsed = float("inf")
        self.game_id = ""

    def step(self, obs, tools):
        if obs.elapsed_s < self.last_elapsed or (
            obs.elapsed_s == self.last_elapsed and not obs.last_action
        ):
            self.turn = 0
        self.last_elapsed = obs.elapsed_s
        self.turn += 1
        if self.turn == 1 and self.game_id in {"asteroid_capitalist", "cavebots"}:
            # Training sample menus only; hidden games must be handled from pixels.
            return Action(
                "click",
                {"x": 800, "y": 625 if self.game_id == "asteroid_capitalist" else 335},
            )
        if self.turn <= 2:
            return Action("press_key", {"key": "Space" if self.turn == 1 else "Enter"})
        if self.random.random() < 0.25:
            return Action(
                "click",
                {
                    "x": self.random.randrange(obs.info["width"]),
                    "y": self.random.randrange(obs.info["height"]),
                },
            )
        key = self.random.choice(["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown"])
        return Action(
            "sequence",
            {
                "steps": [
                    {"keys": [key], "duration_frames": 4},
                    {"keys": [], "buttons": [], "duration_frames": 0},
                ]
            },
        )


def _collect(args):
    selected = [
        row["id"]
        for row in list_games(args.store)
        if args.games == "all" or row["split"] == args.games
    ]
    if not selected:
        if args.games in {"all", "sample", "train", "validation", "test"}:
            raise ValueError(f"no games registered in {args.games!r}")
        selected = args.games.split(",")
    if args.episodes < 1:
        raise ValueError("episodes must be positive")
    learn_router = getattr(args, "learn_graph_router", None)
    reward_scale = getattr(args, "graph_reward_scale", 1.0)
    if not math.isfinite(reward_scale) or reward_scale <= 0:
        raise ValueError("graph reward scale must be positive and finite")
    if learn_router and args.agent != "graph-legacy":
        raise ValueError("--learn-graph-router is legacy-only; use --agent graph-legacy, or training.joint_online for shared-Qwen RL")
    definitions = [(game_id, get_game(game_id, args.store)) for game_id in selected]
    if learn_router and any(
        definition.split != "train" for _, definition in definitions
    ):
        raise ValueError(
            "router learning requires train games; validation/test/sample are evaluation only"
        )
    if args.agent == "random":
        agent = RandomAgent(args.seed)
    elif args.agent in {"graph", "subagents"}:
        from submission.delegation import DelegatingAgent

        agent = DelegatingAgent()
    elif args.agent == "graph-legacy":
        from submission.call_graph import GraphConfig
        from submission.graph_interface import GraphAgent

        path = os.getenv("GGA_GRAPH_CONFIG")
        graph_config = GraphConfig.load(path) if path else GraphConfig()
        # Collection/evaluation never explores or updates unless explicitly requested.
        graph_config = replace(graph_config, explore=bool(learn_router), seed=args.seed)
        agent = GraphAgent(graph_config=graph_config)
        if learn_router and learn_router.exists():
            agent.router.load(learn_router)
    elif args.agent == "llm":
        from submission.llm_interface import LLMAgent

        agent = LLMAgent()
    else:
        agent = load_agent(args.agent)
    failed = 0
    for game_id, definition in definitions:
        if isinstance(agent, RandomAgent):
            agent.game_id = game_id
        for episode in range(args.episodes):
            seed = args.seed + episode
            with EpisodeWriter(
                args.output,
                game_id=game_id,
                provenance=definition.provenance,
                split=definition.split,
                seed=seed,
                policy=args.agent,
            ) as writer:
                try:
                    with BrowserEnv(
                        definition,
                        seed=seed,
                        max_seconds=args.seconds,
                        step_frames=args.step_frames,
                    ) as env:
                        result = env.reset()
                        writer.start(result)
                        while not (result.terminated or result.truncated):
                            action = agent.step(result.observation, env.tools())
                            result = env.step(action)
                            if learn_router:
                                if (
                                    result.reward is not None
                                    and result.observation.last_action.get("ok")
                                ):
                                    feedback = agent.feedback(
                                        action.meta["graph"]["decision_id"],
                                        result.reward * reward_scale,
                                    )
                                    action.meta["graph_feedback"] = feedback
                                    agent.save_router(learn_router)
                                else:
                                    action.meta["graph_feedback"] = {
                                        "skipped": "missing reward or rejected action"
                                    }
                            writer.append(action, result)
                    writer.finish()
                except Exception as error:  # noqa: BLE001 - quarantine a failed episode and continue other games
                    failed += 1
                    writer.finish(error=f"{type(error).__name__}: {str(error)[:300]}")
                print(
                    json.dumps(
                        {
                            "episode": str(writer.path),
                            "status": writer.metadata["status"],
                            "transitions": writer.metadata["transitions"],
                            "score": writer.metadata.get("normalized_score"),
                            "error": writer.metadata.get("error"),
                        },
                        ensure_ascii=False,
                    ),
                    flush=True,
                )
    return 1 if failed else 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path, default=DEFAULT_STORE)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="list sample and imported games")
    add = commands.add_parser("import", help="copy and pin a local HTML5 game bundle")
    add.add_argument("--source", type=Path, required=True)
    add.add_argument("--id", required=True)
    add.add_argument("--entry", default="index.html")
    add.add_argument("--reader", type=Path, required=True)
    add.add_argument("--description", required=True)
    add.add_argument("--controls", required=True)
    add.add_argument("--license", required=True)
    add.add_argument("--source-url", default="")
    add.add_argument("--width", type=int, default=640)
    add.add_argument("--height", type=int, default=640)
    add.add_argument("--reference", type=float, default=1)
    add.add_argument(
        "--direction", choices=["maximize", "minimize"], default="maximize"
    )
    add.add_argument("--floor", type=float, default=0)
    add.add_argument(
        "--split", choices=["train", "validation", "test"], default="train"
    )
    add.add_argument("--family", help="keep versions of one game together in one split")
    fetch = commands.add_parser(
        "fetch", help="download and extract an explicitly pinned HTTPS ZIP"
    )
    fetch.add_argument("--url", required=True)
    fetch.add_argument("--sha256", required=True)
    fetch.add_argument("--output", type=Path, required=True)
    collect = commands.add_parser("collect", help="record image/action/reward episodes")
    collect.add_argument(
        "--games",
        default="sample",
        help="sample, train, validation, test, all or comma-separated ids",
    )
    collect.add_argument(
        "--agent", default="random", help="random, llm, graph/subagents (call-return), graph-legacy, or path to an Agent file"
    )
    collect.add_argument(
        "--learn-graph-router",
        type=Path,
        help="explicit train-only online router learning; save/resume this checkpoint",
    )
    collect.add_argument(
        "--graph-reward-scale",
        type=float,
        default=1.0,
        help="multiply measured rewards before router learning; normalize per task",
    )
    collect.add_argument("--episodes", type=int, default=1)
    collect.add_argument("--seconds", type=float, default=30)
    collect.add_argument("--step-frames", type=int, default=4)
    collect.add_argument("--seed", type=int, default=0)
    collect.add_argument("--output", type=Path, default=ROOT / "data" / "trajectories")
    check = commands.add_parser(
        "check-dataset", help="verify episode chains and JPEG hashes"
    )
    check.add_argument("path", type=Path)
    check.add_argument("--split")
    add_commands(commands)
    args = parser.parse_args(argv)
    try:
        if args.command == "list":
            print(json.dumps(list_games(args.store), indent=2, ensure_ascii=False))
        elif args.command == "import":
            path = import_game(
                args.source,
                game_id=args.id,
                entry=args.entry,
                reader_file=args.reader,
                description=args.description,
                controls=args.controls,
                license_name=args.license,
                source_url=args.source_url,
                viewport=(args.width, args.height),
                reference=args.reference,
                direction=args.direction,
                floor=args.floor,
                split=args.split,
                family=args.family,
                store=args.store,
            )
            print(path)
        elif args.command == "fetch":
            print(fetch_zip(args.url, args.output, args.sha256))
        elif args.command == "collect":
            return _collect(args)
        elif args.command in {"train-offline", "train-online", "evaluate"}:
            try:
                from .loops import evaluate, train_offline, train_online
            except ModuleNotFoundError as error:
                if error.name == "torch":
                    parser.exit(1, "PyTorch is required: uv sync --extra learn\n")
                raise
            return {
                "train-offline": train_offline,
                "train-online": train_online,
                "evaluate": evaluate,
            }[args.command](args)
        else:
            count = sum(1 for _ in iter_sequences(args.path, 1, split=args.split))
            print(json.dumps({"verified_transitions": count}))
    except (TypeError, ValueError, OSError, RuntimeError) as error:
        parser.exit(1, f"{type(error).__name__}: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
