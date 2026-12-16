"""Evaluate a frozen adapter, collect verified node targets, and train a graph router.

All four public games are evaluation-only. The initial recovery/route-learning
pilot uses separately registered external_2048_v2. It does not update Qwen.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import statistics
import time
from dataclasses import asdict, replace
from pathlib import Path

from gga.game import Game
from gga.protocol import Action, EpisodeEnded

from submission.call_graph import AdaptiveRouter, GraphConfig
from submission.graph_interface import GraphAgent
from submission.llm_interface import LLMAgent, LLMConfig

from . import ROOT
from .env import BrowserEnv, RewardTracker, TrainingBrowser
from .graph_learning import episode_update
from .graph_teacher import BOARD_JS, labels, propose, verified_spawn
from .registry import get_game


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False))
    temp.replace(path)


def append(path, value):
    with Path(path).open("a", encoding="utf8") as f:
        f.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")


def image_file(root, data):
    digest = hashlib.sha256(data).hexdigest()
    path = root / "images" / f"{digest}.jpg"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.write_bytes(data)
    return str(path.relative_to(root))


def public_obs(root, obs):
    return {
        "image": image_file(root, obs.image),
        "image_sha256": hashlib.sha256(obs.image).hexdigest(),
        "elapsed_s": obs.elapsed_s,
        "frame": obs.frame,
        "info": obs.info,
        "held": obs.held,
        "program": obs.program,
        "program_left_s": obs.program_left_s,
        "last_action": obs.last_action,
    }


def sft_request(root, request):
    messages = []
    images = []
    for m in request["messages"]:
        text = m["content"]
        if isinstance(text, list):
            parts = []
            for item in text:
                if item["type"] == "image_url":
                    images.append(
                        image_file(
                            root,
                            base64.b64decode(item["image_url"]["url"].split(",", 1)[1]),
                        )
                    )
                    parts.append("<image>")
                elif item["type"] == "text":
                    parts.append(item["text"])
            text = "\n".join(parts)
        messages.append({"role": m["role"], "content": text})
    return {"messages": messages, "images": images}


class TraceGraphAgent(GraphAgent):
    def step(self, obs, tools):
        result = super().step(obs, tools)
        self.choice = self._feedback[1] if self._feedback else None
        return result


def graph_cost(config, trace):
    return (
        config.call_penalty * trace["calls"]
        + config.token_penalty * trace["charged_completion_tokens"]
        + config.latency_penalty * trace["latency_ms"] / 1000
    )


def finalize_transition(folder, pending, obs, reading, tracker, terminal=False):
    reward, _ = tracker.update(reading)
    pending.update(
        next_observation=public_obs(folder, obs),
        reading_after=reading,
        reward=reward,
        reward_valid=reward is not None,
        terminated=terminal,
        truncated=False,
    )
    pending["action_accepted"] = bool(pending["execution"].get("ok"))
    append(folder / "transitions.jsonl", pending)
    return reward if pending["action_accepted"] else None


def realtime_episode(
    backend,
    out,
    *,
    game_id,
    seed,
    seconds,
    variant,
    graph_config=None,
    router=None,
    learn=False,
    max_decisions=512,
):
    game = get_game(game_id)
    if learn and (game.split != "train" or not graph_config.explore):
        raise ValueError("training needs a registered train game and exploration")
    folder = out / f"{variant}-{game_id}-{seed}"
    folder.mkdir(parents=True, exist_ok=False)
    os.environ["GGA_SEED"] = str(seed)
    cfg = LLMConfig(
        model="Qwen3.5-4B-frozen", max_tokens=128, max_images=1, timeout_s=30
    )
    agent = (
        TraceGraphAgent(backend, cfg, graph_config, router)
        if graph_config
        else LLMAgent(backend, cfg)
    )
    # The official constructor only accepts sample ids; initialize its driver state,
    # then replace both spec and browser before any page is loaded.
    g = Game(game_id if game.split == "sample" else "off_line")
    g._loop_thread.name = f"Game-{game_id}"
    g.spec = game.spec
    g.reader = game.reader
    g._browser = TrainingBrowser(game, seed)
    tracker = RewardTracker(game.spec.scoring)
    pending = None
    choices = []
    rewards = []
    costs = []
    durations = []
    latencies = []
    actions = []
    failures = []
    row = {
        "game": game_id,
        "split": game.split,
        "variant": variant,
        "seed": seed,
        "mode": "realtime",
        "seconds_budget": seconds,
        "status": "initializing",
        "policy_updates": 0,
        "adapter_precision": backend.stats["quantization"],
    }
    dump(folder / "episode.json", row)
    completed = False
    previous_obs = None
    last_obs = None
    last_reading = None
    started_seen = False
    pending_choice = None
    try:
        g.initialize({"minutes": seconds / 60, "wall_s": max(180, seconds + 120)})
        tools = g.tools()
        row["status"] = "running"
        for step in range(max_decisions):
            if g.is_terminal():
                break
            obs = g.get_observation()
            last_obs = obs
            g.get_score()
            reading = dict(g.reading or {})
            started_seen |= reading.get("state") in {"playing", "terminal"}
            if pending is not None:
                reward = finalize_transition(folder, pending, obs, reading, tracker)
                if learn and pending_choice is not None:
                    choices.append(pending_choice)
                    reference = game.spec.scoring["reference"] - game.spec.scoring.get(
                        "floor", 0
                    )
                    rewards.append(None if reward is None else reward / reference)
                    costs.append(
                        graph_cost(graph_config, pending["action"]["meta"]["graph"])
                    )
                    durations.append(max(0, obs.elapsed_s - previous_obs.elapsed_s))
                pending = None
            else:
                tracker.update(reading)
            if obs.info.get("remaining_s") == 0:
                break
            backend.calls = []
            started = time.monotonic()
            action = agent.step(obs, tools)
            latency = time.monotonic() - started
            latencies.append(latency)
            execution = g.handle_tool(action.tool, action.params)
            calls = []
            for call in backend.calls:
                calls.append(
                    {
                        **sft_request(folder, call["request"]),
                        "response": call["response"],
                        "latency_s": call["latency_s"],
                    }
                )
            pending = {
                "step": step,
                "observation": public_obs(folder, obs),
                "reading_before": reading,
                "action": asdict(action),
                "execution": execution,
                "inference_s": latency,
                "model_calls": calls,
            }
            pending_choice = agent.choice if graph_config else None
            if pending_choice is not None:
                pending["router_choice"] = asdict(pending_choice)
            previous_obs = obs
            actions.append({"tool": action.tool, "params": action.params})
            reason = None
            if action.meta.get("source", "").endswith("fallback"):
                reason = "invalid_or_late_model_output"
            elif not execution.get("ok"):
                reason = "rejected_or_late_action"
            elif len(actions) >= 4 and all(x == actions[-1] for x in actions[-4:]):
                reason = "repeated_action_candidate"
            if reason:
                failure = {
                    "step": step,
                    "reason": reason,
                    "game": game_id,
                    "split": game.split,
                    "training_eligible": game.split == "train",
                    "observation": pending["observation"],
                    "action": asdict(action),
                    "note": "Candidate diagnostic; repetition alone is not proof of an incorrect action.",
                }
                failures.append(failure)
                append(folder / "failures.jsonl", failure)
            dump(folder / "episode.json", {**row, "steps": step + 1})
            print(
                "PLAY",
                variant,
                game_id,
                seed,
                step,
                action.tool,
                round(latency, 2),
                flush=True,
            )
        # Read the last actual frame before stopping; score readers stay outside inputs.
        if pending is not None and last_obs is not None:
            try:
                last_obs = g.get_observation()
            except EpisodeEnded:
                pass
            g.get_score()
            last_reading = dict(g.reading or {})
            reward = finalize_transition(
                folder, pending, last_obs, last_reading, tracker, g.is_terminal()
            )
            if learn and pending_choice is not None:
                choices.append(pending_choice)
                reference = game.spec.scoring["reference"] - game.spec.scoring.get(
                    "floor", 0
                )
                rewards.append(None if reward is None else reward / reference)
                costs.append(
                    graph_cost(graph_config, pending["action"]["meta"]["graph"])
                )
                durations.append(max(0, last_obs.elapsed_s - previous_obs.elapsed_s))
        completed = True
    except EpisodeEnded:
        # Normal harness time limit. Any unmeasured suffix is kept out of learning.
        completed = True
    finally:
        g.stop()
        row.update(
            status="complete" if completed and not g.driver_error else "failed",
            steps=len(actions),
            score=g.get_score(),
            raw_best=g.best_value,
            started=started_seen
            or any(
                (g.render_stats or {}).get("state_s", {}).get(s, 0) > 0
                for s in ("playing", "terminal")
            ),
            driver_error=g.driver_error,
            render_stats=g.render_stats,
            latency_mean_s=statistics.mean(latencies) if latencies else None,
            latency_p95_s=sorted(latencies)[
                min(len(latencies) - 1, int(0.95 * len(latencies)))
            ]
            if latencies
            else None,
            failure_candidates=len(failures),
            note="Local independent reader, not an official Kaggle submission score.",
        )
        if learn and completed and not g.driver_error and choices:
            update = episode_update(
                router, choices, rewards, costs, durations, split=game.split
            )
            router.save(out / "router.json")
            row.update(policy_updates=router.updates, router_update=update)
            append(out / "router-learning.jsonl", {"episode": folder.name, **update})
        dump(folder / "episode.json", row)
        print("EPISODE", json.dumps(row, ensure_ascii=False), flush=True)
    return row


def node_targets(agent, obs, tools, config, values):
    """Build targets through the exact runtime request builder, before execution."""
    unique = {}
    for graph in config.graphs:
        outputs = {}
        for node in graph.ordered():
            request = agent.build_node_request(obs, tools, node, outputs)
            target = values[node.role]
            if node.role != "action":
                outputs[node.id] = target
            key = hashlib.sha256(
                json.dumps(request, sort_keys=True).encode()
            ).hexdigest()
            unique[key] = (node.role, request, target, graph.name)
    return list(unique.values())


def collect_recoveries(backend, out, config, *, seed, steps=48):
    game = get_game("external_2048_v2")
    if game.split != "train":
        raise ValueError("correction collection requires train split")
    folder = out / f"correction-{game.spec.id}-{seed}"
    folder.mkdir(parents=True, exist_ok=False)
    dataset = out / "node-data"
    dataset.mkdir(exist_ok=True)
    os.environ["GGA_SEED"] = str(seed)
    helper = GraphAgent(
        backend,
        LLMConfig(
            model="Qwen3.5-4B-frozen", max_tokens=128, max_images=1, timeout_s=30
        ),
        replace(config, explore=False),
    )
    student = LLMAgent(backend, helper.config)
    failure = None
    accepted = 0
    attempts = 0
    with BrowserEnv(game, max_seconds=steps * 0.4, step_frames=8, seed=seed) as env:
        result = env.reset()
        for step in range(steps):
            if result.terminated or result.truncated:
                break
            obs = result.observation
            board = env._runner.run(env.browser.page.evaluate(BOARD_JS))
            if step % 4 == 0:
                backend.calls = []
                action = student.step(obs, env.tools())
                following = env.step(action)
                after = env._runner.run(env.browser.page.evaluate(BOARD_JS))
                failure = (
                    "invalid_model_output"
                    if action.meta.get("source") == "llm_fallback"
                    else "no_tile_motion"
                    if board == after
                    else None
                )
                event = {
                    "step": step,
                    "observation": public_obs(folder, obs),
                    "action": asdict(action),
                    "next_observation": public_obs(folder, following.observation),
                    "reward": following.reward,
                    "reason": failure,
                }
                append(folder / "student-transitions.jsonl", event)
                if failure:
                    append(folder / "failures.jsonl", event)
                result = following
                continue
            proposal = propose(board)
            if proposal is None:
                break
            action_dict, predicted, gain = proposal
            values = labels(board, action_dict, gain, failure)
            helper._begin_step(obs)
            targets = node_targets(helper, obs, env.tools(), config, values)
            following = env.step(
                Action(
                    action_dict["tool"],
                    action_dict["params"],
                    {"source": "weak_2048_teacher"},
                )
            )
            after = env._runner.run(env.browser.page.evaluate(BOARD_JS))
            valid = (
                following.observation.last_action.get("ok") is True
                and verified_spawn(predicted, after)
                and following.reward is not None
                and following.reward == gain
            )
            attempts += 1
            verification = {
                "episode": folder.name,
                "step": step,
                "split": "train",
                "family": game.provenance["family"],
                "game": game.spec.id,
                "teacher": "visible-dom-greedy-v1",
                "teacher_quality": "weak local heuristic; no optimality claim",
                "uncertainty_label": "neutral 0.5, not calibrated probability",
                "previous_failure": failure,
                "verified": valid,
                "predicted_merge_gain": gain,
                "measured_reward": following.reward,
                "source_content_id": game.provenance["content_id"],
                "observation_sha256": hashlib.sha256(obs.image).hexdigest(),
                "observed_game_time": obs.elapsed_s,
            }
            append(
                folder / "teacher-transitions.jsonl",
                {
                    **verification,
                    "action": action_dict,
                    "observation": public_obs(folder, obs),
                    "next_observation": public_obs(folder, following.observation),
                },
            )
            if valid:
                accepted += 1
                for role, request, target, route in targets:
                    record = sft_request(dataset, request)
                    record["messages"].append(
                        {
                            "role": "assistant",
                            "content": json.dumps(target, ensure_ascii=False),
                        }
                    )
                    record_id = hashlib.sha256(
                        json.dumps(record, sort_keys=True).encode()
                    ).hexdigest()
                    append(dataset / f"{role}.jsonl", {"id": record_id, **record})
                    append(
                        dataset / "provenance.jsonl",
                        {"id": record_id, "role": role, "route": route, **verification},
                    )
                if failure:
                    append(dataset / "verified-corrections.jsonl", verification)
            result = following
            failure = None
    report = {
        "episode": folder.name,
        "attempts": attempts,
        "accepted_transitions": accepted,
        "split": "train",
        "mode": "fixed_step",
        "note": "Action verified in browser; no improvement in long-horizon score is implied.",
    }
    dump(folder / "episode.json", report)
    return report


def main():
    import math

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--model", default="Qwen/Qwen3.5-4B")
    parser.add_argument("--revision")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--graph-config", type=Path, default=ROOT / "config/graph_curriculum_v1.json"
    )
    parser.add_argument(
        "--phase", choices=["all", "evaluate", "router", "corrections"], default="all"
    )
    parser.add_argument("--seconds", type=float, default=45)
    parser.add_argument("--seeds", type=int, nargs="+", default=[20261210, 20261211])
    parser.add_argument("--train-games", nargs="+", default=["external_2048_v2"])
    parser.add_argument("--router-episodes", type=int, default=6)
    parser.add_argument("--correction-steps", type=int, default=48)
    parser.add_argument("--no-quantize", action="store_true")
    parser.add_argument("--skip-base", action="store_true")
    args = parser.parse_args()
    if (
        not math.isfinite(args.seconds)
        or not 0 < args.seconds <= 600
        or args.router_episodes < 1
        or args.correction_steps < 4
    ):
        raise ValueError("invalid episode budgets")
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError("use a new output version")
    if args.phase in {"all", "router", "corrections"}:
        for game_id in args.train_games:
            if get_game(game_id).split != "train":
                raise ValueError(
                    "router/correction training requires registered train games"
                )
    args.output.mkdir(parents=True, exist_ok=True)
    config = GraphConfig.load(args.graph_config)
    report = {
        "status": "initializing",
        "phase": args.phase,
        "adapter": str(args.adapter),
        "episodes": [],
        "router_training": [],
        "corrections": [],
        "evaluation_games": [
            "off_line",
            "asteroid_capitalist",
            "blarglike",
            "cavebots",
        ],
        "train_games": args.train_games,
        "limits": [
            "Initial recovery teacher covers one external game, not cross-game generalization.",
            "NF4 evaluation, if enabled, approximates BF16 training weights.",
            "Public evaluation failures are quarantined and never become train labels.",
        ],
    }
    dump(args.output / "report.json", report)
    dump(args.output / "router-config.json", asdict(replace(config, explore=False)))
    proof = args.adapter.parent / "proof.json"
    if proof.exists():
        dump(args.output / "model-proof.json", json.loads(proof.read_text()))
    try:
        from .hf_game_backend import HFGameBackend

        backend = HFGameBackend(
            args.model,
            args.adapter,
            revision=args.revision,
            quantize=not args.no_quantize,
        )
        report["backend"] = backend.stats
        report["status"] = "running"
        dump(args.output / "report.json", report)
        with BrowserEnv("external_2048_v2", max_seconds=1, seed=args.seeds[0]) as env:
            obs = env.reset().observation
            warmup = LLMAgent(
                backend, LLMConfig(model="warmup", max_tokens=32, max_images=1)
            )
            request = warmup.build_request(obs, env.tools())
            if hasattr(backend, "warmup"):
                backend.warmup(request)
            else:
                backend.complete(request)
        if args.phase in {"all", "evaluate"}:
            for base in [False] if args.skip_base else [True, False]:
                backend.base_only = base
                for seed in args.seeds:
                    for game_id in report["evaluation_games"]:
                        row = realtime_episode(
                            backend,
                            args.output,
                            game_id=game_id,
                            seed=seed,
                            seconds=args.seconds,
                            variant="base" if base else "current",
                        )
                        report["episodes"].append(row)
                        dump(args.output / "report.json", report)
        backend.base_only = False
        if args.phase in {"all", "router"}:
            router = AdaptiveRouter(config)
            before = [w[:] for w in router.weights]
            for episode in range(args.router_episodes):
                game_id = args.train_games[episode % len(args.train_games)]
                row = realtime_episode(
                    backend,
                    args.output,
                    game_id=game_id,
                    seed=20261300 + episode,
                    seconds=args.seconds,
                    variant="router-train",
                    graph_config=config,
                    router=router,
                    learn=True,
                )
                report["router_training"].append(row)
                dump(args.output / "report.json", report)
            report["router_weights_changed"] = before != router.weights
            eval_config = replace(config, explore=False)
            initial = AdaptiveRouter(eval_config)
            trained = AdaptiveRouter(eval_config)
            trained.load(args.output / "router.json")
            for game_id in args.train_games:
                for seed in [20261400, 20261401]:
                    for name, policy in [
                        ("router-initial", initial),
                        ("router-trained", trained),
                    ]:
                        report["episodes"].append(
                            realtime_episode(
                                backend,
                                args.output,
                                game_id=game_id,
                                seed=seed,
                                seconds=args.seconds,
                                variant=name,
                                graph_config=eval_config,
                                router=policy,
                            )
                        )
                        dump(args.output / "report.json", report)
            if not report["router_weights_changed"]:
                report["router_learning_warning"] = (
                    "No weights changed; do not describe this artifact as a trained router."
                )
        if args.phase in {"all", "corrections"}:
            for seed in [20261500, 20261501]:
                report["corrections"].append(
                    collect_recoveries(
                        backend,
                        args.output,
                        config,
                        seed=seed,
                        steps=args.correction_steps,
                    )
                )
                dump(args.output / "report.json", report)
        report["status"] = "complete"
    except BaseException as exc:
        report.update(status="failed", error_type=type(exc).__name__)
        raise
    finally:
        dump(args.output / "report.json", report)


if __name__ == "__main__":
    main()
