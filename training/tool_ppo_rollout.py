"""Execution-aligned, unpaused rollout with explicitly decomposed training reward."""

from __future__ import annotations

import os
import time
from dataclasses import asdict, replace

from gga.game import Game
from gga.protocol import EpisodeEnded

from submission.delegation import DelegationConfig
from submission.llm_interface import LLMConfig

from .behavior_feedback import image_change, repeated_count
from .env import TrainingBrowser
from .graph_workflow import append, dump, public_obs, sft_request
from .grounded_tool_agent import GroundedToolAgent as MotorDelegatingAgent
from .joint_online import BestScoreReward
from .joint_policy import discounted_returns
from .registry import get_game
from .startup_reward import StartupReward
from .tool_ppo_credit import call_credit, initial_fingerprint


def fresh_after_effect(game, execution, settle_frames=4):
    """D3's first picture is pre-input. Wait for a later grid picture, unpaused."""
    obs = game.get_observation()
    target = execution.get("frame", obs.frame) + settle_frames
    for _ in range(32):
        if (
            obs.frame >= target
            or obs.info.get("remaining_s") == 0
            or game.is_terminal()
        ):
            return obs
        obs = game.get_observation()
    raise RuntimeError("post-effect observation did not advance")


def reward_boundary(game, policy_obs):
    """Private reward clock only: do not consume/re-time a new policy handout."""
    from types import SimpleNamespace

    game.get_score()
    frame = game._browser.episode_frame
    return SimpleNamespace(
        frame=frame,
        elapsed_s=frame / policy_obs.info["fps"],
        info={"remaining_s": 0 if game.is_terminal() else None},
    )


def close_interval(pending, obs, reading, tracker, cfg, *, final=False):
    measured = tracker.update(reading)
    duration = max(0.0, obs.elapsed_s - pending["elapsed_s"])
    startup = None
    events = []
    if hasattr(tracker, "startup"):
        startup, events = tracker.startup.transition(
            pending["reading_before"], reading, duration, obs.elapsed_s, final=final
        )
    controls = cfg["reward_balance"]
    scaled = (
        None
        if measured is None
        else min(
            controls["progress_cap"], max(0.0, measured) * controls["progress_scale"]
        )
    )
    cost = (
        cfg["call_cost"] * len(pending["sample_ids"])
        + cfg["token_cost"] * pending["tokens"]
        + cfg["time_cost"] * pending["inference_s"]
        + cfg["invalid_cost"] * int(pending["invalid"])
    )
    stagnant = (
        pending.get("repeat_count", 0) >= 4
        and pending["reading_before"].get("state") == "playing"
        and measured == 0
        and pending.get("visible_change", 1) < controls["stagnation_image_threshold"]
    )
    # No penalty simply for holding a productive action; require visible stagnation.
    stagnation = -controls["stagnation_penalty"] if stagnant else 0.0
    valid = scaled is not None or startup is not None
    pending.update(
        duration_s=duration,
        reading_after=reading,
        reward_end_frame=obs.frame,
        score_delta=measured,
        progress_reward=scaled,
        inference_cost=cost,
        startup_reward=startup,
        startup_events=events,
        stagnation_reward=stagnation,
        game_reward_valid=measured is not None,
        reward_source="aligned_progress+startup+stagnation" if valid else "missing",
        reward=(scaled or 0) + (startup or 0) + stagnation - cost if valid else None,
    )
    return pending


def play_aligned_episode(
    policy, out, cfg, *, game_id, seed, label, learn, diagnostic=False
):
    if learn and not getattr(policy, "supports_tool_ppo", False):
        raise ValueError("tool PPO requires captured sampling probabilities")
    allowed = cfg["train_games"] if learn else cfg["heldout_games"]
    seeds = cfg["train_seeds"] if learn else cfg["eval_seeds"]
    if game_id not in allowed or seed not in seeds:
        raise ValueError("game/seed outside declared split")
    sampling_seed = cfg.get("sampling_seed", seed + 100000)
    policy.torch.manual_seed(sampling_seed)
    policy.torch.cuda.manual_seed_all(sampling_seed)
    game = get_game(game_id)
    browser_class = TrainingBrowser
    if cfg.get("delta_ppo") is not None:
        from .delta_telemetry import DeltaTrainingBrowser, instrument_delta

        game = instrument_delta(game)
        browser_class = DeltaTrainingBrowser
    folder = out / label
    folder.mkdir(parents=True, exist_ok=False)
    os.environ["GGA_SEED"] = str(seed)
    agent_cfg = replace(
        DelegationConfig(**cfg.get("runtime", {})), diagnostic_delegate_first=diagnostic
    )
    agent = MotorDelegatingAgent(
        policy,
        LLMConfig(
            model="Qwen/Qwen3.5-4B",
            max_images=1,
            max_tokens=agent_cfg.max_tokens,
            timeout_s=30,
        ),
        agent_cfg,
    )
    agent.diagnostic_decision_id = None
    g = Game(game_id)
    g.spec, g.reader = game.spec, game.reader
    g._browser = browser_class(game, seed)
    tracker = BestScoreReward(game.spec.scoring)
    if learn:
        tracker.startup = StartupReward(cfg["startup_reward"])
    transitions = []
    pending = None
    start_index = len(policy.samples)
    version = policy.version
    complete = False
    last_obs = None
    first_playing = None
    row = {
        "game": game_id,
        "seed": seed,
        "learn": learn,
        "policy_version": version,
        "seconds": cfg["seconds"],
        "mode": "realtime-unpaused-execution-aligned",
        "split": "declared-tool-GRPO-train" if learn else "declared-evaluation",
        "alignment": "previous action interval ends before the next action is executed",
    }
    dump(folder / "episode.json", {**row, "status": "running"})

    def emit(record):
        transitions.append(record)
        append(folder / "transitions.jsonl", record)

    try:
        g.initialize(
            {"minutes": cfg["seconds"] / 60, "wall_s": max(180, cfg["seconds"] + 120)}
        )
        obs = g.get_observation()
        last_obs = obs
        row["initial_fingerprint"] = initial_fingerprint(obs)
        for step in range(cfg.get("max_decisions", 128)):
            if (
                g.is_terminal()
                or obs.info.get("remaining_s") == 0
                or (
                    cfg.get("delta_ppo") is not None
                    and (g.reading or {}).get("state") == "terminal"
                )
            ):
                break
            policy.calls = []
            started = time.monotonic()
            action = agent.step(obs, g.tools())
            latency = time.monotonic() - started
            calls = [
                {
                    **{k: v for k, v in c.items() if k != "request"},
                    **sft_request(folder, c["request"]),
                }
                for c in policy.calls
            ]
            # Crucial ordering: read/close the previous physical action BEFORE
            # executing this action. Its inference has already elapsed.
            pre = reward_boundary(g, obs)
            # This is a reward-only timestamp, not a picture handed to the LLM.
            last_obs = pre
            reading = dict(g.reading or {})
            ended = (
                g.is_terminal()
                or pre.info.get("remaining_s") == 0
                or (
                    cfg.get("delta_ppo") is not None
                    and reading.get("state") == "terminal"
                )
            )
            if pending is not None:
                emit(close_interval(pending, pre, reading, tracker, cfg, final=ended))
                pending = None
            else:
                tracker.update(reading)
                if hasattr(tracker, "startup"):
                    tracker.startup.initialize(reading)
            base = {
                "step": step,
                "elapsed_s": pre.elapsed_s,
                "policy_elapsed_s": obs.elapsed_s,
                "observation": public_obs(folder, obs),
                "late_grounding_observation": public_obs(
                    folder, agent.finalization_observation
                )
                if agent.finalization_observation is not None
                else None,
                "reading_before": reading,
                "action": asdict(action),
                "trace": agent.last_trace,
                "calls": calls,
                "sample_ids": [c["sample_id"] for c in calls],
                "tokens": sum(
                    c["response"]["usage"]["completion_tokens"] for c in calls
                ),
                "inference_s": latency,
                "repeat_count": repeated_count(list(agent.recent)),
                "invalid": agent.last_trace.get("status") != "complete",
            }
            if ended:
                emit(
                    {
                        **base,
                        "execution": {
                            "ok": False,
                            "error": "episode-ended-before-execution",
                        },
                        "duration_s": 0.0,
                        "reading_after": reading,
                        "reward": None,
                        "reward_source": "unexecuted",
                        "startup_reward": None,
                        "startup_events": [],
                        "score_delta": None,
                        "inference_cost": 0.0,
                        "game_reward_valid": False,
                    }
                )
                complete = True
                break
            try:
                execution = g.handle_tool(action.tool, action.params)
            except EpisodeEnded:
                emit(
                    {
                        **base,
                        "execution": {
                            "ok": False,
                            "error": "episode-ended-before-execution",
                        },
                        "duration_s": 0.0,
                        "reading_after": reading,
                        "reward": None,
                        "reward_source": "unexecuted",
                        "startup_reward": None,
                        "startup_events": [],
                        "score_delta": None,
                        "inference_cost": 0.0,
                        "game_reward_valid": False,
                    }
                )
                complete = True
                break
            base["execution"] = execution
            base["invalid"] |= not execution.get("ok", False)
            base["elapsed_s"] = execution.get("frame", pre.frame) / obs.info["fps"]
            post = fresh_after_effect(g, execution, cfg.get("settle_frames", 4))
            last_obs = post
            base["post_effect_observation"] = public_obs(folder, post)
            base["visible_change"] = image_change(obs.image, post.image)
            g.get_score()
            current = dict(g.reading or {})
            before_detail, after_detail = (
                reading.get("details", {}),
                current.get("details", {}),
            )
            if (
                cfg.get("delta_ppo") is not None
                and after_detail.get("__delta_input_blocked", 0)
                > before_detail.get("__delta_input_blocked", 0)
                and after_detail.get("__delta_input_accepted", 0)
                == before_detail.get("__delta_input_accepted", 0)
            ):
                # Native terminal happened between the pre-read and input dispatch.
                # Observe that tiny interval under OLD control, then mask this reply.
                gap = {
                    **base,
                    "elapsed_s": pre.elapsed_s,
                    "action": {
                        "tool": "skip",
                        "params": {},
                        "meta": {"source": "native_terminal_gap"},
                    },
                    "calls": [],
                    "sample_ids": [],
                    "tokens": 0,
                    "inference_s": 0.0,
                    "trace": {},
                    "invalid": False,
                    "repeat_count": 0,
                    "execution": {
                        "ok": False,
                        "error": "observed-old-control-terminal-gap",
                    },
                }
                emit(close_interval(gap, post, current, tracker, cfg, final=True))
                emit(
                    {
                        **base,
                        "step": step + 1,
                        "elapsed_s": post.elapsed_s,
                        "reading_before": current,
                        "reading_after": current,
                        "execution": {
                            "ok": False,
                            "error": "episode-ended-before-execution",
                        },
                        "duration_s": 0.0,
                        "reward": None,
                        "reward_source": "unexecuted",
                        "startup_reward": None,
                        "startup_events": [],
                        "score_delta": None,
                        "inference_cost": 0.0,
                        "game_reward_valid": False,
                    }
                )
                complete = True
                break
            if first_playing is None and (g.reading or {}).get("state") == "playing":
                first_playing = post.elapsed_s
            pending = base
            obs = post
            print(
                "ALIGNED_PLAY",
                label,
                step,
                action.tool,
                base["repeat_count"],
                round(latency, 3),
                flush=True,
            )
        complete = True
    except EpisodeEnded:
        complete = True
    finally:
        if pending is not None and last_obs is not None:
            last_obs = reward_boundary(g, obs)
            emit(
                close_interval(
                    pending, last_obs, dict(g.reading or {}), tracker, cfg, final=True
                )
            )
        g.stop()
        samples = policy.samples[start_index:]
        row.update(
            status="complete" if complete and not g.driver_error else "failed",
            score=g.get_score(),
            raw_best=g.best_value,
            steps=len(transitions),
            driver_error=g.driver_error,
            render_stats=g.render_stats,
            roles={
                x: sum(s.role == x for s in samples)
                for x in sorted({s.role for s in samples})
            },
            model_calls=len(samples),
            tokens=sum(s.tokens.numel() for s in samples),
            first_playing_observation_s=first_playing,
            native_terminal=(g.reading or {}).get("state") == "terminal",
        )
        if hasattr(tracker, "startup"):
            row["startup"] = tracker.startup.summary()
        dump(folder / "episode.json", row)
    if policy.version != version:
        raise ValueError("weights changed during rollout")
    if learn and cfg.get("save_rollout_tensors", True):
        policy.torch.save(
            {
                "policy_version": version,
                "samples": [
                    {
                        "id": s.id,
                        "role": s.role,
                        "inputs": s.inputs,
                        "tokens": s.tokens,
                        "behavior_logps": s.old_logps,
                    }
                    for s in samples
                ],
            },
            folder / "rollout.pt",
        )
    rewards = [t["reward"] for t in transitions]
    returns = discounted_returns(
        rewards, [t["duration_s"] for t in transitions], cfg["gamma_per_second"]
    )
    by_id = {
        sid: value for t, value in zip(transitions, returns) for sid in t["sample_ids"]
    }
    if set(by_id) != {s.id for s in samples} or len(by_id) != len(samples):
        raise ValueError("sample/credit mismatch")
    sample_returns = [
        by_id[s.id] if row["status"] == "complete" else None for s in samples
    ]
    dump(
        folder / "credit.json",
        {
            "policy_version": version,
            "transition_returns": returns,
            "samples": [
                {"sample_id": s.id, "role": s.role, "return": v}
                for s, v in zip(samples, sample_returns)
            ],
        },
    )
    ledger = call_credit(transitions, cfg)
    expected = {s.id for s in samples}
    if {c["sample_id"] for c in ledger["calls"]} != expected:
        raise ValueError("call ledger/sample mismatch")
    if learn and any(not s.inputs or s.old_logps is None for s in samples):
        raise ValueError("inference-only sample in training rollout")
    dump(folder / "tool-credit.json", ledger)
    if cfg.get("delta_ppo") is not None:
        from .action_delta import RewardIntegrityError, credit, events

        if cfg.get("local_delta") is not None:
            from functools import partial

            from . import local_delta

            events = local_delta.events
            credit = partial(local_delta.credit, local_config=cfg["local_delta"])

        try:
            delta = credit(
                transitions,
                events(game_id, transitions, game.spec.scoring, cfg["delta_ppo"]),
                ledger,
                cfg["delta_ppo"],
            )
            dump(folder / "delta-credit.json", delta)
            row["delta_ppo"] = {
                "valid": True,
                "nonzero_events": delta["nonzero_events"],
                "nonzero_returns": delta["nonzero_returns"],
                "event_total": delta["event_total"],
                "unowned_event_count": delta["unowned_event_count"],
            }
        except RewardIntegrityError as exc:
            row["delta_ppo"] = {"valid": False, "error": str(exc)}
            dump(folder / "delta-credit.json", row["delta_ppo"])
    row["call_cost_total"] = ledger["total_call_cost"]
    row["effect_credit_intervals"] = sum(
        bool(r["effect_owner_sample_ids"]) for r in ledger["intervals"]
    )
    row["eligible_sample_ids"] = [
        c["sample_id"] for c in ledger["calls"] if c["eligible_for_update"]
    ]
    dump(folder / "episode.json", row)
    return row, samples, sample_returns
