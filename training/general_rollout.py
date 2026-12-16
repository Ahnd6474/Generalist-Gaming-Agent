"""Fixed-step joint main/sub-agent rollouts for imported and official games."""

from __future__ import annotations

import time
from collections import Counter
from dataclasses import asdict, replace

from submission.delegation import DelegationConfig
from submission.llm_interface import LLMConfig

from .behavior_feedback import CorrectedDelegatingAgent
from .env import BrowserEnv
from .general_curriculum import GeneralReward
from .graph_workflow import append, dump, public_obs
from .joint_policy import discounted_returns
from .registry import get_game


def play_general_episode(
    policy, out, cfg, *, game_id, seed, label, diagnostic=False, learn=True
):
    allowed = {g for values in cfg["abilities"].values() for g in values}
    if learn and (
        game_id not in allowed
        or not cfg["train_seed_start"] <= seed < cfg["train_seed_stop"]
    ):
        raise ValueError("game/seed outside training split")
    if not learn and (
        game_id not in cfg["eval_external_games"] or seed not in cfg["eval_seeds"]
    ):
        raise ValueError("game/seed outside evaluation split")
    game = get_game(game_id)
    folder = out / label
    folder.mkdir(parents=True, exist_ok=False)
    agent_cfg = replace(
        DelegationConfig(**cfg["runtime"]), diagnostic_delegate_first=diagnostic
    )
    agent = CorrectedDelegatingAgent(
        policy,
        LLMConfig(
            model="Qwen/Qwen3.5-4B",
            max_images=1,
            max_tokens=agent_cfg.max_tokens,
            timeout_s=30,
        ),
        agent_cfg,
    )
    agent.diagnostic_decision_id = 1 if diagnostic else None
    start = len(policy.samples)
    version = policy.version
    rows = []
    error = None
    first_playing = None
    reward = GeneralReward(
        cfg.get("reward_references", {}).get(game_id, game.spec.scoring["reference"]),
        floor=cfg.get("reward_floors", {}).get(
            game_id, game.spec.scoring.get("floor", 0)
        ),
        metric_key=cfg.get("reward_metrics", {}).get(game_id),
    )
    with BrowserEnv(
        game, max_seconds=cfg["seconds"], step_frames=cfg["step_frames"], seed=seed
    ) as env:
        try:
            result = env.reset()
            reward.update(result.info["reading"])
            for step in range(cfg["max_decisions"]):
                if result.terminated or result.truncated:
                    break
                obs = result.observation
                policy.calls = []
                began = time.monotonic()
                action = agent.step(obs, env.tools())
                latency = time.monotonic() - began
                calls = list(policy.calls)
                # No virtual game time passes during inference in this mode.
                # Apply exactly this action, then sample its effect interval.
                next_result = env.step(action)
                reading = next_result.info["reading"]
                ids = [c["sample_id"] for c in calls]
                tokens = sum(
                    c["response"].get("usage", {}).get("completion_tokens", 0)
                    for c in calls
                )
                invalid = (
                    not next_result.observation.last_action.get("ok", False)
                    or action.meta.get("source") == "delegating_fallback"
                )
                value, parts = reward.update(
                    reading, calls=len(ids), tokens=tokens, invalid=invalid
                )
                if first_playing is None and reading["state"] == "playing":
                    first_playing = next_result.observation.elapsed_s
                row = {
                    "step": step,
                    "observation": public_obs(folder, obs),
                    "action": asdict(action),
                    "post_effect_observation": public_obs(
                        folder, next_result.observation
                    ),
                    "sample_ids": ids,
                    "tokens": tokens,
                    "inference_s": latency,
                    "duration_s": max(
                        0, next_result.observation.elapsed_s - obs.elapsed_s
                    ),
                    "reading_after": reading,
                    "reward": value,
                    "reward_parts": parts,
                    "execution": next_result.observation.last_action,
                    "trace": agent.last_trace,
                }
                append(folder / "transitions.jsonl", row)
                rows.append(row)
                result = next_result
                print(
                    "GENERAL_PLAY",
                    label,
                    step,
                    action.tool,
                    round(latency, 3),
                    flush=True,
                )
        except Exception as exc:  # noqa: BLE001 -- quarantine failed native episodes
            error = {"type": type(exc).__name__, "message": str(exc)}
    samples = policy.samples[start:]
    if rows and rows[-1]["reading_after"]["state"] == "menu" and error is None:
        rows[-1]["reward"] = (rows[-1]["reward"] or 0) - 0.02
        rows[-1]["reward_parts"]["startup_failure"] = -0.02
        # Finalization is separate from the already-written transition record.
        dump(
            folder / "terminal-adjustment.json",
            {"step": rows[-1]["step"], "startup_failure": -0.02},
        )
    discounted = discounted_returns(
        [x["reward"] for x in rows],
        [x["duration_s"] for x in rows],
        cfg["gamma_per_second"],
    )
    credit = {sid: v for row, v in zip(rows, discounted) for sid in row["sample_ids"]}
    # Calls generated before a failed/unexecuted input are never fabricated zero-reward samples.
    returns = [credit.get(s.id) if error is None else None for s in samples]
    if len(credit) != sum(len(x["sample_ids"]) for x in rows):
        raise ValueError("duplicate credit IDs")
    if policy.version != version:
        raise ValueError("policy changed during rollout")
    summary = {
        "game": game_id,
        "seed": seed,
        "learn": learn,
        "split": "train" if learn else "evaluation-only",
        "status": "failed" if error else "complete",
        "error": error,
        "policy_version": version,
        "mode": "fixed-step; NOT a realtime Kaggle score",
        "raw_best": max((x["reading_after"]["value"] for x in rows), default=0),
        "score": reward.best,
        "steps": len(rows),
        "calls": len(samples),
        "roles": dict(Counter(s.role for s in samples)),
        "first_playing_s": first_playing,
        "model_samples_with_reward": sum(x is not None for x in returns),
        "shared_weights": True,
        "benchmark_evaluation": False,
    }
    dump(folder / "episode.json", summary)
    dump(
        folder / "credit.json",
        {
            "samples": [
                {"id": s.id, "role": s.role, "return": v}
                for s, v in zip(samples, returns)
            ]
        },
    )
    return summary, samples, returns
