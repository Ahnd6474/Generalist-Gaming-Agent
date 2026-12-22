"""Bounded offline model -> graph/tools -> real browser harness; never trains.

Snapshot A/B uses exactly the same public Observation. Short fixed-step plays
diagnose the interface; they are not official real-time benchmark scores.
"""

from __future__ import annotations

import argparse
import base64
import copy
import hashlib
import html
import json
import os
import statistics
import sys
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from harness_prompts import VARIANTS, apply_variant, parse_diagnostic
from pipeline_common import dump, preflight, sha


def append(path, value):
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")


def public_request(request, folder):
    """Store actual public prompts with image references, without base64 bloat."""
    value = copy.deepcopy(request)
    for message in value["messages"]:
        if not isinstance(message["content"], list):
            continue
        for part in message["content"]:
            if part.get("type") == "image_url":
                url = part["image_url"]["url"]
                if not url.startswith("data:image/"):
                    raise ValueError("inline public image required")
                raw = base64.b64decode(url.split(",", 1)[1], validate=True)
                name = "images/" + hashlib.sha256(raw).hexdigest() + ".jpg"
                (folder / name).write_bytes(raw)
                part.clear()
                part.update(type="image", path=name)
    return value


class TraceBackend:
    """Wrap any complete(request) backend. Keep raw replies and parser failures."""

    def __init__(self, backend, variant, folder):
        self.backend, self.variant, self.folder = backend, variant, folder
        self.calls = []
        self.call_number = 0
        self.step = 0

    def __getattr__(self, name):
        return getattr(self.backend, name)

    def complete(self, request):
        adapted = apply_variant(request, self.variant)
        self.call_number += 1
        entry = {
            "id": self.call_number,
            "step": self.step,
            "variant": self.variant,
            "role": adapted.get("metadata", {}).get("agent_role", "main"),
            "request": public_request(adapted, self.folder),
        }
        started = time.monotonic()
        try:
            response = self.backend.complete(adapted)
            entry.update(response=copy.deepcopy(response), **parse_diagnostic(response))
            processor = getattr(self.backend, "processor", None)
            samples = getattr(self.backend, "samples", [])
            if processor is not None and samples:
                sample = samples[-1]
                entry["prompt_suffix"] = processor.decode(
                    sample.inputs["input_ids"][0, -48:], skip_special_tokens=False
                )
                entry["response_with_special_tokens"] = processor.decode(
                    sample.tokens, skip_special_tokens=False
                )
            return response
        except Exception as exc:
            entry.update(
                backend_error=type(exc).__name__ + ": " + str(exc), json_valid=False
            )
            raise
        finally:
            entry["latency_s"] = time.monotonic() - started
            self.calls.append(entry)
            append(self.folder / "calls.jsonl", entry)


def make_agent(backend, token_budget, max_calls, call_seconds):
    from agent_runtime import install_classes

    from submission.delegation import DelegationConfig
    from submission.llm_interface import LLMConfig

    return install_classes()[0](
        backend,
        LLMConfig(model="harness-backend", max_tokens=token_budget, max_images=1),
        DelegationConfig(
            max_tokens=token_budget,
            max_calls=max_calls,
            max_depth=3,
            max_time_s=call_seconds,
        ),
    )


def result_summary(
    folder, transitions, calls, *, phase, game, seed, variant, initial_sha
):
    latencies = sorted(c["latency_s"] for c in calls)
    fallback = [r for r in transitions if r["trace"].get("status") == "fallback"]
    executed = [r for r in transitions if r.get("executed")]
    return {
        "phase": phase,
        "game": game,
        "seed": seed,
        "variant": variant,
        "status": "complete",
        "decisions": len(transitions),
        "model_calls": len(calls),
        "json_valid_calls": sum(c["json_valid"] for c in calls),
        "roles": dict(Counter(c["role"] for c in calls)),
        "truncated_calls": sum(c.get("finish_reason") == "length" for c in calls),
        "parse_errors": dict(
            Counter(c["parse_error"] for c in calls if c.get("parse_error"))
        ),
        "backend_errors": dict(
            Counter(c["backend_error"] for c in calls if c.get("backend_error"))
        ),
        "fallback_steps": len(fallback),
        "fallback_errors": dict(
            Counter(r["trace"].get("error", "unknown") for r in fallback)
        ),
        "valid_decisions": sum(
            r["trace"].get("status") == "complete" for r in transitions
        ),
        "action_counts": dict(Counter(r["action"]["tool"] for r in transitions)),
        "valid_skip_steps": sum(
            r["action"]["tool"] == "skip" and r["trace"].get("status") == "complete"
            for r in transitions
        ),
        "host_tools": dict(
            Counter(
                e["tool_call"]["name"]
                for r in transitions
                for e in r["trace"].get("events", [])
                if e.get("tool_call")
            )
        ),
        "executed_steps": len(executed),
        "accepted_non_skip_inputs": sum(
            r["action"]["tool"] != "skip" and r["execution"].get("ok", False)
            for r in executed
        ),
        "started": any(
            r.get("reading_after", {}).get("state") == "playing" for r in executed
        ),
        "raw_score_last": executed[-1]["reading_after"].get("value")
        if executed
        else None,
        "latency_mean_s": statistics.mean(latencies) if latencies else None,
        "latency_p95_s": latencies[min(len(latencies) - 1, int(0.95 * len(latencies)))]
        if latencies
        else None,
        "initial_image_sha256": initial_sha,
        "folder": folder.name,
        "official_kaggle_score": False,
        "usable_for_sft": False,
    }


def reseed(backend, seed):
    torch = getattr(backend, "torch", None)
    if torch is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)


def run_case(
    backend,
    env,
    observation,
    folder,
    *,
    phase,
    game,
    seed,
    variant,
    decisions=4,
    token_budget=256,
    max_calls=3,
    call_seconds=30,
    deadline=None,
):
    from training.behavior_feedback import image_change

    folder.mkdir(parents=True, exist_ok=False)
    (folder / "images").mkdir()
    trace = TraceBackend(backend, variant, folder)
    agent = make_agent(trace, token_budget, max_calls, call_seconds)
    rows = []
    initial_sha = hashlib.sha256(observation.image).hexdigest()
    (folder / "initial.jpg").write_bytes(observation.image)
    for index in range(1 if phase == "snapshot" else decisions):
        if deadline is not None and time.monotonic() >= deadline:
            summary = result_summary(
                folder,
                rows,
                trace.calls,
                phase=phase,
                game=game,
                seed=seed,
                variant=variant,
                initial_sha=initial_sha,
            )
            summary["status"] = "paused-wall-budget"
            dump(folder / "summary.json", summary)
            return summary
        trace.step = index
        action = agent.step(observation, env.tools())
        row = {
            "step": index,
            "action": asdict(action),
            "trace": copy.deepcopy(agent.last_trace),
            "executed": phase == "play",
            "before_frame": observation.frame,
            "calls": [
                {"response": c.get("response"), "role": c["role"]}
                for c in trace.calls
                if c["step"] == index
            ],
        }
        if phase == "play":
            result = env.step(action)
            next_obs = result.observation
            row.update(
                execution=next_obs.last_action,
                reading_after=result.info["reading"],
                after_frame=next_obs.frame,
                visible_change=image_change(observation.image, next_obs.image),
            )
            (folder / ("step-" + str(index) + ".jpg")).write_bytes(next_obs.image)
            observation = next_obs
        rows.append(row)
        append(folder / "steps.jsonl", row)
        print(
            "HARNESS_STEP",
            phase,
            game,
            variant,
            index,
            action.tool,
            row["trace"].get("status"),
            row["trace"].get("error", ""),
            flush=True,
        )
        # Avoid retaining full-vocabulary scores or per-step encoded inputs.
        getattr(backend, "samples", []).clear()
        getattr(backend, "calls", []).clear()
        if phase == "play" and (result.terminated or result.truncated):
            break
    summary = result_summary(
        folder,
        rows,
        trace.calls,
        phase=phase,
        game=game,
        seed=seed,
        variant=variant,
        initial_sha=initial_sha,
    )
    dump(folder / "summary.json", summary)
    return summary


def report(out, summaries, certificate):
    pairs = []
    for phase, game, seed in sorted(
        {(r["phase"], r["game"], r["seed"]) for r in summaries}
    ):
        group = [
            r
            for r in summaries
            if (r["phase"], r["game"], r["seed"]) == (phase, game, seed)
        ]
        pairs.append(
            {
                "phase": phase,
                "game": game,
                "seed": seed,
                "same_initial_image": len({r["initial_image_sha256"] for r in group})
                == 1,
                "variants": [r["variant"] for r in group],
            }
        )
    proof = {
        **certificate,
        "episodes": summaries,
        "pairs": pairs,
        "official_kaggle_score": False,
        "usable_for_sft": False,
        "mode": "same-observation snapshots and bounded fixed-step diagnostics",
    }
    dump(out / "report.json", proof)
    lines = [
        "# 모델 실행 진단",
        "",
        "고정 화면 A/B와 짧은 fixed-step 실행이다. 공식 게임 점수나 학습 정답이 아니다.",
        "",
        "| 단계 | 게임 | 프롬프트 | JSON | 유효 결정 | fallback | 입력 수락(비-skip) |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    body = []
    for row in summaries:
        lines.append(
            f"| {row['phase']} | {row['game']} | {row['variant']} | {row['json_valid_calls']}/{row['model_calls']} | {row['valid_decisions']}/{row['decisions']} | {row['fallback_steps']} | {row['accepted_non_skip_inputs']} |"
        )
        body.append(
            "<details><summary>"
            + html.escape(row["folder"])
            + "</summary><pre>"
            + html.escape(json.dumps(row, ensure_ascii=False, indent=2))
            + "</pre>"
        )
        body.append(
            '<img src="'
            + html.escape(row["folder"] + "/initial.jpg", quote=True)
            + '">'
        )
        for picture in sorted((out / row["folder"]).glob("step-*.jpg"))[:8]:
            body.append(
                '<img src="'
                + html.escape(picture.relative_to(out).as_posix(), quote=True)
                + '">'
            )
        for line in (
            (out / row["folder"] / "calls.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if (out / row["folder"] / "calls.jsonl").exists()
            else []
        ):
            call = json.loads(line)
            body.append(
                "<pre>"
                + html.escape(
                    json.dumps(
                        {k: v for k, v in call.items() if k != "request"},
                        ensure_ascii=False,
                        indent=2,
                    )
                )
                + "</pre>"
            )
        body.append("</details>")
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "report.html").write_text(
        "<!doctype html><meta charset='utf-8'><style>body{font:15px sans-serif;margin:24px}pre{white-space:pre-wrap}img{max-width:450px}</style><pre>"
        + html.escape("\n".join(lines))
        + "</pre>"
        + "\n".join(body),
        encoding="utf-8",
    )
    return proof


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--runtime", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument(
        "--games", nargs="+", default=["general_pong_v1", "general_memory_v1"]
    )
    ap.add_argument("--seeds", nargs="+", type=int, default=[1786001])
    ap.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    ap.add_argument("--mode", choices=["snapshot", "play", "both"], default="both")
    ap.add_argument("--decisions", type=int, default=4)
    ap.add_argument("--tokens", type=int, default=256)
    ap.add_argument("--max-calls", type=int, default=3)
    ap.add_argument("--max-seconds", type=int, default=600)
    args = ap.parse_args()
    if (
        not 1 <= args.decisions <= 128
        or not 32 <= args.tokens <= 1024
        or not 1 <= args.max_calls <= 4
        or args.max_seconds < 1
    ):
        raise ValueError("harness budget outside bounds")
    if len(set(args.variants)) != len(args.variants):
        raise ValueError("duplicate prompt variants")
    runtime, out = args.runtime.resolve(), args.out.resolve()
    if out.exists():
        raise FileExistsError(
            "preserve the previous report; choose a new --out directory"
        )
    os.environ.update(
        GGA_HARNESS_ROOT=str(runtime / "generalist-gaming-agent"),
        HF_HUB_OFFLINE="1",
        HF_DATASETS_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        USE_TF="0",
        USE_FLAX="0",
        USE_HUB_KERNELS="0",
    )
    sys.path[:0] = [str(runtime), str(runtime / "generalist-gaming-agent")]
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    preflight(runtime, cfg)
    if set(args.games) - set(cfg["eval_games"]):
        raise ValueError("undeclared harness game")
    import torch
    from pipeline_policy import make_policy

    from training.env import BrowserEnv
    from training.joint_policy import parameter_digest
    from training.registry import get_game

    if not torch.cuda.is_available():
        raise RuntimeError("local Qwen harness needs a CUDA GPU")
    checkpoint = cfg.get("initial_checkpoint")
    policy = make_policy(cfg, torch.device("cuda", 0), checkpoint, resume=False)
    out.mkdir(parents=True, exist_ok=False)
    before, version = parameter_digest(policy.model), policy.version
    certificate = {
        "model": cfg["model"],
        "checkpoint": checkpoint,
        "policy_version": version,
        "fresh_adapter": checkpoint is None,
        "training_executed": False,
        "weights_before": before,
        "tokens_per_call": args.tokens,
        "calls_per_decision": args.max_calls,
        "temperature": cfg["temperature"],
        "controller_sha256": sha(__file__),
        "prompt_code_sha256": sha(Path(__file__).with_name("harness_prompts.py")),
        "runtime_sha256": sha(runtime / "runtime-manifest.json"),
        "sampling_seed": cfg["sampling_seed"],
    }
    dump(
        out / "run.json",
        {
            **certificate,
            "arguments": {
                k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
            },
        },
    )
    summaries = []
    deadline = time.monotonic() + args.max_seconds
    try:
        for game in args.games:
            for seed in args.seeds:
                definition = get_game(game, store=runtime / "data/games")
                if args.mode in {"snapshot", "both"}:
                    with BrowserEnv(
                        definition, seed=seed, step_frames=4, max_seconds=30
                    ) as env:
                        obs = env.reset().observation
                        for variant in args.variants:
                            reseed(policy, cfg["sampling_seed"] + seed)
                            summaries.append(
                                run_case(
                                    policy,
                                    env,
                                    obs,
                                    out / f"snapshot-{game}-{seed}-{variant}",
                                    phase="snapshot",
                                    game=game,
                                    seed=seed,
                                    variant=variant,
                                    token_budget=args.tokens,
                                    max_calls=args.max_calls,
                                    deadline=deadline,
                                )
                            )
                if args.mode in {"play", "both"}:
                    for variant in args.variants:
                        reseed(policy, cfg["sampling_seed"] + seed)
                        with BrowserEnv(
                            definition, seed=seed, step_frames=4, max_seconds=60
                        ) as env:
                            summaries.append(
                                run_case(
                                    policy,
                                    env,
                                    env.reset().observation,
                                    out / f"play-{game}-{seed}-{variant}",
                                    phase="play",
                                    game=game,
                                    seed=seed,
                                    variant=variant,
                                    decisions=args.decisions,
                                    token_budget=args.tokens,
                                    max_calls=args.max_calls,
                                    deadline=deadline,
                                )
                            )
                report(out, summaries, certificate)
                if time.monotonic() >= deadline:
                    break
            if time.monotonic() >= deadline:
                break
        after = parameter_digest(policy.model)
        if after != before or policy.version != version or policy.optimizer.state:
            raise RuntimeError("diagnostic harness must not update policy or optimizer")
        policy.reference.verify()
        certificate.update(
            weights_after=after,
            weights_unchanged=True,
            status="paused-wall-budget" if time.monotonic() >= deadline else "complete",
        )
        report(out, summaries, certificate)
        print("HARNESS_REPORT", out / "report.html", certificate["status"], flush=True)
    except BaseException as exc:
        certificate.update(status="failed", error=type(exc).__name__ + ": " + str(exc))
        report(out, summaries, certificate)
        raise


if __name__ == "__main__":
    main()
