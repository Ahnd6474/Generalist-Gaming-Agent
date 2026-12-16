"""Matched actual-browser comparison before/after node SFT and router adaptation."""

import argparse
import gc
import hashlib
import json
import statistics
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path

import torch

from submission.call_graph import AdaptiveRouter, GraphConfig
from submission.llm_interface import LLMAgent, LLMConfig

from . import ROOT
from .env import BrowserEnv
from .graph_workflow import dump, realtime_episode
from .hf_game_backend import HFGameBackend
from .register_graph_games import prepare

REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
PUBLIC = ["off_line", "asteroid_capitalist", "blarglike", "cavebots"]
PUBLIC_SEEDS = [20261210, 20261211]
ROUTER_SEEDS = [20261600, 20261601]


def evaluate(parent, adapter, model, prior_router, out):
    prepare()
    config = GraphConfig.load(ROOT / "config/graph_curriculum_v1.json")
    frozen = replace(config, explore=False)
    report = {
        "status": "running",
        "seconds": 45,
        "parent_adapter": str(parent),
        "trained_adapter": str(adapter),
        "public_seeds": PUBLIC_SEEDS,
        "public_graph_seeds": [PUBLIC_SEEDS[0]],
        "router_evaluation_seeds": ROUTER_SEEDS,
        "episodes": [],
        "router_training": [],
        "limits": [
            "NF4 inference; local browser test, not official Kaggle score.",
            "One-game recovery training; no cross-game generalization claim.",
            "Public evaluation never supplies training labels.",
        ],
    }
    dump(out / "report.json", report)

    def run(backend, game, seed, variant, router=None, learn=False):
        row = realtime_episode(
            backend,
            out,
            game_id=game,
            seed=seed,
            seconds=45,
            variant=variant,
            graph_config=(config if learn else frozen) if router else None,
            router=router,
            learn=learn,
        )
        report["router_training" if learn else "episodes"].append(row)
        dump(out / "report.json", report)
        if row.get("status") != "complete" or row.get("driver_error"):
            raise RuntimeError(
                f"incomplete evaluation episode: {variant}/{game}/{seed}"
            )
        return row

    try:
        torch.cuda.set_per_process_memory_fraction(
            min(0.94, 21 * 1024**3 / torch.cuda.get_device_properties(0).total_memory)
        )
        for label, path in [("before-sft", parent), ("after-sft", adapter)]:
            backend = HFGameBackend(model, path, revision=REVISION, quantize=True)
            for warm_game in ["external_2048_v2", *PUBLIC]:
                with BrowserEnv(warm_game, max_seconds=45, seed=PUBLIC_SEEDS[0]) as env:
                    agent = LLMAgent(
                        backend, LLMConfig(model="warmup", max_tokens=32, max_images=1)
                    )
                    backend.warmup(
                        agent.build_request(env.reset().observation, env.tools())
                    )
            report.setdefault("backends", {})[label] = backend.stats
            for seed in PUBLIC_SEEDS:
                for game in PUBLIC:
                    run(backend, game, seed, label)
            router = AdaptiveRouter(frozen)
            router.load(prior_router)
            for game in PUBLIC:
                run(backend, game, PUBLIC_SEEDS[0], label + "-public-graph", router)
            for seed in ROUTER_SEEDS:
                run(backend, "external_2048_v2", seed, label + "-prior-router", router)
            if label == "after-sft":
                initial = AdaptiveRouter(frozen)
                for seed in ROUTER_SEEDS:
                    run(
                        backend,
                        "external_2048_v2",
                        seed,
                        "after-sft-initial-router",
                        initial,
                    )
                learner = AdaptiveRouter(config)
                learner.load(prior_router)
                before = [w[:] for w in learner.weights]
                report["router_updates_before"] = learner.updates
                for episode in range(6):
                    run(
                        backend,
                        "external_2048_v2",
                        20261700 + episode,
                        "router-train",
                        learner,
                        learn=True,
                    )
                report["router_updates_after"] = learner.updates
                report["router_weights_changed"] = before != learner.weights
                if learner.updates - report["router_updates_before"] != 6:
                    raise RuntimeError("router did not complete six episode updates")
                learner.save(out / "router-adapted.json")
                dump(out / "router-config.json", asdict(frozen))
                adapted = AdaptiveRouter(frozen)
                adapted.load(out / "router-adapted.json")
                for seed in ROUTER_SEEDS:
                    run(
                        backend,
                        "external_2048_v2",
                        seed,
                        "after-sft-adapted-router",
                        adapted,
                    )
            report.setdefault("adapter_sha256", {})[label] = hashlib.sha256(
                (path / "adapter_model.safetensors").read_bytes()
            ).hexdigest()
            del agent, backend
            gc.collect()
            torch.cuda.empty_cache()
        report["status"] = "complete"
    except BaseException as exc:
        report.update(status="failed", error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        dump(out / "report.json", report)


def diagnose(root):
    groups = {}
    for path in root.glob("*/transitions.jsonl"):
        episode = json.loads((path.parent / "episode.json").read_text())
        key = (episode["variant"], episode["game"])
        group = groups.setdefault(
            key,
            {
                "tools": Counter(),
                "routes": Counter(),
                "nodes": Counter(),
                "latencies": [],
                "calls": 0,
                "actions": 0,
                "accepted": 0,
                "fallbacks": 0,
                "charged_graph_tokens": 0,
            },
        )
        for line in path.read_text().splitlines():
            row = json.loads(line)
            action = row["action"]
            meta = action.get("meta", {})
            graph = meta.get("graph", {})
            group["actions"] += 1
            group["accepted"] += bool(row.get("action_accepted"))
            group["fallbacks"] += str(meta.get("source", "")).endswith("fallback")
            group["tools"][action["tool"]] += 1
            group["calls"] += len(row.get("model_calls", []))
            group["latencies"].append(row["inference_s"])
            group["charged_graph_tokens"] += graph.get("charged_completion_tokens", 0)
            if graph.get("route"):
                group["routes"][graph["route"]] += 1
            for node in graph.get("nodes", []):
                group["nodes"][node["role"] + ":" + node["status"]] += 1
    values = []
    for (variant, game), group in groups.items():
        latencies = group.pop("latencies")
        group.update(
            variant=variant,
            game=game,
            mean_inference_s=statistics.mean(latencies) if latencies else None,
            calls_per_action=group["calls"] / max(1, group["actions"]),
        )
        values.append(group)
    dump(
        root / "diagnostics.json",
        {
            "groups": values,
            "note": "Accepted input is not proof of a useful action; repeated actions are candidates only.",
        },
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--parent", type=Path, required=True)
    p.add_argument("--adapter", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--prior-router", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    a.output.mkdir(parents=True)
    from safetensors import safe_open

    proof = {}
    for label, path in [("parent", a.parent), ("trained", a.adapter)]:
        tensors = 0
        elements = 0
        with safe_open(
            path / "adapter_model.safetensors", framework="pt", device="cpu"
        ) as weights:
            for key in weights.keys():  # noqa: SIM118 - safetensors handle is not a dict
                tensor = weights.get_tensor(key)
                if not bool(torch.isfinite(tensor).all()):
                    raise ValueError(f"nonfinite adapter tensor: {label}/{key}")
                tensors += 1
                elements += tensor.numel()
        proof[label] = {
            "sha256": hashlib.sha256(
                (path / "adapter_model.safetensors").read_bytes()
            ).hexdigest(),
            "finite_tensors": tensors,
            "elements": elements,
        }
    if proof["parent"]["sha256"] == proof["trained"]["sha256"]:
        raise ValueError("trained adapter is identical to parent")
    dump(a.output / "adapter-proof.json", proof)
    evaluate(a.parent, a.adapter, a.model, a.prior_router, a.output)
    from .graph_assessment import summarize

    summarize(a.output)
    diagnose(a.output)


if __name__ == "__main__":
    main()
