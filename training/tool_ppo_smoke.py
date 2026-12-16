"""Two-GPU native sampling/parity smoke, no weight update."""

from __future__ import annotations

import os

from . import ROOT


def main():
    rank = int(os.environ["LOCAL_RANK"])
    devices = os.environ.get("CUDA_VISIBLE_DEVICES", "0,1").split(",")
    os.environ["CUDA_VISIBLE_DEVICES"] = devices[rank]
    import torch

    from . import tool_ppo_rollout
    from .distributed_context import DistributedContext
    from .graph_workflow import dump
    from .joint_policy import parameter_digest
    from .success_sft_eval import RegisteredGameShell
    from .tool_ppo_policy import PPOToolPolicy
    from .tool_sft_eval import config

    out = ROOT / ".tools/tool-grpo-v1/probability-smoke-v2"
    out.mkdir(parents=True, exist_ok=True)
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(0.48)
    ctx = DistributedContext(rank, 2, gradient_backend="nccl", timeout_s=300)
    try:
        p = PPOToolPolicy(
            ROOT / ".tools/models/Qwen3.5-4B",
            temperature=0.6,
            rank=8,
            max_pixels=65536,
            point_pixels=262144,
        )
        p.restore(ROOT / "runs/tool-use-sft-v1/train/final")
        p.configure_grounding(ROOT / "runs/runtime-sft-v2/train/final")
        proof = ctx.same("initial-policy", parameter_digest(p.model))
        cfg = config(["general_pong_v1"], [1370999])
        cfg.update(
            train_games=["general_pong_v1"],
            train_seeds=[1370999],
            seconds=12,
            max_decisions=6,
            sampling_seed=1370900 + rank,
            startup_reward={
                "wait_cost_per_second": 1e-6,
                "success_bonus": 0.02,
                "failure_penalty": 0.02,
            },
        )
        tool_ppo_rollout.Game = RegisteredGameShell
        row, samples, _ = tool_ppo_rollout.play_aligned_episode(
            p,
            out,
            cfg,
            game_id="general_pong_v1",
            seed=1370999,
            label="rank-" + str(rank),
            learn=True,
        )
        assert row["status"] == "complete" and samples
        parity = []
        for sample in samples:
            with torch.enable_grad():
                logd = p.log_distribution(sample, training=True)
            values = (
                logd.detach()
                .gather(-1, sample.tokens.to(logd.device)[:, None])
                .squeeze(-1)
                .cpu()
            )
            delta = (values - sample.old_logps).abs()
            parity.append({"mean": float(delta.mean()), "max": float(delta.max())})
            assert float(delta.mean()) <= 0.15 and float(delta.max()) <= 1
            del logd, values
        assert parameter_digest(p.model) == proof
        values = ctx.gather(
            {"rank": rank, "episode": row, "parity": parity, "samples": len(samples)}
        )
        if rank == 0:
            dump(
                out / "summary.json",
                {
                    "status": "complete",
                    "weights_unchanged": True,
                    "ranks": values,
                    "same_initial_public_state": values[0]["episode"][
                        "initial_fingerprint"
                    ]
                    == values[1]["episode"]["initial_fingerprint"],
                },
            )
    finally:
        ctx.close()


if __name__ == "__main__":
    main()
