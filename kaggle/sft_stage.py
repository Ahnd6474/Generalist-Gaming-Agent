"""Synchronized teacher CE batches, balanced game exposure, and exact resume."""

from pipeline_common import dump
from pipeline_policy import stream_update


def run_sft_batches(policy, ctx, records, cfg, progress, save, stopping, out):
    from train_multigame import curriculum_batches

    if not records:
        raise ValueError("supervised stage needs teacher labels")
    progress.setdefault("sft_epoch", 0)
    progress.setdefault("sft_batch", 0)
    progress.setdefault("sft_steps", 0)
    for epoch in range(progress["sft_epoch"], cfg["warmup_epochs"]):
        batches = curriculum_batches(
            records,
            {
                "sampling": "game_balanced",
                "seed": cfg["sampling_seed"],
                "global_batch_size": cfg["minibatch_calls_per_rank"] * ctx.world_size,
                "balance_target": cfg.get("sft_replay_target"),
                "balance_targets": cfg.get("sft_replay_targets", {}),
            },
            epoch,
        )
        ctx.same("teacher-curriculum", batches)
        for index in range(progress["sft_batch"], len(batches)):
            if stopping():
                save("paused-sft-step-" + str(progress["sft_steps"]))
                if ctx.rank == 0:
                    dump(
                        out / "status.json",
                        {
                            "status": "paused",
                            "phase": "sft",
                            "sft_steps": progress["sft_steps"],
                        },
                    )
                return False
            batch = [records[i] for i in batches[index][ctx.rank :: ctx.world_size]]
            for record in batch:
                # Teacher labels are re-scored; old-policy experience is never relabelled.
                record["sample"].version = policy.version
            try:
                report = stream_update(
                    policy,
                    ctx,
                    batch,
                    {**cfg, "learning_rate": cfg["warmup_lr"]},
                    supervised=True,
                    should_stop=stopping,
                )
            except InterruptedError:
                save("paused-sft-step-" + str(progress["sft_steps"]))
                if ctx.rank == 0:
                    dump(
                        out / "status.json",
                        {
                            "status": "paused",
                            "phase": "sft-step-rolled-back",
                            "sft_steps": progress["sft_steps"],
                        },
                    )
                return False
            progress["sft_batch"] = index + 1
            progress["sft_steps"] += report["optimizer_steps"]
            if ctx.rank == 0:
                stats = {
                    "status": "running",
                    "phase": "sft",
                    "epoch": epoch + 1,
                    "epochs": cfg["warmup_epochs"],
                    "optimizer_steps": progress["sft_steps"],
                    "batch": index + 1,
                    "batches": len(batches),
                    "loss": report["minibatches"][-1]["loss"],
                    "loss_fields": report["minibatches"][-1].get("loss_fields", {}),
                    "loss_reduction": report["minibatches"][-1].get("loss_reduction", "row_mean_token_ce"),
                    "objective": "teacher CE, no PPO KL",
                }
                dump(out / "sft-progress.json", stats)
                dump(out / "status.json", stats)
                print("SFT_PROGRESS", stats, flush=True)
            if progress["sft_steps"] % cfg.get("sft_checkpoint_steps", 10) == 0:
                save("sft-step-" + str(progress["sft_steps"]))
        progress["sft_epoch"], progress["sft_batch"] = epoch + 1, 0
        save("sft-epoch-" + str(epoch + 1))
    progress["warmup_done"] = True
    save("sft-final")
    return True
