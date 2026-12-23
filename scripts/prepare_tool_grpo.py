"""Prepare a new isolated, source-pinned tool-GRPO pilot; launch only with --launch."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

from training import ROOT


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=ROOT / "config/tool_grpo_v1.json")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--launch", action="store_true")
    args = ap.parse_args()
    if args.check and args.launch:
        ap.error("--check and --launch are mutually exclusive")
    from training.object_tracking_eval import SOURCE as PRIOR_SOURCE

    cfg = json.loads(args.config.read_text())
    hybrid = cfg.get("delta_ppo") is not None
    if hybrid:
        from training.action_delta import options

        options(cfg["delta_ppo"])
        if cfg.get("long_run") or cfg["ppo"]["normalize_advantages"]:
            raise ValueError("isolated hybrid pilot with supplied advantages required")
    from training.tool_grpo_fast_config import execution_options

    execution = execution_options(cfg.get("execution"))
    run = args.out.resolve()
    if not run.is_relative_to((ROOT / "runs").resolve()):
        raise ValueError("run must stay under this repository's runs directory")
    if (
        cfg["world_size"] != 2
        or cfg["group_size"] != 4
        or (len(cfg["eval_seeds"]) < 2 or len(cfg["eval_seeds"]) % 2)
    ):
        raise ValueError(
            "this pilot requires two GPUs, four candidates and an even number of eval seeds"
        )
    if set(cfg["train_seeds"]) & set(cfg["eval_seeds"]):
        raise ValueError("train/eval seed overlap")
    parent = ROOT / cfg["parent"]
    grounding = ROOT / cfg["grounding"]
    meta = json.loads((parent / "policy.json").read_text())
    if cfg.get("long_run"):
        from training.tool_grpo_long import validate_long

        validate_long(cfg)
    elif hybrid:
        if (
            meta["policy_version"],
            meta["rank"],
            meta["temperature"],
            meta["max_pixels"],
        ) != (cfg["parent_policy_version"], 8, 0.6, 65536):
            raise ValueError("hybrid parent configuration mismatch")
        if (
            cfg["kl"]["reference_policy_version"] != 71
            or cfg["kl"]["beta"] != 0.02
            or cfg["ppo"]["target_kl"] != 0.02
        ):
            raise ValueError("keep policy71 and registered KL controls")
    elif (
        meta["policy_version"],
        meta["rank"],
        meta["temperature"],
        meta["max_pixels"],
    ) != (1176, 8, 0.6, 65536):
        raise ValueError("pilot requires the registered policy1176 configuration")
    reference = ROOT / cfg["kl"]["reference_checkpoint"]
    if (
        sha(reference / "adapter/adapter_model.safetensors")
        != cfg["kl"]["adapter_file_sha256"]
    ):
        raise ValueError("policy71 file differs")
    if not (grounding / "point_head.safetensors").exists():
        raise ValueError("frozen1080 head missing")
    additions = [
        "training/tool_ppo_policy.py",
        "training/tool_ppo_credit.py",
        "training/tool_ppo_rollout.py",
        "training/tool_ppo_smoke.py",
        "training/tool_grpo_update.py",
        "training/tool_grpo_train.py",
        "training/tool_grpo_owner.py",
        "training/joint_policy.py",
        "training/joint_kl.py",
        "training/joint_ppo.py",
        "training/distributed_context.py",
        "training/__init__.py",
        "training/readers.py",
        "tests/test_tool_grpo.py",
        "scripts/prepare_tool_grpo.py",
    ]
    additions.append("training/tool_grpo_fast_config.py")
    if hybrid:
        additions += [
            "training/action_delta.py",
            "training/delta_telemetry.py",
            "training/tool_grpo_long.py",
            "tests/test_action_delta.py",
            "scripts/prepare_delta_ppo.py",
        ]
        from training.registry import get_game

        for game_id in sorted(set(cfg["train_games"] + cfg["eval_games"])):
            game = get_game(game_id)
            if (
                game_id != "asteroid_capitalist"
                and game_id in cfg["train_games"]
                and game.split != "train"
            ):
                raise ValueError("hybrid game is not in training split: " + game_id)
            if (ROOT / "data/games" / game_id / "game.json").exists():
                additions += [
                    f"data/games/{game_id}/game.json",
                    f"data/games/{game_id}/reader.js",
                ]
    if execution is not None:
        additions += ["training/tool_grpo_fast.py", "tests/test_tool_grpo_fast.py"]
    if cfg.get("long_run"):
        additions += [
            "training/tool_grpo_long.py",
            "training/tool_grpo_long_owner.py",
            "tests/test_tool_grpo_long.py",
        ]
        from training.registry import get_game

        readiness = json.loads(
            (ROOT / ".tools/general-prepare-v1/readiness.json").read_text()
        )
        passed = {v["game"] for v in readiness["games"] if v.get("passed")}
        if not (set(cfg["train_games"]) - {"asteroid_capitalist"}) <= passed:
            raise ValueError("training game lacks conformance verification")
        for game_id in sorted(set(cfg["train_games"] + cfg["eval_games"])):
            game = get_game(game_id)
            expected = readiness["game_pins"].get(game_id)
            if expected and (
                game.provenance.get("content_id"),
                game.provenance.get("reader_sha256"),
            ) != (expected["content_id"], expected["reader_sha256"]):
                raise ValueError("game differs from verified readiness: " + game_id)
            if (
                game_id != "asteroid_capitalist"
                and game_id in cfg["train_games"]
                and game.split != "train"
            ):
                raise ValueError("not a training game: " + game_id)
            if (ROOT / "data/games" / game_id / "game.json").exists():
                additions += [
                    f"data/games/{game_id}/game.json",
                    f"data/games/{game_id}/reader.js",
                ]
        additions.append(".tools/general-prepare-v1/readiness.json")
    if cfg.get("local_delta") is not None:
        from training.local_delta import options as local_options
        from training.local_delta_warmup import verify

        local_options(cfg["local_delta"])
        from training.ppo_continuation import validate_optimizer

        validate_optimizer(cfg, meta, parent)
        if cfg.get("success_warmup"):
            data, manifest = verify(cfg["success_warmup"])
            if set(manifest["seeds"]) & set(cfg["eval_seeds"]):
                raise ValueError("success/eval seed overlap")
        additions += [
            "training/local_delta.py",
            "training/local_delta_data.py",
            "training/local_delta_warmup.py",
            "submission/maze_pixels.py",
            "tests/test_local_delta.py",
            "tests/test_maze_pixels.py",
            "training/tool_sft_data.py",
            "scripts/eval_delegation_prompt.py",
        ]
        if cfg.get("success_warmup"):
            additions += [
                str((data / name).relative_to(ROOT))
                for name in ["manifest.json", *manifest["files_sha256"]]
            ]
        additions += ["training/ppo_continuation.py", "tests/test_memory_ppo.py"]
        if cfg.get("supervised_only"):
            if cfg["groups"] or not cfg.get("success_warmup"):
                raise ValueError(
                    "supervised-only stage requires verified data and no PPO groups"
                )
            additions += [
                "submission/held_pointer.py",
                "training/tower_hold_data.py",
                "tests/test_pointer_hold.py",
                "tests/test_supervised_evaluation.py",
            ]
        if cfg.get("baseline_reuse"):
            from training.ppo_continuation import baseline

            baseline(cfg, meta["trainable_sha256"])
            additions.append(cfg["baseline_reuse"]["path"])
    config_path = args.config.resolve()
    if not config_path.is_relative_to(ROOT):
        raise ValueError("config must be in this repository")
    source = sorted(
        set(PRIOR_SOURCE + additions + [str(config_path.relative_to(ROOT))])
    )
    sourcepins = {n: sha(ROOT / n) for n in source}
    preserved = {}
    folders = [
        parent,
        grounding,
        reference,
        ROOT / "runs/main-point-sft-v1/train/final",
        ROOT / "runs/general-training-v1/final",
        ROOT / "runs/general-success-sft-v1/train/final",
        ROOT / "runs/object-tracking-sft-v1/train/final",
        ROOT / "runs/tool-grpo-v2/final",
        ROOT / "runs/tool-use-sft-v1/train/final",
    ]
    for folder in set(folders):
        if folder.exists():
            for p in folder.rglob("*"):
                if p.is_file():
                    preserved[str(p.relative_to(ROOT))] = sha(p)
    snapshot = ROOT / ".tools" / run.name / "source"
    if run.exists() or snapshot.exists():
        raise FileExistsError("new run and source directory required")
    summary = {
        "status": "checked",
        "run": str(run),
        "parent_policy": meta["policy_version"],
        "groups": len(cfg["groups"]),
        "group_size": 4,
        "training_candidates": 4 * len(cfg["groups"]),
        "evaluation_cases": (3 if cfg.get("success_warmup", {}).get("evaluate") else 2)
        * len(cfg["eval_games"])
        * len(cfg["eval_seeds"]),
        "source_files": len(source),
        "preserved_files": len(preserved),
        "launch_requested": args.launch,
        "execution": execution,
    }
    if cfg.get("long_run"):
        cases = len(cfg["eval_games"]) * len(cfg["eval_seeds"])
        summary.update(
            target_updates=cfg["long_run"]["target_updates"],
            budget_hours=cfg["budget_seconds"] / 3600,
            reused_baseline_cases=cases,
            periodic_evaluation_cases_max=cases
            * (
                cfg["long_run"]["target_updates"]
                // cfg["long_run"]["eval_every_updates"]
            ),
            final_evaluation_cases=cases * 3,
        )
        summary["evaluation_cases"] = (
            summary["periodic_evaluation_cases_max"] + summary["final_evaluation_cases"]
        )
    if args.check:
        print(json.dumps(summary, indent=2))
        return
    run.mkdir(parents=True)
    (run / "config.json").write_text(json.dumps(cfg, indent=2))
    protocol = {
        "schema": "owned-local-delta-PPO-v2"
        if cfg.get("local_delta") is not None
        else "hybrid-action-delta-PPO-v1"
        if hybrid
        else ("tool-GRPO-long-v1" if cfg.get("long_run") else "tool-GRPO-pilot-v1"),
        "created_unix": time.time(),
        "parent_checkpoint": cfg["parent"],
        "grounding_checkpoint": cfg["grounding"],
        "reference_checkpoint": cfg["kl"]["reference_checkpoint"],
        "candidate_checkpoint": str((run / "final").relative_to(ROOT)),
        "group_size": 4,
        "groups": cfg["groups"],
        "eval_games": cfg["eval_games"],
        "eval_seeds": cfg["eval_seeds"],
        "eval_seconds": cfg["eval_seconds"],
        "source_sha256": sourcepins,
        "preserved_sha256": preserved,
        "config_sha256": sha(run / "config.json"),
        "promotion": False,
        "method": "owned-interval calibrated local auxiliary + standardized global leave-one-out PPO; fixed71; separate verified-success CE"
        if cfg.get("local_delta") is not None
        else "hybrid action-delta MC + global leave-one-out outcome PPO; fixed71"
        if hybrid
        else "interactive outcome GRPO, equal trajectory weights, PPO clip and target KL, fixed71 penalty",
    }
    (run / "protocol.json").write_text(json.dumps(protocol, indent=2))
    snapshot.mkdir(parents=True)
    for n in source:
        p = snapshot / n
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes((ROOT / n).read_bytes())
    (snapshot / "manifest.json").write_text(json.dumps(sourcepins, indent=2))
    (ROOT / ".tools/tool-grpo-v1").mkdir(parents=True, exist_ok=True)
    if args.launch:
        executable = ROOT / ".tools/graph-node-eval-env/bin/python"
        if not executable.exists():
            raise FileNotFoundError("prepared GPU ML environment required")
        env = os.environ.copy()
        env.update(
            CUDA_VISIBLE_DEVICES="0,1",
            PYTHONPATH=str(ROOT / ".tools/perf-kernels") + ":" + str(ROOT),
            CC=str(ROOT / ".tools/perf-cc"),
            PLAYWRIGHT_BROWSERS_PATH=str(ROOT / ".tools/playwright"),
            HF_HUB_OFFLINE="1",
            HF_DATASETS_OFFLINE="1",
            USE_TF="0",
            USE_FLAX="0",
            USE_HUB_KERNELS="0",
            OMP_NUM_THREADS="2",
            OPENBLAS_NUM_THREADS="2",
            TOKENIZERS_PARALLELISM="false",
            PYTHONUNBUFFERED="1",
        )
        with (run / "owner.log").open("w") as log:
            child = subprocess.Popen(
                [str(executable), "-m", "training.tool_grpo_owner", "--out", str(run)],
                cwd=ROOT,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        (run / "owner.json").write_text(
            json.dumps({"pid": child.pid, "started_unix": time.time()}, indent=2)
        )
        summary.update(status="launched", pid=child.pid)
    else:
        summary["status"] = "prepared"
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
