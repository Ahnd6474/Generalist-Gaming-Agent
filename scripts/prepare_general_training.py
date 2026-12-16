"""Import collected games and write pinned general training config; no training."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from training.general_curriculum import ABILITIES, file_sha, validate_config
from training.general_games import prepare


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--require-ready", action="store_true")
    args = ap.parse_args()
    prepare()
    base = json.loads((ROOT / "config/joint_official_ppo_v1.json").read_text())
    parent = ROOT / "runs/main-point-sft-v1/train/final"
    control_path = ROOT / ".tools/general-prepare-v1/gravity-start-only.json"
    control = json.loads(control_path.read_text())
    floor = control["training_floor"]
    calibration = {
        "path": str(control_path.relative_to(ROOT)),
        "sha256": file_sha(control_path),
    }
    cfg = {
        "schema": "general-game-training-v1",
        "abilities": ABILITIES,
        "heldout_games": ["cavebots"],
        "eval_games": ["off_line", "asteroid_capitalist", "blarglike", "cavebots"],
        "eval_seeds": [981001, 981002],
        "eval_seconds": 120,
        "eval_external_games": [
            g
            for k, values in ABILITIES.items()
            if k != "official_rehearsal"
            for g in values
        ],
        "eval_external_seconds": 30,
        "train_seed_start": 971000,
        "train_seed_stop": 979000,
        "model": ".tools/models/Qwen3.5-4B",
        "revision": "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
        "parent": str(parent.relative_to(ROOT)),
        "grounding_parent": str(parent.relative_to(ROOT)),
        "parent_pins": {
            n: file_sha(parent / n)
            for n in [
                "adapter/adapter_model.safetensors",
                "point_head.safetensors",
                "point_head.json",
            ]
        },
        "readiness": ".tools/general-prepare-v1/readiness.json",
        "sft_data": ".tools/general-prepare-v1/action-sft",
        "world_size": 2,
        "rollout_mode": "fixed-step",
        "step_frames": 4,
        "grounding_mode": "frozen-parent-branch",
        "rank": 8,
        "temperature": 0.6,
        "max_pixels": 65536,
        "point_pixels": 262144,
        "episodes": 4000,
        "seconds": 30,
        "max_decisions": 128,
        "budget_hours": 72,
        "minimum_free_gib": 50,
        "lr": 5e-7,
        "lr_final": 1e-7,
        "gamma_per_second": 0.997,
        "seed": 123,
        "eval_every": 256,
        "save_every": 25,
        "reward_floors": {"general_gravity_v1": floor},
        "reward_calibration": calibration,
        "reward_metrics": {"general_tower_v2": "kill_points"},
        "reward_references": {},
        "runtime": {
            "max_calls": 4,
            "max_depth": 3,
            "max_tokens": 128,
            "max_time_s": 30,
            "max_frame_actions": 8,
        },
        "kl": base["kl"],
        "ppo": base["ppo"],
    }
    # Freeze-only coordinate mapping: token PPO remains exact for sampled latent text.
    cfg["kl"]["cache_memory_mib"] = 512
    p = ROOT / "config/general_training_v1.json"
    if p.exists():
        existing = json.loads(p.read_text())
        if existing != cfg:
            raise ValueError("existing reviewed config differs; use a new version")
    else:
        p.write_text(json.dumps(cfg, indent=2))
    validate_config(cfg, require_ready=args.require_ready)
    print(
        json.dumps(
            {
                "config": str(p),
                "ready_verified": args.require_ready,
                "training_started": False,
                "world_size": 2,
                "parent_policy": 827,
            }
        )
    )


if __name__ == "__main__":
    main()
