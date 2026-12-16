"""Launch/resume the two-GPU PPO continuation with the original wall deadline."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.run_joint_parallel import run


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--config", type=Path, default=ROOT / "config/joint_official_ppo_v1.json"
    )
    p.add_argument(
        "--resume", type=Path, default=ROOT / "runs/joint-official-main-v2/final"
    )
    p.add_argument("--output", type=Path, default=ROOT / "runs/joint-official-ppo-v1")
    p.add_argument("--model", type=Path, default=ROOT / ".tools/models/Qwen3.5-4B")
    p.add_argument(
        "--python", type=Path, default=ROOT / ".tools/graph-node-eval-env/bin/python"
    )
    p.add_argument(
        "--log-prefix", type=Path, default=ROOT / "data/state/joint_official_ppo_v1"
    )
    p.add_argument("--continue-from-run", type=Path)
    p.add_argument("--resume-run", action="store_true")
    run(p.parse_args())


if __name__ == "__main__":
    main()
