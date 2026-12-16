"""Measure start-only reward floors on training seeds; never downloads or trains."""

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
__import__("training")
os.environ.setdefault("PLAYWRIGHT_BROWSERS_PATH", str(ROOT / ".tools/playwright"))
from gga.protocol import Action

from training.env import BrowserEnv
from training.graph_workflow import dump


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--out",
        type=Path,
        default=ROOT / ".tools/general-prepare-v1/gravity-start-only.json",
    )
    args = ap.parse_args()
    rows = []
    for seed in [971101, 971102, 971103, 971104]:
        with BrowserEnv(
            "general_gravity_v1", max_seconds=30, step_frames=20, seed=seed
        ) as env:
            r = env.reset()
            r = env.step(Action("press_key", {"key": "Space"}))
            while not r.terminated and not r.truncated:
                r = env.step(Action("skip"))
            rows.append(
                {
                    "seed": seed,
                    "raw": r.info["reading"]["value"],
                    "state": r.info["reading"]["state"],
                    "elapsed_s": r.observation.elapsed_s,
                }
            )
            print(json.dumps(rows[-1]), flush=True)
    report = {
        "control": "Start once, then no input; calibration uses TRAIN seeds only",
        "episodes": rows,
        "training_floor": max(r["raw"] for r in rows),
    }
    if args.out.exists() and json.loads(args.out.read_text()) != report:
        raise ValueError(
            "calibration differs; preserve old evidence and use a versioned output"
        )
    dump(args.out, report)


if __name__ == "__main__":
    main()
