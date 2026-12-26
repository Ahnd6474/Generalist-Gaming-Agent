"""Collect native-verified bounded successes for two independent games/Painter."""
import argparse
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "kaggle"), str(ROOT), str(ROOT / ".tools/official-relay-check/site")]
from scripts.prepare_ui_expansion import STORE, sha
from collect_diverse_demonstrations import dump, export


def accepted(gid, reading):
    if not reading.get("metric_valid") or reading.get("state") in {"loading", "unavailable"}:
        return False
    d = reading.get("details", {})
    if gid == "independent_diegeist_v1":
        return reading["state"] == "playing" and reading["value"] >= 2 and d.get("alive") is True and d.get("hp", 0) > 0
    if gid == "independent_phaser_platformer_v1":
        return reading["state"] == "playing" and reading["value"] >= 150 and d.get("alive") is True and not d.get("game_over")
    if gid == "diverse_pixel_painter_v3":
        return reading["value"] >= 3
    return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / ".tools/ui-expansion-demonstrations-v1")
    parser.add_argument("--games", nargs="+")
    parser.add_argument("--train-seeds", type=int, default=3)
    parser.add_argument("--validation-seeds", type=int, default=2)
    parser.add_argument("--seed-base", type=int, default=2570001)
    parser.add_argument("--max-steps", type=int, default=1600)
    args = parser.parse_args()
    catalog = json.loads((STORE.parent / "curriculum.json").read_text())
    games = args.games or [g["id"] for g in catalog["games"]]
    if not set(games) <= {g["id"] for g in catalog["games"]}:
        raise ValueError("unknown game")
    args.out.mkdir(parents=True, exist_ok=True); (args.out / "images").mkdir(exist_ok=True)
    files = ["scripts/collect_ui_expansion.py", "scripts/collect_missing_demonstrations.py", "kaggle/ui_expansion_teachers.py",
             "kaggle/expansion_teachers.py", "kaggle/missing_teachers.py", "kaggle/rendered_teacher.py", "kaggle/diversity_teacher.py",
             "kaggle/scene_tools.py", "kaggle/skill_runtime.py", "kaggle/agent_runtime.py", "training/env.py", "training/readiness.py", "submission/public_tools.py"]
    lock = {"games": games, "seed_base": args.seed_base, "train_seeds": args.train_seeds,
            "validation_seeds": args.validation_seeds, "max_steps": args.max_steps,
            "source_sha256": {n: sha(ROOT / n) for n in files},
            "game_sha256": {g: sha(STORE / g / "game.json") for g in games},
            "static_sprite_manifest_sha256": sha(ROOT / ".tools/ui-teacher-assets-v1/manifest.json")}
    if (args.out / "collection-lock.json").exists() and json.loads((args.out / "collection-lock.json").read_text()) != lock:
        raise ValueError("collector identity changed: choose a fresh output directory")
    dump(args.out / "collection-lock.json", lock)
    for n in files:
        dst = args.out / "provenance" / n; dst.parent.mkdir(parents=True, exist_ok=True); dst.write_bytes((ROOT / n).read_bytes())
    import collect_missing_demonstrations as common
    import missing_teachers
    from ui_expansion_teachers import UIExpansionTeacher
    from offline_ocr import OCRProcess
    os.environ.setdefault("PLAYWRIGHT_BROWSERS_PATH", str(Path(os.environ["LOCALAPPDATA"]) / "ms-playwright"))
    episodes = []
    # Actor-model-only click snapping is not needed for a teacher measuring the
    # current rendered frame; preserve the established expert collection route.
    with OCRProcess(ROOT / ".tools/perception/venv/Scripts/python.exe", ROOT / ".tools/perception/bundle") as ocr, \
         patch.object(common, "accepted", accepted), patch.object(missing_teachers, "MissingTeacher", UIExpansionTeacher), \
         patch("ui_grounding.public_ui", lambda raw, frame: {"frame": frame, "rectangles": [], "status": "not_computed_for_rendered_expert"}), \
         patch("ui_grounding.refine_click", lambda action, obs: action):
        for gi, gid in enumerate(games):
            for split, count, delta in [("train", args.train_seeds, 0), ("validation", args.validation_seeds, 1000000)]:
                for j in range(count):
                    seed = args.seed_base + gi * 100 + delta + j
                    path = args.out / "episodes" / f"{gid}-{seed}.json"
                    if path.exists():
                        episode = json.loads(path.read_text(encoding="utf-8"))
                    else:
                        try:
                            episode = common.collect(gid, seed, split, STORE, args.out, ocr, args.max_steps)
                        except Exception as error:
                            episode = {"summary": {"game": gid, "seed": seed, "split": split, "accepted": False,
                                      "rows": 0, "error": repr(error)}, "rows": [], "audit_steps": []}
                        dump(path, episode)
                    episodes.append(episode)
                    proof = export(episodes, args.out)
                    proof.update(target_games=games, teacher="rendered public-state controller with pinned static sprite artwork",
                                 limitations="2 dungeon kills alive / 3 platform stars alive / 3 paint colors. Bounded positive segments, not full-game wins or neural-policy scores.")
                    dump(args.out / "manifest.json", proof)
                    print("UI_EXPANSION_EPISODE", json.dumps(episode["summary"]), flush=True)


if __name__ == "__main__":
    main()
