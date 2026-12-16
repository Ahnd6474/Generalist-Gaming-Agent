"""Curate only verified successful native episodes, preserving graph-role examples."""

from __future__ import annotations

import argparse
import collections
import copy
import hashlib
import json
import shutil
from pathlib import Path

from . import ROOT
from .general_games import GAMES
from .success_demonstrations import GOALS

STARTUP = set(GAMES) - {"general_maze_v1", "general_memory_v1", "general_mines_v1"}


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def native_success(game, state):
    # Independently check observed game metrics; input replay has already been verified.
    if game == "general_pong_v1":
        return state["value"] >= 2 and state["details"]["opponent"] < state["value"]
    if game == "general_breakout_v1":
        return state["value"] >= 60
    if game == "general_invaders_v1":
        return state["details"]["wave"] >= 2
    if game == "general_gravity_v1":
        return state["value"] >= 120 and state["state"] == "playing"
    if game == "general_maze_v1":
        return state["value"] == 1 and state["details"]["won"]
    if game == "general_memory_v1":
        return state["value"] == 8
    if game == "general_target_v1":
        return state["details"]["hits"] >= 8 and state["value"] >= 500
    if game == "general_dive_v1":
        return state["value"] >= 50 and state["state"] == "playing"
    if game == "general_tower_v2":
        return (
            state["details"]["wave"] >= 2
            and state["details"]["phase"] == "prep"
            and state["details"]["kill_points"] >= 120
            and state["details"]["lives"] >= 18
        )
    if game == "external_2048_v2":
        return state["value"] >= 512
    if game == "general_mines_v1":
        return state["value"] == 1 and state["details"]["won"]
    if game == "general_laser_v1":
        return state["value"] == 6
    return False


def verify_row(row, game, split, folder):
    """Reject mismatched or unverified calls before the row can be retained."""
    if row["game"] != game or row["split"] != split:
        raise ValueError("episode/row identity mismatch")
    if row["verification"].get("native_event_verified") is not True:
        raise ValueError("native event was not verified")
    if row["role"] not in {"main", "perceive", "coach", "critic", "skill"}:
        raise ValueError("unknown graph role")
    if (row["role"] == "main" and row["target"]["op"] not in {"call", "act"}) or (
        row["role"] != "main" and row["target"]["op"] != "return"
    ):
        raise ValueError("role/operation mismatch")
    if len(row["images"]) != 1:
        raise ValueError("one public screenshot required")
    for name in row["images"]:
        path = (folder / name).resolve()
        if not path.is_relative_to((folder / "images").resolve()) or not path.is_file():
            raise ValueError("invalid screenshot path")


def build(source, out):
    out.mkdir(parents=True, exist_ok=False)
    (out / "images").mkdir()
    rows = {"train": [], "validation": []}
    episodes = []
    failures = []
    counts = collections.Counter()
    for p in sorted((source / "episodes").glob("*/summary.json")):
        summary = json.loads(p.read_text())
        if not summary.get("success"):
            failures.append(summary)
            continue
        game = summary["game"]
        split = summary["split"]
        if not native_success(game, summary["native_final"]):
            raise ValueError("false success " + str(p))
        episodes.append(summary)
        counts[(game, split)] += 1
        local = [
            json.loads(l) for l in (p.parent / "rows.jsonl").read_text().splitlines()
        ]
        initial_main = next(
            (r for r in local if r["role"] == "main" and r["source"]["decision"] == 0),
            None,
        )
        initial_act = next(
            (
                r
                for r in local
                if r["role"] == "main"
                and r["source"]["decision"] == 0
                and r["target"]["op"] == "act"
            ),
            None,
        )
        if (
            game in STARTUP
            and initial_main
            and initial_act
            and initial_main["target"]["op"] == "call"
        ):
            direct = copy.deepcopy(initial_main)
            direct["target"] = copy.deepcopy(initial_act["target"])
            direct["points"] = copy.deepcopy(initial_act["points"])
            direct["kind"] = "success_main_direct_start"
            direct["source"]["augmentation"] = (
                "same public pre-action image, verified executed start action; omit optional advisory call"
            )
            local.append(direct)
        for r in local:
            verify_row(r, game, split, p.parent)
            if (
                game in STARTUP
                and r["role"] == "main"
                and r["source"]["decision"] == 0
                and r["target"]["op"] == "call"
            ):
                continue
            if r["game"] == "cavebots":
                raise ValueError("heldout game leaked")
            for name in r["images"]:
                src = p.parent / name
                dest = out / name
                if not dest.exists():
                    shutil.copyfile(src, dest)
                if digest(src) != digest(dest):
                    raise ValueError("image collision")
            r["id"] = hashlib.sha256(
                json.dumps(
                    {k: r[k] for k in ["messages", "images", "target"]}, sort_keys=True
                ).encode()
            ).hexdigest()
            rows[split].append(r)
    expected = set(GAMES) | {"external_2048_v2"}
    for game in expected:
        if counts[(game, "train")] < 2 or counts[(game, "validation")] < 1:
            raise ValueError(
                "insufficient verified success coverage " + game + " " + str(counts)
            )
    # Remove exact duplicate examples, then enforce screenshot-level split separation.
    for split, items in rows.items():
        rows[split] = list({r["id"]: r for r in items}.values())
    train_images = {im for r in rows["train"] for im in r["images"]}
    rows["validation"] = [
        r for r in rows["validation"] if not train_images.intersection(r["images"])
    ]
    if {r["game"] for r in rows["validation"]} != expected:
        raise ValueError("validation coverage lost")
    for split, items in rows.items():
        (out / (split + ".jsonl")).write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in items)
        )
    manifest = {
        "status": "ready",
        "scope": "successful native short-goal trajectories, not full-game wins for every title",
        "goals": GOALS,
        "episodes": episodes,
        "failed_attempts": failures,
        "counts": {k: len(v) for k, v in rows.items()},
        "roles": {
            k: dict(collections.Counter(r["role"] for r in v)) for k, v in rows.items()
        },
        "game_counts": {
            k: dict(collections.Counter(r["game"] for r in v)) for k, v in rows.items()
        },
        "image_overlap": 0,
        "student_input": "public screenshots, public controls, prior observed memory, and actual sub-agent returns only",
        "teacher": "isolated read-only state exports; mines/memory revealed-only; no future RNG or evaluation seeds",
        "files_sha256": {
            name: digest(out / name) for name in ["train.jsonl", "validation.jsonl"]
        },
    }
    for items in rows.values():
        for row in items:
            for name in row["images"]:
                manifest["files_sha256"][name] = digest(out / name)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--source", type=Path, default=ROOT / ".tools/general-success-data-v1"
    )
    ap.add_argument(
        "--out", type=Path, default=ROOT / ".tools/general-success-curated-v1"
    )
    a = ap.parse_args()
    print(
        json.dumps(
            {
                k: v
                for k, v in build(a.source, a.out).items()
                if k in ["status", "counts", "roles", "game_counts"]
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
