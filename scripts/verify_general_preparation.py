"""Read-only CPU verification of prepared games, data and two-GPU smoke artifacts."""

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from training.general_curriculum import file_sha, validate_config
from training.general_games import GAMES


def read(path):
    return json.loads(path.read_text())


def finite(value, torch):
    if isinstance(value, torch.Tensor):
        return bool(torch.isfinite(value).all())
    if isinstance(value, dict):
        return all(finite(v, torch) for v in value.values())
    if isinstance(value, (list, tuple)):
        return all(finite(v, torch) for v in value)
    return not isinstance(value, float) or math.isfinite(value)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--out", type=Path, default=ROOT / ".tools/general-prepare-v1/verification.json"
    )
    args = ap.parse_args()
    import torch
    from safetensors.torch import load_file

    cfg = validate_config(read(ROOT / "config/general_training_v1.json"))
    ready = read(ROOT / cfg["readiness"])
    assert {r["game"] for r in ready["games"]} == set(GAMES) | {"external_2048_v2"}
    assert len(ready["games"]) == 12
    assert all(
        r["passed"] and r["reset_verified"] and len(r["cases"]) == 2
        for r in ready["games"]
    )
    data = ROOT / cfg["sft_data"]
    manifest = read(data / "manifest.json")
    assert manifest["status"] == "ready"
    for name, digest in manifest["files_sha256"].items():
        assert file_sha(data / name) == digest, name
    values = {
        s: [json.loads(l) for l in (data / (s + ".jsonl")).read_text().splitlines()]
        for s in ["train", "validation"]
    }
    image_sets = {
        s: {i for r in rows for i in r["images"]} for s, rows in values.items()
    }
    assert not image_sets["train"] & image_sets["validation"]
    assert all(
        r["game"] != "cavebots" and r["role"] == "main"
        for rows in values.values()
        for r in rows
    )
    source = read(ROOT / ".tools/pre-general-preparation-v1/legacy-sha256.json")
    assert all(file_sha(ROOT / n) == digest for n, digest in source.items())
    runs = []
    prior = None
    for label, version, step in [("v3", 828, 2), ("v4", 829, 4)]:
        root = ROOT / ("runs/general-preparation-smoke-" + label)
        state = read(root / "run-state.json")
        assert (
            state["status"] == "complete"
            and not state["training_active"]
            and state["policy_version"] == version
        )
        before = load_file(root / "initial/adapter/adapter_model.safetensors")
        after = load_file(root / "final/adapter/adapter_model.safetensors")
        assert before.keys() == after.keys()
        assert finite(after, torch)
        assert any(not torch.equal(before[n], after[n]) for n in before)
        if prior is not None:
            assert all(torch.equal(before[n], prior[n]) for n in before)
        learner = torch.load(
            root / "final/learner.pt", map_location="cpu", weights_only=True
        )
        assert finite(learner, torch)
        adam = learner["optimizer"]["state"]
        assert adam and all(int(v["step"]) == step for v in adam.values())
        update = json.loads((root / "updates.jsonl").read_text().splitlines()[-1])
        assert (
            update["updated"]
            and update["optimizer_steps"] == 2
            and update["reference_unchanged"]
        )
        assert (
            update["ppo_clip_ratio"] == 0.2
            and update["target_kl"] == 0.02
            and update["kl_beta"] == 0.02
        )
        assert update["roles"]["main"] and update["roles"]["coach"]
        probe = read(root / "frozen-grounding-probe.json")
        assert probe["unchanged_after_language_PPO"] and not probe["head_RL_trainable"]
        assert max(abs(a - b) for a, b in zip(probe["before"], probe["after"])) <= 1e-6
        protocol = read(root / "protocol.json")
        source_matches = all(
            file_sha(ROOT / n) == digest
            for n, digest in protocol["source_sha256"].items()
        )
        if label == "v4":
            assert source_matches, "final GPU-tested source changed"
        runs.append(
            {
                "run": str(root.relative_to(ROOT)),
                "policy_version": version,
                "optimizer_steps_per_parameter": step,
                "roles": update["roles"],
                "old_kl": update["kl_after"]["mean"],
                "reference_unchanged": True,
                "point_drift": max(
                    abs(a - b) for a, b in zip(probe["before"], probe["after"])
                ),
                "text_weights_changed": True,
                "source_snapshot_matches_current": source_matches,
            }
        )
        prior = after
    proc = subprocess.run(
        ["ps", "-eo", "pid,args"], check=True, capture_output=True, text=True
    ).stdout
    active = [
        l.strip()
        for l in proc.splitlines()
        if "python" in l
        and ("-m training.general_train" in l or "scripts/run_general_training.py" in l)
    ]
    assert not active, active
    tower = read(ROOT / ".tools/general-prepare-v1/tower-no-build-wave-control.json")
    assert tower["reading"]["value"] == 50
    assert (
        tower["reading"]["details"]["kill_points"] == 0
        and tower["reading"]["details"]["towers"] == 0
    )
    proof = {
        "verified": True,
        "games": 12,
        "gga_cases": sum(len(x["cases"]) for x in ready["games"]),
        "native_terminal_cases": ready["native_terminal_case_count"],
        "sft_counts": manifest["counts"],
        "image_overlap": 0,
        "cavebots_in_training": False,
        "legacy_sources_unchanged": True,
        "smoke_runs": runs,
        "long_training_started": False,
        "training_active": False,
        "parent": cfg["parent"],
        "parent_policy": 827,
        "reward_floor": cfg["reward_floors"],
        "reward_metrics": cfg["reward_metrics"],
        "passive_tower_control": {"native_score": 50, "kill_points": 0},
        "limits": [
            "smoke is integration verification, not a game performance result",
            "SFT is a small input-skill scaffold, not expert trajectories for every game",
            "fixed-step training and external diagnostics are not real-time Kaggle scores",
            "frozen grounding branch is preserved; its head is not trained by token PPO",
        ],
    }
    args.out.write_text(json.dumps(proof, indent=2))
    print(json.dumps(proof, indent=2))


if __name__ == "__main__":
    main()
