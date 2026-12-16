"""Verify actual two-GPU GRPO samples, reward ledger, checkpoints and heldout play."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from scripts.verify_tool_sft import finite
from training import ROOT


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, default=ROOT / "runs/tool-grpo-v2")
    args = ap.parse_args()
    run = args.run
    protocol = read(run / "protocol.json")
    cfg = read(run / "config.json")
    owner = read(run / "owner-state.json")
    state = read(run / "run-state.json")
    assert (
        owner["status"] == "complete"
        and state["status"] == "complete"
        and not state["training_active"]
    )
    assert sha(run / "config.json") == protocol["config_sha256"]
    names = protocol["source_sha256"]
    for name, digest in names.items():
        assert sha(ROOT / name) == digest, "changed source " + name
        assert sha(ROOT / ".tools" / run.name / "source" / name) == digest, (
            "changed source snapshot " + name
        )
    for name, digest in protocol["preserved_sha256"].items():
        assert sha(ROOT / name) == digest, "prior artifact changed " + name
    pids = [owner["pid"], owner["worker_pid"]]
    for rank in [0, 1]:
        rs = read(run / ("rank-" + str(rank)) / "state.json")
        assert rs["status"] == "complete" and not rs["training_active"]
        assert rs["physical_gpu"] == str(rank)
        pids.append(rs["pid"])
    serve_results = {}
    probe_paths = [
        run / ("serve-probe-" + a) / "results.json" for a in ["before", "after"]
    ]
    if any(p.exists() for p in probe_paths):
        assert all(p.exists() for p in probe_paths), "partial serve diagnostic"
    for arm in ["before", "after"] if all(p.exists() for p in probe_paths) else []:
        value = read(run / ("serve-probe-" + arm) / "results.json")
        assert value["status"] == "complete" and value["weights_unchanged"]
        assert value["cases"] == 4 and value["seconds"] == 30
        assert {e["seed"] for e in value["episodes"]} == {
            1376001,
            1376002,
            1376003,
            1376004,
        }
        assert all(
            e["status"] == "complete" and e["driver_error"] is None
            for e in value["episodes"]
        )
        assert value["primary_source_sha256"] == names
        assert value["probe_source_sha256"] == sha(
            ROOT / "training/tool_grpo_serve_probe.py"
        )
        pids.append(value["pid"])
        serve_results[arm] = value
    for pid in pids:
        path = Path("/proc") / str(pid) / "cmdline"
        assert not path.exists() or not path.read_bytes(), "owned process alive"
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit():
            continue
        try:
            fields = (proc / "stat").read_text().rsplit(")", 1)[1].split()
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
        assert not (int(fields[2]) in pids and fields[0] != "Z"), (
            "owned process group alive"
        )

    import torch
    from safetensors.torch import load_file

    final = ROOT / protocol["candidate_checkpoint"]
    metadata = read(final / "policy.json")
    frozen = read(final / "frozen_grounding.json")
    assert (
        Path(frozen["checkpoint"]).resolve()
        == (ROOT / protocol["grounding_checkpoint"]).resolve()
    )
    for path, digest in frozen["pins"].items():
        assert sha(path) == digest
    assert not (final / "point_head.safetensors").exists()
    groups = [
        json.loads(line) for line in (run / "groups.jsonl").read_text().splitlines()
    ]
    assert len(groups) == len(cfg["groups"])
    previous_digest = read(ROOT / protocol["parent_checkpoint"] / "policy.json")[
        "trainable_sha256"
    ]
    version = 1176
    optimizer_steps = 0
    sample_count = 0
    eligible_count = 0
    role_counts = {}
    updated_role_counts = {}
    updated_eligible_calls = 0
    group_summaries = []
    for index, g in enumerate(groups):
        assert (
            g["group"] == index
            and g["game"] == cfg["groups"][index]["game"]
            and g["seed"] == cfg["groups"][index]["seed"]
        )
        assert [c["candidate"] for c in g["candidates"]] == list(range(4))
        update = g["update"]
        if update.get("updated"):
            assert g["same_initial_public_state"] and g["relative"]["informative"]
            assert update["world_size"] == 2 and update["old_policy_version"] == version
            assert update["ppo_clip_ratio"] == 0.2 and update["target_kl"] == 0.02
            assert update["kl_beta"] == 0.02 and update["reference_unchanged"]
            assert (
                update["reference"]["policy_version"] == 71
                and not update["reference_hard_cap"]
            )
            assert update["baseline_before"] == update["baseline_after"] == {}
            assert finite(update)
            optimizer_steps += update["optimizer_steps"]
        hashes = []
        diversity = []
        candidate_samples = 0
        for c in g["candidates"]:
            rank = c["candidate"] % 2
            folder = (
                run
                / ("rank-" + str(rank))
                / ("group-" + str(index) + "-candidate-" + str(c["candidate"]))
            )
            episode = read(folder / "episode.json")
            assert episode["status"] == "complete" and episode["driver_error"] is None
            assert episode["game"] == c["game"] == g["game"]
            assert episode["seed"] == c["seed"] == g["seed"]
            assert episode["score"] == c["score"]
            assert episode["seconds"] == cfg["train_seconds"] and episode["learn"]
            assert episode["policy_version"] == version
            assert episode["initial_fingerprint"] == c["initial_fingerprint"]
            hashes.append(episode["initial_fingerprint"])
            saved = torch.load(
                folder / "rollout.pt", map_location="cpu", weights_only=True
            )
            assert saved["policy_version"] == version and saved["samples"]
            ts = [
                json.loads(x)
                for x in (folder / "transitions.jsonl").read_text().splitlines()
            ]
            calls = [call for t in ts for call in t["calls"]]
            by_id = {call["sample_id"]: call for call in calls}
            ledger = read(folder / "tool-credit.json")
            assert (
                set(by_id)
                == {s["id"] for s in saved["samples"]}
                == {r["sample_id"] for r in ledger["calls"]}
            )
            assert len(by_id) == len(calls) == len(saved["samples"])
            assert (
                abs(
                    sum(r["own_cost"] for r in ledger["calls"])
                    - ledger["total_call_cost"]
                )
                < 1e-9
            )
            assert set(episode["eligible_sample_ids"]) == {
                r["sample_id"] for r in ledger["calls"] if r["eligible_for_update"]
            }
            eligible = set(episode["eligible_sample_ids"])
            assert (
                sum(
                    s["tokens"].numel() for s in saved["samples"] if s["id"] in eligible
                )
                == c["eligible_tokens"]
            )
            outcome = episode["score"] - (
                cfg["startup_failure_penalty"]
                if episode["first_playing_observation_s"] is None
                else 0
            )
            assert abs(outcome - c["outcome"]) < 1e-12
            assert (
                abs(
                    outcome
                    - min(cfg["max_cost_penalty"], ledger["total_call_cost"])
                    - c["utility"]
                )
                < 1e-12
            )
            for interval in ledger["intervals"]:
                assert set(interval["effect_owner_sample_ids"]) <= set(by_id)
                assert set(interval["deferred_owner_sample_ids"]) <= set(by_id)
            trace = []
            for s in saved["samples"]:
                call = by_id[s["id"]]
                assert (
                    s["inputs"]
                    and s["tokens"].numel() > 0
                    and s["behavior_logps"] is not None
                )
                assert s["tokens"].tolist() == call["generated_token_ids"]
                recorded = torch.tensor(call["behavior_logps"])
                assert recorded.shape == s["behavior_logps"].shape
                assert torch.allclose(recorded, s["behavior_logps"], atol=1e-7, rtol=0)
                assert (
                    torch.isfinite(recorded).all()
                    and not call["inference_only"]
                    and call["behavior_scores_materialized"]
                )
                assert call["policy_version"] == version
                role_counts[s["role"]] = role_counts.get(s["role"], 0) + 1
                if update.get("updated") and s["id"] in eligible:
                    updated_eligible_calls += 1
                    updated_role_counts[s["role"]] = (
                        updated_role_counts.get(s["role"], 0) + 1
                    )
                trace.append(call["response"]["choices"][0]["message"]["content"])
            diversity.append(hashlib.sha256(json.dumps(trace).encode()).hexdigest())
            candidate_samples += len(saved["samples"])
            sample_count += len(saved["samples"])
            eligible_count += len(episode["eligible_sample_ids"])
        actual_match = all(h == hashes[0] for h in hashes)
        assert actual_match == g["same_initial_public_state"]
        group_summaries.append(
            {
                "group": index,
                "game": g["game"],
                "scores": [c["score"] for c in g["candidates"]],
                "initial_states_match": actual_match,
                "distinct_sampled_trajectories": len(set(diversity)),
                "updated": update.get("updated", False),
                "model_calls": candidate_samples,
                "reason": update.get("reason"),
                "optimizer_steps": update.get("optimizer_steps", 0),
                "old_policy_KL_after": update.get("kl_after", {}).get("mean"),
            }
        )
        checkpoint_meta = read(run / ("group-" + str(index)) / "policy.json")
        if update.get("updated"):
            assert update["weights_before"] == previous_digest
            assert update["weights_after"] == checkpoint_meta["trainable_sha256"]
            assert (
                update["weights_changed"] and update["weights_after"] != previous_digest
            )
            version += 1
        else:
            assert checkpoint_meta["trainable_sha256"] == previous_digest
        assert checkpoint_meta["policy_version"] == version
        previous_digest = checkpoint_meta["trainable_sha256"]
    assert metadata["trainable_sha256"] == previous_digest
    assert metadata["policy_version"] == state["policy_version"] == version
    assert (
        metadata["extra"]["completed_groups"] == len(cfg["groups"])
        and metadata["extra"]["parent_policy"] == 1176
    )
    learner = torch.load(final / "learner.pt", map_location="cpu", weights_only=True)
    assert finite(learner) and finite(
        load_file(final / "adapter/adapter_model.safetensors")
    )
    assert learner["baselines"] == {} and len(learner["distributed_rng"]) == 2
    steps = {int(v["step"]) for v in learner["optimizer"]["state"].values()}
    assert steps == ({optimizer_steps} if optimizer_steps else set())
    before = read(run / "before.json")
    after = read(run / "after.json")
    parent = read(ROOT / protocol["parent_checkpoint"] / "policy.json")
    assert before["language_sha256"] == parent["trainable_sha256"]
    assert after["language_sha256"] == metadata["trainable_sha256"]
    assert before["grounding"] == after["grounding"]
    for arm, value in serve_results.items():
        primary = before if arm == "before" else after
        assert value["language_sha256"] == primary["language_sha256"]
    serve_summary = {
        arm: {
            "served": value["served"],
            "cases": 4,
            "raw": [e["raw_best"] for e in value["episodes"]],
        }
        for arm, value in serve_results.items()
    }
    (run / "serve-probe-comparison.json").write_text(
        json.dumps(
            {
                "status": "complete" if serve_results else "not_run",
                "scope": "post-hoc new-seed30s serve diagnostic, separate from primary32 cases",
                "results": serve_summary,
                "episodes": {a: v["episodes"] for a, v in serve_results.items()},
            },
            indent=2,
        )
    )

    expected = {(g, s) for g in cfg["eval_games"] for s in cfg["eval_seeds"]}
    for arm, value in [("before", before), ("after", after)]:
        assert value["status"] == "complete" and value["weights_unchanged"]
        assert value["source_sha256"] == names
        assert (
            len(value["episodes"]) == len(expected)
            and {(r["game"], r["seed"]) for r in value["episodes"]} == expected
        )
        for row in value["episodes"]:
            assert row["status"] == "complete" and row["driver_error"] is None
            assert row["seconds"] == cfg["eval_seconds"][row["game"]]
            assert row["policy_version"] == (1176 if arm == "before" else version)
    assert not read(ROOT / "runs/general-training-v1/run-state.json")["training_active"]
    comparison = read(run / "comparison.json")
    assert comparison["status"] == "complete" and comparison[
        "evaluation_cases"
    ] == 2 * len(expected)
    report = {
        "status": "verified",
        "policy_version": version,
        "parent_policy": 1176,
        "language_sha256": metadata["trainable_sha256"],
        "adapter_file_sha256": sha(final / "adapter/adapter_model.safetensors"),
        "training_candidates": 4 * len(groups),
        "evaluation_cases": 2 * len(expected),
        "actual_sampled_calls": sample_count,
        "eligible_calls": eligible_count,
        "sampled_candidate_roles": role_counts,
        "eligible_updated_roles": updated_role_counts,
        "eligible_updated_calls": updated_eligible_calls,
        "optimizer_steps": optimizer_steps,
        "saved_tensors_finite": True,
        "distributed_rng_ranks": 2,
        "all_owned_processes_stopped": True,
        "source_and_preserved_artifact_pins_valid": True,
        "grounding1080_and_reference71_unchanged": True,
        "groups": group_summaries,
        "serve_diagnostic": serve_summary,
        "additional_diagnostic_cases": sum(v["cases"] for v in serve_results.values()),
        "weights_changed": before["language_sha256"] != after["language_sha256"],
        "suites": comparison["suites"],
        "default_promoted": False,
        "old_ppo_training_active": False,
    }
    (ROOT / ".tools" / run.name / "final-verification.json").write_text(
        json.dumps(report, indent=2)
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
