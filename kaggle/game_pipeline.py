"""All-game native experience generation -> one shared PPO update -> gameplay analysis."""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import time
from functools import partial, wraps
from pathlib import Path

from pipeline_common import (
    check_group,
    dump,
    episode_metrics,
    preflight,
    select_experience,
    sha,
    write_analysis,
    write_evaluation,
)


def collection_plan(cfg, cycle, rank, world):
    import random

    games = list(cfg["train_games"])
    random.Random(cfg["sampling_seed"] + cycle).shuffle(games)
    return [
        (game, cfg["train_seed"] + cycle, candidate)
        for candidate in range(rank, 4, world)
        for game in games
    ]


def evaluation_plan(cfg):
    """Subset evaluation retains the original per-game sampling seed index."""
    games = set(cfg.get("evaluation_subset", cfg["eval_games"]))
    full = [(g, s) for g in cfg["eval_games"] for s in cfg["eval_seeds"]]
    return [(game, seed, cfg["eval_sampling_seed"] + index)
            for index, (game, seed) in enumerate(full) if game in games]


def verify_checkpoint(path):
    from pipeline_common import safe_file

    path = Path(path)
    cert = json.loads((path / "checkpoint.json").read_text())
    if cert["schema"] != "gga-game-cycle-checkpoint-v1":
        raise ValueError("not a complete game-cycle checkpoint")
    required = {
        "policy.json",
        "learner.pt",
        "adapter/adapter_model.safetensors",
        "progress.json",
    }
    if not required <= cert["files_sha256"].keys():
        raise ValueError("incomplete checkpoint certificate")
    for name, digest in cert["files_sha256"].items():
        if sha(safe_file(path, name)) != digest:
            raise ValueError("checkpoint hash differs: " + name)
    return json.loads((path / "progress.json").read_text())


def objective_score(row, folder, cfg):
    """Fixed per-game native score, never a cross-game comparison of raw scores."""
    game = row["game"]
    if game in cfg.get("reward_metrics", {}):
        key = cfg["reward_metrics"][game]
        values = [
            json.loads(s).get("reading_after", {}).get("details", {}).get(key)
            for s in (folder / "transitions.jsonl").read_text().splitlines()
        ]
        value = max((v for v in values if isinstance(v, (float, int))), default=0)
        return min(1, max(0, value / cfg["reward_references"][game]))
    if game in cfg.get("reward_floors", {}):
        floor, reference = cfg["reward_floors"][game], cfg["reward_references"][game]
        return min(
            1, max(0, ((row.get("raw_best") or 0) - floor) / (reference - floor))
        )
    return float(row.get("score") or 0)


def environment_smoke(runtime, cfg, out):
    """CPU-only native browser/reader conformance, never claimed as model play."""
    os.environ["GGA_HARNESS_ROOT"] = str(runtime / "generalist-gaming-agent")
    sys.path.insert(0, str(runtime))
    sys.path.insert(0, str(runtime / "generalist-gaming-agent"))
    from gga.protocol import Action

    from training.env import BrowserEnv
    from training.registry import get_game

    rows = []
    for game_id in cfg["eval_games"]:
        with BrowserEnv(
            get_game(game_id), max_seconds=3, step_frames=4, seed=1777000
        ) as env:
            value = env.reset()
            value = env.step(Action("skip", {}, {}))
            reading = value.info.get("reading", {})
            if (
                not isinstance(reading.get("value"), (int, float))
                or not value.observation.image
            ):
                raise ValueError("native observation/score unavailable: " + game_id)
            rows.append(
                {
                    "game": game_id,
                    "state": reading["state"],
                    "score": reading["value"],
                    "image_bytes": len(value.observation.image),
                }
            )
            print("NATIVE_ENVIRONMENT_OK", game_id, flush=True)
    dump(
        out / "environment-smoke.json",
        {"status": "passed", "games": rows, "model_play": False},
    )
    return rows


def distributed_lifecycle(function):
    """Also clean up groups when initialization fails before the training try block."""

    @wraps(function)
    def managed(*args, **kwargs):
        import torch.distributed as dist

        preexisting, failed = dist.is_initialized(), False
        try:
            return function(*args, **kwargs)
        except BaseException:
            failed = True
            raise
        finally:
            if not preexisting and dist.is_initialized():
                try:
                    dist.destroy_process_group()
                except Exception as error:
                    if not failed:
                        raise
                    print(
                        "Distributed cleanup also failed:",
                        error,
                        file=sys.stderr,
                        flush=True,
                    )

    return managed


@distributed_lifecycle
def run(cfg, runtime, out, *, resume=None):
    os.environ.update(
        GGA_HARNESS_ROOT=str(runtime / "generalist-gaming-agent"),
        HF_HUB_OFFLINE="1",
        HF_DATASETS_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        USE_TF="0",
        USE_FLAX="0",
        USE_HUB_KERNELS="0",
        WANDB_MODE="disabled",
        TOKENIZERS_PARALLELISM="false",
    )
    sys.path.insert(0, str(runtime))
    sys.path.insert(0, str(runtime / "generalist-gaming-agent"))
    import torch
    from pipeline_policy import make_policy, stream_update

    from training import tool_ppo_rollout

    if cfg.get("agent_harness", "legacy") in {"tool_contract_v1", "tool_contract_v2", "tool_contract_v3", "tool_contract_v4"}:
        from agent_runtime import install_classes

        tool_ppo_rollout.MotorDelegatingAgent = install_classes()[0]
    if cfg.get('interaction_tools'):
        from offline_ocr import OCRProcess,prepare_input
        from skill_runtime import install_classes
        bundle,site=prepare_input(cfg['input_root'],out/'perception-worker',
            manifest_sha256=cfg['perception_manifest_sha256'])
        ocr_worker=OCRProcess(sys.executable,bundle,site_dir=site)
        import atexit
        atexit.register(ocr_worker.close)
        tool_ppo_rollout.MotorDelegatingAgent=install_classes(ocr=ocr_worker,preserve_controllers=False)[0]
    from training.distributed_context import DistributedContext
    from training.joint_policy import Sample, parameter_digest
    from training.local_delta import targets

    rank, world = (
        int(os.environ.get("RANK", "0")),
        int(os.environ.get("WORLD_SIZE", "1")),
    )
    local = int(os.environ.get("LOCAL_RANK", "0"))
    if (
        cfg["world_size"] != world
        or world not in {1, 2}
        or not torch.cuda.is_available()
    ):
        raise ValueError("launch with the declared1/2 CUDA ranks")
    torch.cuda.set_device(local)
    if "RTX PRO 6000" not in torch.cuda.get_device_name(local).upper():
        raise ValueError("this notebook requires the approved RTX Pro6000")
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        raise ValueError("native BF16 required")
    ctx = DistributedContext(rank, world)

    def acquire_output():
        if rank != 0:
            return None
        import fcntl

        out.mkdir(parents=True, exist_ok=True)
        handle = (out / "pipeline.lock").open("a")
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            handle.close()
            raise RuntimeError("another pipeline owns this output directory") from None
        return handle

    output_lock, _ = ctx.stage("output-owner-lock", acquire_output)
    proof = preflight(runtime, cfg)
    from importlib import metadata

    def hash_model():
        return (
            {p.name: sha(p) for p in sorted(Path(cfg["model"]).glob("*.safetensors"))}
            if rank == 0
            else None
        )

    model_hashes, _ = ctx.stage("local-base-model-hashes", hash_model)
    model_hashes = ctx.broadcast(model_hashes)
    if not model_hashes:
        raise FileNotFoundError("no local base model weight files")
    identity = {
        "runtime_sha256": proof["runtime_manifest_sha256"],
        "config": {
            k: v
            for k, v in cfg.items()
            if k
            not in {
                "output",
                "max_seconds",
                "model",
                "initial_checkpoint",
                "reference_checkpoint",
                "session_deadline_unix",
            }
        },
        "controller_sha256": sha(__file__),
        "policy_code_sha256": sha(Path(__file__).with_name("pipeline_policy.py")),
        "context_budget_sha256": sha(Path(__file__).with_name("context_budget.py")),
        "sft_stage_sha256": sha(Path(__file__).with_name("sft_stage.py")),
        "agent_harness_sha256": sha(Path(__file__).with_name("agent_runtime.py")),
        "action_audit_sha256": sha(Path(__file__).with_name("action_audit.py")),
        "structured_actions_sha256": sha(Path(__file__).with_name("structured_actions.py")),
        "masked_policy_sha256": sha(Path(__file__).with_name("masked_policy.py")),
        "training_retention_sha256": sha(Path(__file__).with_name("training_retention.py")),
        "ppo_preflight_sha256": sha(Path(__file__).with_name("ppo_preflight.py")),
        "ui_grounding_sha256": sha(Path(__file__).with_name("ui_grounding.py")),
        "teacher_encoder_sha256": sha(Path(__file__).with_name("train_multigame.py")),
        "model_config_sha256": sha(Path(cfg["model"]) / "config.json"),
        "model_weights_sha256": model_hashes,
        "sft_manifest_sha256": sha(Path(cfg["sft_data"]) / "manifest.json")
        if cfg["warmup_epochs"]
        else None,
        "library_versions": {
            n: metadata.version(n)
            for n in ["torch", "transformers", "peft", "bitsandbytes", "playwright"]
        },
    }
    if cfg.get('interaction_tools'):
        identity['interaction_code_sha256']={name:sha(Path(__file__).with_name(name)) for name in
            ('skill_runtime.py','scene_tools.py','goal_skills.py','interaction_supervision.py','eval_inference.py','decision_guard.py')}
    if resume:
        progress = verify_checkpoint(resume)
        if progress["identity"] != identity:
            raise ValueError("resume runtime/data/splits/code/hyperparameters differ")
    else:
        progress = {"identity": identity, "next_cycle": 0, "warmup_done": False}
    if rank == 0:
        out.mkdir(parents=True, exist_ok=True)
        if (out / "latest.json").exists() and not resume:
            raise FileExistsError(
                "existing pipeline output; resume or choose another output"
            )
        dump(out / "config.json", cfg)
        dump(out / "preflight.json", proof)
    ctx.gather(None)
    rankdir = out / ("rank-" + str(rank))
    rankdir.mkdir(exist_ok=True)
    torch.manual_seed(cfg["model_seed"])
    torch.cuda.manual_seed_all(cfg["model_seed"])
    try:
        p, _ = ctx.stage(
            "offline-load-model",
            lambda: make_policy(
                cfg,
                torch.device("cuda", local),
                resume or cfg.get("initial_checkpoint"),
                bool(resume),
            ),
        )
    except BaseException as error:
        if output_lock:
            output_lock.close()
        if rank == 0:
            dump(
                out / "status.json",
                {
                    "status": "failed",
                    "phase": "offline-load-model",
                    "error": str(error),
                    "training_started": False,
                },
            )
        raise
    ctx.same("shared-parent-weights", parameter_digest(p.model))
    if resume and p.restored_distributed_rng:
        state = p.restored_distributed_rng[rank]
        torch.set_rng_state(state["cpu"])
        torch.cuda.set_rng_state_all(state["cuda"])
    stop = {"requested": False}
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stop.update(requested=True))
    started = time.monotonic()

    def stopping(reserve=0):
        reason = (
            stop["requested"]
            or (out / "STOP").exists()
            or time.monotonic() - started >= cfg["max_seconds"] - reserve
            or time.time() >= cfg.get("session_deadline_unix", float("inf")) - reserve
        )
        return any(ctx.gather(bool(reason)))

    def save(label):
        rng = ctx.gather(
            {"cpu": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all()}
        )
        p.distributed_rng_states = rng
        checkpoint = out / "checkpoints" / label

        def publish():
            if rank != 0:
                return
            checkpoint.parent.mkdir(exist_ok=True)
            if checkpoint.exists():
                old = verify_checkpoint(checkpoint)
                if old != progress:
                    raise ValueError("checkpoint name collision")
            else:
                temp = checkpoint.with_name(checkpoint.name + ".partial")
                if temp.exists():
                    raise FileExistsError("partial checkpoint retained: " + str(temp))
                p.save(temp, {"stage": label, "all_game_pipeline": True})
                dump(temp / "progress.json", progress)
                dump(
                    temp / "checkpoint.json",
                    {
                        "schema": "gga-game-cycle-checkpoint-v1",
                        "files_sha256": {
                            f.relative_to(temp).as_posix(): sha(f)
                            for f in sorted(temp.rglob("*"))
                            if f.is_file()
                        },
                    },
                )
                temp.replace(checkpoint)
            dump(
                out / "latest.json",
                {
                    "checkpoint": str(checkpoint.relative_to(out)),
                    "policy_version": p.version,
                    "next_cycle": progress["next_cycle"],
                },
            )
            from training_retention import prune_checkpoints

            prune_checkpoints(out, cfg.get("keep_recent_checkpoints"), identity, verify_checkpoint)

        ctx.stage("atomic-pipeline-checkpoint", publish)
        return checkpoint

    from gga.game import Game
    from gga.spec import load_games

    class Shell(Game):
        def __init__(self, game_id):
            super().__init__(game_id if game_id in load_games() else "off_line")

    tool_ppo_rollout.Game = Shell

    def play(game, seed, label, learn, sampling_seed):
        folder = rankdir / label
        incomplete = folder.exists() and not (folder / "episode.json").exists()
        if (folder / "episode.json").exists():
            incomplete = (
                json.loads((folder / "episode.json").read_text())["status"]
                != "complete"
            )
        if incomplete:
            retained = folder.with_name(
                folder.name + ".interrupted-" + str(time.time_ns())
            )
            if not folder.resolve().is_relative_to(
                out.resolve()
            ) or not retained.resolve().is_relative_to(out.resolve()):
                raise ValueError("partial episode retention path rejected")
            folder.rename(retained)
        if (folder / "episode.json").exists():
            row = json.loads((folder / "episode.json").read_text())
            if row["policy_version"] != p.version:
                raise ValueError("stale episode retained: " + str(folder))
            saved_samples = []
            if learn:
                saved = torch.load(
                    folder / "rollout.pt", map_location="cpu", weights_only=True
                )
                if saved["policy_version"] != p.version:
                    raise ValueError("stale behavior tensors")
                for s in saved["samples"]:
                    saved_samples.append(
                        Sample(
                            s["id"],
                            p.version,
                            s["role"],
                            s["inputs"],
                            s["tokens"],
                            s["behavior_logps"],
                        )
                    )
                if cfg.get("structured_decoding"):
                    from masked_policy import restore_contracts

                    restore_contracts(saved_samples, folder)
                p.next_id = max([p.next_id, *(s.id for s in saved_samples)])
            return row, saved_samples
        ecfg = {
            **cfg["rollout"],
            "seconds": cfg["train_seconds_by_game"].get(game, cfg["train_seconds"])
            if learn
            else cfg["eval_seconds_by_game"].get(game, cfg["eval_seconds"]),
            "train_games": cfg["train_games"],
            "heldout_games": cfg["eval_games"],
            "train_seeds": [cfg["train_seed"] + i for i in range(cfg["cycles"])],
            "eval_seeds": cfg["eval_seeds"],
            "sampling_seed": sampling_seed,
        }
        episode_policy=p
        if not learn and cfg.get('evaluation_inference_only'):
            from eval_inference import EvaluationPolicyView
            episode_policy=EvaluationPolicyView(p,sampling_seed)
        row, samples, _ = tool_ppo_rollout.play_aligned_episode(
            episode_policy, rankdir, ecfg, game_id=game, seed=seed, label=label, learn=learn
        )
        if row["status"] != "complete":
            raise ValueError("native game driver failed: " + str(folder))
        row["objective_score"] = objective_score(row, folder, cfg)
        dump(folder / "episode.json", row)
        p.samples.clear()
        p.calls.clear()
        return row, samples

    def evaluate(label, checkpoint):
        results = []
        evaluation_games = cfg.get("evaluation_subset", cfg["eval_games"])
        digest = ctx.same("evaluation-frozen-policy", parameter_digest(p.model))
        phase = out / (label + ".json")
        if phase.exists():
            cached = json.loads(phase.read_text())
            if cached["weights_sha256"] != digest or cached["identity"] != identity:
                raise ValueError("evaluation cache differs")
            expected = {(g, s) for g in evaluation_games for s in cfg["eval_seeds"]}
            episodes = cached["episodes"]
            if (
                cached.get("status") != "complete"
                or len(episodes) != len(expected)
                or {(r["game"], r["seed"]) for r in episodes} != expected
                or any(r["status"] != "complete" for r in episodes)
            ):
                raise ValueError("incomplete evaluation cache")
            return cached["episodes"]
        if rank == 0:
            dump(out / "status.json", {"phase": label, "training_active": False})
        cases = evaluation_plan(cfg)
        for index in range(0, len(cases), world):
            if stopping():
                stamp = ctx.broadcast(time.time_ns() if rank == 0 else None)
                save("paused-" + label + "-" + str(stamp))
                if rank == 0:
                    dump(
                        out / "status.json",
                        {
                            "status": "paused",
                            "phase": label,
                            "training_active": False,
                            "completed_cases_this_rank": len(results),
                        },
                    )
                return None

            def one(index=index):
                if index + rank >= len(cases):
                    return None
                game, seed, sampling_seed = cases[index + rank]
                name = label + "-" + game + "-" + str(seed)
                play(game, seed, name, False, sampling_seed)
                p.samples.clear()
                metric=episode_metrics(rankdir / name)
                if cfg.get('interaction_tools'):
                    from interaction_metrics import summarize
                    metric['interaction']=summarize(rankdir/name)
                return metric

            value, _ = ctx.stage("native-evaluation", one)
            if value:
                results.append(value)
                print(
                    "EVAL_RESULT",
                    {
                        k: value.get(k)
                        for k in [
                            "game",
                            "seed",
                            "raw_score",
                            "valid_action_steps",
                            "non_skip_steps",
                            "fallback_steps",
                            "fallback_errors",
                            "interaction",
                        ]
                    },
                    flush=True,
                )
        results = [r for part in ctx.gather(results) for r in part]
        if parameter_digest(p.model) != digest:
            raise ValueError("evaluation modified the policy")
        if rank == 0:
            dump(
                phase,
                {
                    "status": "complete",
                    "identity": identity,
                    "weights_sha256": digest,
                    "checkpoint": str(checkpoint),
                    "episodes": results,
                },
            )
            if cfg.get("track_best_checkpoint", False):
                from training_retention import record_evaluation

                record_evaluation(out, results, checkpoint, cfg["train_games"])
        return results

    training_failed = False
    try:
        if not resume:
            save("initial")
        stage = cfg.get("training_stage", "sft_ppo")
        if cfg.get('evaluate_before_sft') and stage in {'sft_eval','sft_ppo'} and not (out/'pre-sft.json').exists():
            if progress.get('sft_steps',0) or progress.get('warmup_done'):
                raise ValueError('cannot reconstruct a missing pre-SFT baseline after training')
            original=save('pre-sft-input')
            if evaluate('pre-sft',original) is None:return
        if stage == "evaluate":
            checkpoint = save("evaluation-input")
            after = evaluate("harness-eval", checkpoint)
            if after is None:
                return
            if rank == 0:
                write_evaluation(out, after, label="기존 체크포인트 · 하네스 교정 후")
                dump(out / "status.json", {"status":"complete", "phase":"checkpoint-evaluation",
                                           "policy_version":p.version, "training_executed":False,
                                           "ppo_run":False, "official_kaggle_score":False})
            return
        if not progress["warmup_done"]:
            if stage != "ppo":
                from collections import Counter

                from sft_stage import run_sft_batches
                from train_multigame import encode_rows, load_data

                root = Path(cfg["sft_data"])
                rows, data_sha = load_data(root)
                if {r["game"] for r in rows} - set(cfg["train_games"]):
                    raise ValueError(
                        "SFT includes held-out or undeclared training games"
                    )
                if {r.get("seed") for r in rows} & set(cfg["eval_seeds"]):
                    raise ValueError("warmup/evaluation seed overlap")
                if cfg.get("agent_harness", "legacy") in {
                    "tool_contract_v1",
                    "tool_contract_v2",
                    "tool_contract_v3",
                    "tool_contract_v4",
                }:
                    from agent_runtime import supervised_rows

                    rejected = []
                    if cfg.get('interaction_tools'):
                        from interaction_supervision import prepare_rows
                        rows=prepare_rows(rows,root=root,rejected=rejected)
                    else:
                        rows = supervised_rows(rows, rejected=rejected, root=root, structured=cfg.get("structured_decoding",False))
                    if rank == 0:
                        dump(
                            out / "sft-rejected-targets.json",
                            {"count": len(rejected), "rows": rejected},
                        )
                ecfg = {
                    **cfg,
                    "max_response_tokens": cfg.get("sft_max_response_tokens", 512),
                    "close_thinking": cfg.get("structured_decoding", False),
                }
                encoded, _ = ctx.stage(
                    "encode-bootstrap",
                    lambda: encode_rows(rows, root, p.processor, ecfg),
                )
                coverage = {
                    "rows": len(rows),
                    "data_sha256": data_sha,
                    "games": dict(Counter(r["game"] for r in rows)),
                    "roles": dict(Counter(r["role"] for r in rows)),
                    "target_ops": dict(
                        Counter(r["target"].get("op", "unknown") for r in rows)
                    ),
                    "tool_targets": dict(
                        Counter(
                            str(r["target"].get("name"))
                            for r in rows
                            if r["target"].get("op") == "tool"
                        )
                    ),
                    "missing_teacher_games": sorted(
                        set(cfg["train_games"]) - {r["game"] for r in rows}
                    ),
                    "sampling": "game_balanced",
                    "objective": "teacher CE",
                    "agent_harness": cfg.get("agent_harness", "legacy"),
                }
                if rank == 0:
                    dump(out / "sft-data.json", coverage)
                    print("SFT_DATA_READY", coverage, flush=True)
                if cfg.get("structured_ppo_preflight") and not progress.get("probability_preflight_done"):
                    from ppo_preflight import request_from_row, verify

                    chosen = next((r for r in rows if r["game"] == "general_mines_v1" and r["role"] == "main"), rows[0])
                    checked, _ = ctx.stage("masked-ppo-gpu-preflight", lambda: verify(p, request_from_row(chosen, root)))
                    if rank == 0:
                        dump(out / "probability-preflight.json", checked)
                        print("MASKED_PPO_PREFLIGHT", checked, flush=True)
                    progress["probability_preflight_done"] = True
                records = [
                    {
                        "sample": Sample(
                            i,
                            p.version,
                            rows[i]["role"],
                            encoded[i][0],
                            encoded[i][1],
                            None,
                        ),
                        "game": rows[i]["game"],
                        "weight": rows[i].get('sft_weight',1.) / encoded[i][1].numel(),
                    }
                    for i in range(len(rows))
                ]
                from sft_loss import encode_fields

                for record, row in zip(records, rows):
                    target_ids, field_labels = encode_fields(p.processor.tokenizer, row['target'])
                    if target_ids != record['sample'].tokens.tolist():
                        raise ValueError('SFT field labels differ from actual encoded target')
                    record['sample'].sft_fields = field_labels
                if not run_sft_batches(
                    p,
                    ctx,
                    records,
                    cfg,
                    progress,
                    save,
                    lambda: stopping(cfg["evaluation_reserve_seconds"]),
                    out,
                ):
                    return
                # Encoded teacher pixels are large; PPO collects its own inputs.
                del encoded, records, rows
                import gc

                gc.collect()
            progress["warmup_done"] = True
        if stage == "sft_eval":
            final = save("sft-final")
            after = evaluate("sft-eval", final)
            if after is None:
                return
            if rank == 0:
                write_evaluation(out, after)
                paired_summary = None
                if cfg.get('evaluate_before_sft'):
                    from paired_evaluation import write as write_paired_sft
                    before_cert=json.loads((out/'pre-sft.json').read_text())
                    after_cert=json.loads((out/'sft-eval.json').read_text())
                    if before_cert['status']!='complete' or before_cert['identity']!=identity:
                        raise ValueError('pre-SFT baseline identity is incomplete or differs')
                    paired_summary=write_paired_sft(out,before_cert['episodes'],after,cfg,
                        before_weights=before_cert['weights_sha256'],after_weights=after_cert['weights_sha256'])
                dump(
                    out / "status.json",
                    {
                        "status": "complete",
                        "phase": "sft-evaluation",
                        "policy_version": p.version,
                        "sft_steps": progress.get("sft_steps", 0),
                        "paired_comparison": paired_summary,
                        "ppo_run": False,
                        "official_kaggle_score": False,
                    },
                )
            return
        # Optional PPO baseline is measured after SFT, before any PPO update.
        before = progress.get("before_results")
        if before is None:
            bootstrap = save("bootstrap")
            before = evaluate("before", bootstrap)
        if before is None:
            return
        if rank==0 and (out/'pre-sft.json').exists():
            original=json.loads((out/'pre-sft.json').read_text())['episodes']
            write_analysis(out/'sft-comparison',original,before)
        progress["before_results"] = before
        for cycle in range(progress["next_cycle"], cfg["cycles"]):
            if cfg.get('interaction_tools') and cfg.get('structured_ppo_preflight'):
                from ppo_preflight import request_from_row,verify
                chosen=json.loads((Path(cfg['sft_data'])/'train.jsonl').read_text().splitlines()[0])
                checked,_=ctx.stage('option-ppo-precollection-probability',
                    lambda:verify(p,request_from_row(chosen,Path(cfg['sft_data']))))
                if rank==0:dump(out/f'probability-preflight-cycle-{cycle}.json',checked)
            if stopping(cfg["evaluation_reserve_seconds"]):
                save("paused-" + str(cycle))
                if rank == 0:
                    dump(
                        out / "status.json",
                        {
                            "status": "paused",
                            "phase": "before-collection",
                            "next_cycle": cycle,
                        },
                    )
                return
            digest = ctx.same("all-games-collection-policy", parameter_digest(p.model))
            collection_cert = out / ("collection-" + str(cycle) + ".json")
            if collection_cert.exists():
                cached = json.loads(collection_cert.read_text())
                if (
                    cached["weights_sha256"] != digest
                    or cached["identity"] != identity
                    or cached["policy_version"] != p.version
                ):
                    raise ValueError("cached collection belongs to another policy")
            elif rank == 0:
                dump(
                    collection_cert,
                    {
                        "weights_sha256": digest,
                        "policy_version": p.version,
                        "identity": identity,
                    },
                )
            ctx.gather(None)
            local_episodes = []
            for game, seed, candidate in collection_plan(cfg, cycle, rank, world):
                if stopping(cfg["evaluation_reserve_seconds"]):
                    save("paused-collection-" + str(cycle))
                    if rank == 0:
                        dump(
                            out / "status.json",
                            {
                                "status": "paused",
                                "phase": "collection",
                                "next_cycle": cycle,
                                "native_episodes_reusable": True,
                            },
                        )
                    return
                label = (
                    "cycle-" + str(cycle) + "-" + game + "-candidate-" + str(candidate)
                )
                game_index = cfg["train_games"].index(game)
                result, _ = ctx.stage(
                    "all-game-candidate",
                    partial(
                        play,
                        game,
                        seed,
                        label,
                        True,
                        cfg["sampling_seed"]
                        + cycle * 10000
                        + game_index * 100
                        + candidate,
                    ),
                )
                row, samples = result
                folder = rankdir / label
                delta = json.loads((folder / "delta-credit.json").read_text())
                eligible = set(row["eligible_sample_ids"])
                item = {
                    "game": game,
                    "seed": seed,
                    "candidate": candidate,
                    "score": row.get("objective_score", 0),
                    "outcome": row.get("objective_score", 0)
                    - (
                        cfg["startup_failure_penalty"]
                        if row["first_playing_observation_s"] is None
                        else 0
                    ),
                    "initial_fingerprint": row["initial_fingerprint"],
                    "valid": row.get("delta_ppo", {}).get("valid", False),
                    "has_local_signal": game in cfg["local_games"]
                    and any(
                        abs(s["partial_return"]) > 1e-8
                        for s in delta.get("samples", {}).values()
                    ),
                    "folder": str(folder),
                }
                local_episodes.append((item, samples, eligible, delta))
                if rank == 0:
                    dump(
                        out / "status.json",
                        {
                            "phase": "collect-all-games",
                            "cycle": cycle,
                            "game": game,
                            "candidate": candidate,
                            "training_active": False,
                        },
                    )
            all_items = [
                r for part in ctx.gather([x[0] for x in local_episodes]) for r in part
            ]
            if len(all_items) != len(cfg["train_games"]) * 4:
                raise ValueError("incomplete all-game collection; no subset update")
            records, group_reports = [], []
            for game in cfg["train_games"]:
                group = sorted(
                    [r for r in all_items if r["game"] == game],
                    key=lambda r: r["candidate"],
                )
                valid, reason = check_group(group, game, cfg["train_seed"] + cycle)
                outcomes = [r["outcome"] for r in group]
                informative = max(outcomes) - min(outcomes) > 1e-8 or any(
                    r["has_local_signal"] for r in group
                )
                if valid and not informative:
                    valid, reason = (
                        False,
                        "no native difference/local event; cost-only learning forbidden",
                    )
                group_reports.append(
                    {
                        "game": game,
                        "accepted": valid,
                        "reason": reason,
                        "outcomes": outcomes,
                    }
                )
                if not valid:
                    continue
                for item, samples, eligible, delta in local_episodes:
                    if item["game"] != game:
                        continue
                    if game not in cfg["local_games"]:
                        delta = {
                            **delta,
                            "samples": {
                                sid: {**s, "partial_return": 0.0}
                                for sid, s in delta["samples"].items()
                            },
                        }
                    advantages = targets(
                        delta,
                        outcomes,
                        item["candidate"],
                        cfg["rollout"]["delta_ppo"],
                        cfg["rollout"]["local_delta"],
                    )
                    tokens = sum(s.tokens.numel() for s in samples if s.id in eligible)
                    selected = select_experience(
                        samples,
                        eligible,
                        cfg["max_update_calls_per_episode"],
                        cfg["sampling_seed"]
                        + cycle * 10000
                        + cfg["train_games"].index(game) * 100
                        + item["candidate"],
                    )
                    for sample, correction in selected:
                        if str(sample.id) in advantages:
                            records.append(
                                {
                                    "sample": sample,
                                    "advantage": advantages[str(sample.id)],
                                    "game": game,
                                    "weight": correction
                                    / (len(cfg["train_games"]) * 4 * max(1, tokens)),
                                }
                            )
            collected_digest = ctx.same(
                "frozen-until-all-games-collected", parameter_digest(p.model)
            )
            if collected_digest != digest:
                raise ValueError("collection modified the policy before shared update")
            if stopping(cfg["evaluation_reserve_seconds"]):
                save("paused-ready-update-" + str(cycle))
                return
            try:
                update = stream_update(
                    p,
                    ctx,
                    records,
                    cfg,
                    should_stop=lambda: stopping(cfg["evaluation_reserve_seconds"]),
                )
            except InterruptedError:
                save("paused-update-" + str(cycle))
                if rank == 0:
                    dump(
                        out / "status.json",
                        {
                            "status": "paused",
                            "phase": "shared-update-rolled-back",
                            "next_cycle": cycle,
                            "native_episodes_reusable": True,
                        },
                    )
                return
            progress["next_cycle"] = cycle + 1
            if rank == 0:
                dump(
                    out / ("cycle-" + str(cycle) + ".json"),
                    {
                        "games_collected": cfg["train_games"],
                        "episodes": all_items,
                        "groups": group_reports,
                        "shared_update": update,
                    },
                )
            final = save("cycle-" + str(cycle))
            if rank == 0 and cfg.get("prune_consumed_rollout_tensors", False):
                from training_retention import prune_consumed_tensors

                prune_consumed_tensors(out, cycle)
            local_episodes.clear()
            records.clear()
            samples = []
            result = None
            interval = cfg.get("evaluation_every_cycles", 0)
            if interval and (cycle + 1) % interval == 0:
                interim = evaluate("progress-cycle-" + str(cycle + 1), final)
                if interim is None:
                    return
                if rank == 0:
                    write_analysis(out / "evaluations" / ("cycle-" + str(cycle + 1)), before, interim)
                    dump(out / "latest-evaluation.json", {"completed_cycles": cycle + 1,
                        "policy_version": p.version, "episodes": interim,
                        "official_kaggle_score": False})
        final = save("final")
        after = evaluate("after", final)
        if after is None:
            return
        if rank == 0:
            write_analysis(out, before, after)
            dump(
                out / "status.json",
                {
                    "status": "complete",
                    "phase": "gameplay-analysis",
                    "policy_version": p.version,
                    "completed_cycles": progress["next_cycle"],
                    "official_kaggle_score": False,
                },
            )
    except BaseException as error:
        training_failed = True
        if rank == 0:
            dump(
                out / "status.json",
                {
                    "status": "failed",
                    "error": repr(error),
                    "next_cycle": progress["next_cycle"],
                    "completed_results_retained": True,
                },
            )
        raise
    finally:
        try:
            if (
                not training_failed
                and cfg.get("evaluate_on_pause", False)
                and progress.get("before_results")
                and not stop["requested"]
            ):
                paused = ctx.broadcast(
                    json.loads((out / "status.json").read_text()).get("status") == "paused" if rank == 0 else None
                )
                if paused and not stopping():
                    checkpoint = save("session-end-cycle-" + str(progress["next_cycle"]))
                    after = evaluate("session-end-cycle-" + str(progress["next_cycle"]), checkpoint)
                    if after is not None and rank == 0:
                        write_analysis(out / "session-end-analysis", progress["before_results"], after)
                        dump(out / "status.json", {"status":"paused", "phase":"session-budget-evaluated",
                            "policy_version":p.version,"next_cycle":progress["next_cycle"],
                            "resume_checkpoint":str(checkpoint.relative_to(out)),"official_kaggle_score":False})
        finally:
            ctx.close()
            if output_lock:
                output_lock.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--runtime", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--resume", type=Path)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    cfg = json.loads(args.config.read_text())
    proof = preflight(args.runtime, cfg)
    if args.smoke:
        environment_smoke(args.runtime.resolve(), cfg, args.out.resolve())
    elif args.check:
        print(json.dumps(proof, indent=2))
    else:
        run(cfg, args.runtime.resolve(), args.out.resolve(), resume=args.resume)


if __name__ == "__main__":
    main()
