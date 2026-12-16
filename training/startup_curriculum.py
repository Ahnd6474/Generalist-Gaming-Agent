"""KL-constrained startup correction using verified teacher targets and replay guards."""

from __future__ import annotations

import hashlib
import json
import random
import time
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

from gga.protocol import validate

from scripts.eval_delegation_prompt import reconstruct

from . import ROOT
from .graph_workflow import append, dump
from .joint_kl import update_policy_kl
from .joint_online import play_episode
from .joint_policy import Sample, parameter_digest
from .registry import get_game


class StartupDataset:
    def __init__(self, policy, path, source):
        self.policy, self.root = policy, Path(path).resolve()
        self.source = Path(source).resolve()
        manifest = json.loads((self.root / "manifest.json").read_text())
        if (
            manifest["format"] != "gga-startup-correction-v1"
            or manifest["status"] != "ready"
        ):
            raise ValueError("verified startup data required")
        for name, digest in manifest["files_sha256"].items():
            if hashlib.sha256((self.root / name).read_bytes()).hexdigest() != digest:
                raise ValueError("startup dataset changed")
        proofs = [
            json.loads(x)
            for x in (self.root / "teacher-verification.jsonl").read_text().splitlines()
        ]
        if not proofs or not all(
            x["verified"]
            and x["before_state"] == "menu"
            and x["after_state"] == "playing"
            for x in proofs
        ):
            raise ValueError("startup teacher targets were not executed")
        self.rows = []
        self.exact_matches = 0

        @lru_cache(maxsize=2)
        def rollout(folder):
            value = policy.torch.load(
                Path(folder) / "rollout.pt", map_location="cpu", weights_only=True
            )
            return {x["id"]: x for x in value["samples"]}

        for row in map(
            json.loads, (self.root / "train.jsonl").read_text().splitlines()
        ):
            game = row["game"]
            if (
                game not in {"asteroid_capitalist", "off_line", "blarglike"}
                or row["role"] != "main"
            ):
                raise ValueError(
                    "only authorized training games and main startup targets"
                )
            spec = get_game(game).spec
            target = row["target"]
            if target.get("op") != "act":
                raise ValueError("startup targets must be game actions")
            validate(target["tool"], target["params"], *spec.viewport)
            for image in row["images"]:
                p = (self.root / image).resolve()
                if (
                    not p.is_relative_to(self.root)
                    or hashlib.sha256(p.read_bytes()).hexdigest() != p.stem
                ):
                    raise ValueError("startup image integrity failure")
            request = reconstruct(self.root, row)
            inputs = {k: v.detach().cpu() for k, v in policy.encode(request).items()}
            if row.get("source_episode"):
                folder = (ROOT / row["source_episode"]).resolve()
                if not folder.is_relative_to(self.source) or not folder.name.startswith(
                    "train-"
                ):
                    raise ValueError(
                        "historical correction source outside training run"
                    )
                original = rollout(str(folder))[row["source_sample_id"]]["inputs"]
                if inputs.keys() != original.keys() or any(
                    not policy.torch.equal(inputs[k], original[k]) for k in inputs
                ):
                    raise ValueError(
                        "reconstructed startup input differs from actual rollout"
                    )
                self.exact_matches += 1
            text = json.dumps(target, separators=(",", ":"))
            tokens = policy.processor.tokenizer.encode(text, add_special_tokens=False)
            if not 1 <= len(tokens) <= 96:
                raise ValueError("invalid target response length")
            self.rows.append(
                {**row, "inputs": inputs, "tokens": policy.torch.tensor(tokens)}
            )
        rollout.cache_clear()
        self.asteroid = [x for x in self.rows if x["game"] == "asteroid_capitalist"]
        self.anchors = [x for x in self.rows if x["game"] != "asteroid_capitalist"]
        random.Random(20261212).shuffle(self.asteroid)
        if not self.asteroid or len(self.anchors) < 2:
            raise ValueError(
                "balanced startup corrections and keyboard anchors required"
            )
        self.guards = defaultdict(list)
        for folder in sorted(self.source.glob("train-*"), reverse=True):
            ep = json.loads((folder / "episode.json").read_text())
            if ep.get("status") != "complete" or ep.get("driver_error"):
                continue
            transitions = [
                json.loads(x)
                for x in (folder / "transitions.jsonl").read_text().splitlines()
            ]
            ids = {
                c["sample_id"]: c["role"]
                for t in transitions
                if t["reading_before"].get("state") == "playing"
                for c in t["calls"]
            }
            wanted = {
                sid: role for sid, role in ids.items() if len(self.guards[role]) < 3
            }
            if not wanted:
                continue
            value = policy.torch.load(
                folder / "rollout.pt", map_location="cpu", weights_only=True
            )
            for row in value["samples"]:
                if row["id"] in wanted and len(self.guards[row["role"]]) < 3:
                    self.guards[row["role"]].append(row)
            if len(self.guards) >= 3 and sum(len(x) for x in self.guards.values()) >= 8:
                break
        self.guard_roles = sorted(k for k, v in self.guards.items() if v)
        if not self.guard_roles:
            raise ValueError("real gameplay KL preservation guards required")
        self.proof = {
            "rows": len(self.rows),
            "historical_inputs_exact": self.exact_matches,
            "by_game": dict(Counter(x["game"] for x in self.rows)),
            "guard_roles": self.guard_roles,
            "files_sha256": manifest["files_sha256"],
        }

    def batch(self, step, asteroid_batch=4):
        chosen = [
            self.asteroid[(step * asteroid_batch + i) % len(self.asteroid)]
            for i in range(asteroid_batch)
        ]
        chosen.append(self.anchors[step % len(self.anchors)])
        samples = [
            Sample(
                1000000 + step * 100 + i,
                self.policy.version,
                "main",
                x["inputs"],
                x["tokens"],
                None,
            )
            for i, x in enumerate(chosen)
        ]
        role = self.guard_roles[step % len(self.guard_roles)]
        guard = self.guards[role][
            (step // len(self.guard_roles)) % len(self.guards[role])
        ]
        samples.append(
            Sample(
                1000000 + step * 100 + 99,
                self.policy.version,
                role,
                guard["inputs"],
                guard["tokens"],
                None,
            )
        )
        return samples, [True] * len(chosen) + [False], [x["id"] for x in chosen]


def evaluate_startup(policy, out, cfg, label):
    """Real-time model-only validation; teacher/DOM actions never enter this path."""
    recipe = cfg["startup_sft"]
    evaluation = {
        **cfg,
        "heldout_games": ["asteroid_capitalist"],
        "eval_seeds": recipe["validation_seeds"],
        "seconds": recipe.get("validation_seconds", 20),
        "max_decisions": recipe.get("validation_decisions", 8),
    }
    before = parameter_digest(policy.model)
    rows = []
    for seed in evaluation["eval_seeds"]:
        name = f"{label}-asteroid_capitalist-{seed}"
        folder = out / name
        existing = (
            json.loads((folder / "episode.json").read_text())
            if (folder / "episode.json").exists()
            else None
        )
        if (
            existing
            and existing.get("evaluated_sha256") == before
            and existing["status"] == "complete"
        ):
            row = existing
        else:
            if folder.exists():
                i = 2
                while (out / f"{name}-attempt{i}").exists():
                    i += 1
                name = f"{name}-attempt{i}"
            row, _, _ = play_episode(
                policy,
                out,
                evaluation,
                game_id="asteroid_capitalist",
                seed=seed,
                label=name,
                learn=False,
                diagnostic=False,
            )
            row["evaluated_sha256"] = before
            row["split"] = "startup-development-seed-validation"
            dump(out / name / "episode.json", row)
        if row["status"] != "complete" or row.get("driver_error"):
            raise RuntimeError("startup validation driver failed")
        rows.append(row)
        policy.samples.clear()
        policy.calls = []
    if parameter_digest(policy.model) != before:
        raise ValueError("startup validation changed model")
    result = {
        "label": label,
        "policy_version": policy.version,
        "trainable_sha256": before,
        "started": sum(
            x["render_stats"].get("state_s", {}).get("playing", 0) > 0 for x in rows
        ),
        "total": len(rows),
        "menu_seconds": [
            x["render_stats"].get("state_s", {}).get("menu", 0) for x in rows
        ],
        "seeds": evaluation["eval_seeds"],
        "seconds": evaluation["seconds"],
        "max_decisions": evaluation["max_decisions"],
        "scope": "Held-out seeds of a training game; development startup check, not hidden Kaggle test.",
        "episodes": rows,
    }
    dump(out / f"{label}.json", result)
    print("STARTUP_VALIDATION", label, result["started"], result["total"], flush=True)
    return result


def run_correction(policy, out, cfg, state, save, progress, stop, *, replay=False):
    """Persist every attempted CE step; shared optimizer/EMA/reference stay intact."""
    recipe = cfg["startup_sft"]
    if not hasattr(policy, "_startup_dataset"):
        policy._startup_dataset = StartupDataset(
            policy, ROOT / recipe["data"], ROOT / recipe["source_run"]
        )
    dataset = policy._startup_dataset
    data_proof = out / "startup-dataset-verification.json"
    if (
        data_proof.exists()
        and json.loads(data_proof.read_text())["files_sha256"]
        != dataset.proof["files_sha256"]
    ):
        raise ValueError("startup training data changed across resume")
    dump(data_proof, dataset.proof)
    state.setdefault("sft_updates_completed", 0)
    state.setdefault("startup_sft_attempts", 0)
    state.setdefault("startup_sft_initial_attempts", 0)
    state.setdefault("startup_sft_used_rows", [])
    if not replay and not (out / "startup-before.json").exists():
        progress("startup_validation")
        evaluate_startup(policy, out, cfg, "startup-before")
    count = (
        recipe["replay_steps"]
        if replay
        else max(0, recipe["max_steps"] - state["startup_sft_initial_attempts"])
    )
    for _ in range(count):
        if stop() or time.time() >= state["deadline_unix"] - cfg["final_reserve_s"]:
            return
        if state["sft_updates_completed"] >= recipe["max_total_updates"]:
            break
        step = state["startup_sft_attempts"]
        samples, mask, ids = dataset.batch(step, recipe["asteroid_batch"])
        progress("startup_sft", startup_sft_step=step)
        update = update_policy_kl(
            policy,
            samples,
            [None] * len(samples),
            lr=recipe["learning_rate"],
            cfg=cfg["kl"],
            objective="supervised",
            teacher_mask=mask,
        )
        state["startup_sft_attempts"] += 1
        if not replay:
            state["startup_sft_initial_attempts"] += 1
        if update.get("updated"):
            state["sft_updates_completed"] += 1
            state["startup_sft_used_rows"] = sorted(
                set(state["startup_sft_used_rows"]) | set(ids)
            )
        state["last_sft_update"] = {
            k: update.get(k)
            for k in [
                "updated",
                "reason",
                "policy_version",
                "loss",
                "kl_before",
                "kl_after",
                "backtracks",
                "reference_unchanged",
                "weights_after",
                "weights_changed",
                "supervised_samples",
            ]
        }
        append(
            out / "supervised-updates.jsonl",
            {"step": step, "replay": replay, "row_ids": ids, **update},
        )
        save()
        if (
            not replay
            and state["startup_sft_initial_attempts"] % recipe["validate_every"] == 0
            and state["startup_sft_initial_attempts"] >= recipe.get("validate_after", 8)
        ):
            progress("startup_validation")
            result = evaluate_startup(
                policy,
                out,
                cfg,
                f"startup-after-{state['startup_sft_initial_attempts']:03d}",
            )
            state["last_startup_validation"] = {
                k: result[k]
                for k in [
                    "label",
                    "policy_version",
                    "started",
                    "total",
                    "menu_seconds",
                    "trainable_sha256",
                ]
            }
            save()
            if result["started"] == result["total"]:
                state["startup_sft_initial_done"] = True
                save()
                return
        if not update.get("updated"):
            # Keep the user's KL bound; future RL still receives startup rewards.
            state["startup_sft_initial_done"] = True
            state["startup_sft_stopped_by_kl"] = True
            save()
            break
    if not replay:
        state["startup_sft_initial_done"] = True
        progress("startup_validation")
        result = evaluate_startup(policy, out, cfg, "startup-after-final")
        state["last_startup_validation"] = {
            k: result[k]
            for k in [
                "label",
                "policy_version",
                "started",
                "total",
                "menu_seconds",
                "trainable_sha256",
            ]
        }
        save()
