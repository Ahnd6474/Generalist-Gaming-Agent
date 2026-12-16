"""Create portable main-agent startup targets from failed public train rollouts.

Teacher actions are executed in fresh browser environments. Privileged reader
state and canvas geometry stay in provenance, never in the model request.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from collections import Counter
from pathlib import Path

from gga.protocol import Action, validate

from scripts.eval_delegation_prompt import reconstruct
from submission.delegation import DelegatingAgent, DelegationConfig
from submission.llm_interface import LLMConfig

from . import ROOT
from .env import BrowserEnv
from .graph_workflow import dump, sft_request
from .registry import get_game


def teacher_action(game):
    if game == "asteroid_capitalist":
        # Public original pixels, independently checked against the visible label.
        return {
            "op": "act",
            "tool": "click",
            "params": {"x": 800, "y": 625, "button": "left"},
        }
    if game in {"off_line", "blarglike"}:
        return {"op": "act", "tool": "press_key", "params": {"key": "Space"}}
    raise ValueError("startup teacher supports authorized train games only")


class Teacher:
    def __init__(self, target):
        self.target = target
        self.request = None

    def complete(self, request):
        self.request = copy.deepcopy(request)
        return {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(self.target, separators=(",", ":"))
                    },
                    "finish_reason": "stop",
                }
            ]
        }


def verified_case(game, seed):
    target = teacher_action(game)
    definition = get_game(game)
    validate(target["tool"], target["params"], *definition.spec.viewport)
    with BrowserEnv(game, seed=seed, max_seconds=10, step_frames=4) as env:
        before = env.reset()
        if before.info["reading"]["state"] != "menu":
            raise ValueError("teacher requires an observed menu")
        teacher = Teacher(target)
        agent = DelegatingAgent(
            teacher,
            LLMConfig(model="Qwen/Qwen3.5-4B", max_images=1),
            DelegationConfig(max_tokens=96),
        )
        action = agent.step(before.observation, env.tools())
        after = env.step(action)
        for _ in range(30):
            if after.info["reading"]["state"] == "playing":
                break
            after = env.step(Action("skip", {}))
        reading = after.info["reading"]
        if reading["state"] != "playing" or not reading.get("metric_valid"):
            raise RuntimeError(f"teacher action did not start {game}/{seed}")
        return teacher.request, {
            "game": game,
            "seed": seed,
            "target": target,
            "verified": True,
            "before_state": "menu",
            "after_state": "playing",
            "start_game_seconds": after.observation.elapsed_s,
            "viewport": list(definition.spec.viewport),
            "asset_content_id": definition.provenance["content_id"],
        }


def export_request(out, request):
    return sft_request(out, request)


def build(source, out):
    source, out = Path(source).resolve(), Path(out).resolve()
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True)
    proofs = []
    rows = []
    for game in ["asteroid_capitalist", "off_line", "blarglike"]:
        for seed in range(30001, 30005):
            request, proof = verified_case(game, seed)
            proof["split"] = "train"
            proofs.append(proof)
            rows.append(
                {
                    **export_request(out, request),
                    "role": "main",
                    "target": teacher_action(game),
                    "kind": "fresh_verified_start",
                    "game": game,
                    "source_seed": seed,
                    "verification": len(proofs) - 1,
                }
            )
            print("START_TEACHER", game, seed, "verified", flush=True)
            dump(out / "status.json", {"phase": "teacher", "verified": len(proofs)})
    for seed in range(40001, 40009):
        request, proof = verified_case("asteroid_capitalist", seed)
        proof["split"] = "validation"
        proofs.append(proof)
    # Never consume held-out Cavebots or evaluation-* trajectories for SFT.
    failures = 0
    for folder in sorted(source.glob("train-*")):
        ep = json.loads((folder / "episode.json").read_text())
        if (
            ep.get("game") != "asteroid_capitalist"
            or ep.get("status") != "complete"
            or ep.get("driver_error")
            or ep.get("raw_best") is not None
        ):
            continue
        transitions = [
            json.loads(s)
            for s in (folder / "transitions.jsonl").read_text().splitlines()
        ]
        eligible = [
            t
            for t in transitions
            if t["reading_before"].get("state") == "menu"
            and t["reading_after"].get("state") == "menu"
            and t["observation"]["elapsed_s"] < 90
        ]
        if not eligible:
            continue
        failures += 1
        indices = sorted(
            {0, min(1, len(eligible) - 1), len(eligible) // 3, 2 * len(eligible) // 3}
        )
        for index in indices:
            t = eligible[index]
            call = next((c for c in t["calls"] if c["role"] == "main"), None)
            if call is None:
                continue
            request = reconstruct(folder, call)
            row = {
                **export_request(out, request),
                "role": "main",
                "target": teacher_action("asteroid_capitalist"),
                "kind": "historical_start_failure_correction",
                "game": "asteroid_capitalist",
                "source_seed": ep["seed"],
                "source_episode": str(folder.relative_to(ROOT)),
                "source_sample_id": call["sample_id"],
                "verification_mode": "Same pinned public menu geometry; action independently executed on 12 fresh Asteroid instances.",
            }
            rows.append(row)
    deduplicated = {}
    for row in rows:
        key = hashlib.sha256(
            json.dumps(
                {k: row[k] for k in ["messages", "images", "target"]}, sort_keys=True
            ).encode()
        ).hexdigest()
        row["id"] = key
        deduplicated.setdefault(key, row)
    rows = list(deduplicated.values())
    for name, values in [("train.jsonl", rows), ("teacher-verification.jsonl", proofs)]:
        (out / name).write_text(
            "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in values)
        )
    manifest = {
        "format": "gga-startup-correction-v1",
        "status": "ready",
        "rows": len(rows),
        "by_game": dict(Counter(x["game"] for x in rows)),
        "by_kind": dict(Counter(x["kind"] for x in rows)),
        "failure_episodes": failures,
        "teacher_verified": len(proofs),
        "validation_seeds": list(range(40001, 40009)),
        "scope": "Official train games only; held-out Cavebots excluded; fresh teacher execution is not exact historical state replay.",
        "files_sha256": {
            n: hashlib.sha256((out / n).read_bytes()).hexdigest()
            for n in ["train.jsonl", "teacher-verification.jsonl"]
        },
    }
    dump(out / "manifest.json", manifest)
    dump(out / "status.json", {"phase": "ready", **manifest})
    print(json.dumps(manifest), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--source", type=Path, default=ROOT / "runs/joint-official-long-kl-v2"
    )
    p.add_argument("--out", type=Path, default=ROOT / "data/startup_correction/v1")
    a = p.parse_args()
    build(a.source, a.out)


if __name__ == "__main__":
    main()
