"""Resumable CPU collection of native-verified public-pixel demonstrations.

Uses only the new isolated curriculum. Never changes a training run, downloads
models, or labels failed trajectories as successful. Raw rejected episodes stay
in the audit; only verified, schema-valid examples enter the SFT files.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "kaggle"), str(ROOT)]
SUPPORTED = ["diverse_lights_out_v1", "diverse_tic_tac_toe_ai_v1",
             "diverse_math_sprint_v1", "diverse_cookie_clicker_v1"]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".partial")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def collect(game_id, seed, split, store, out, ocr, max_inputs):
    import training  # noqa: F401 -- Registers the official protocol import path.
    from training.env import BrowserEnv
    from training.registry import get_game
    from agent_runtime import make_agent
    from diversity_teacher import PixelTeacher, UncertainPixels, WaitForPixels
    from model_harness import public_request
    from skill_runtime import VERSION
    from correction_data import context_key
    from gga.protocol import Action

    game = get_game(game_id, store)
    teacher = PixelTeacher(game_id, seed, ocr, max_inputs=max_inputs)
    agent = make_agent(teacher, interaction=True, ocr=ocr)
    steps = []
    error = None
    waits = 0
    with BrowserEnv(game, seed=seed, max_seconds=25, step_frames=4) as env:
        result = env.reset()
        initial = copy.deepcopy(result.info["reading"])
        for step in range(70):
            teacher.step = step
            try:
                action = agent.step(result.observation, env.tools())
                trace = copy.deepcopy(agent.last_trace)
                waits = 0
            except WaitForPixels as reason:
                waits += 1
                if waits > 12:
                    error = str(reason)
                    break
                action = Action("skip", {}, {})
                trace = {"status": "collector_wait", "events": [], "reason": str(reason)}
            except UncertainPixels as reason:
                error = str(reason)
                break
            before = result.info["reading"]
            result = env.step(action)
            steps.append({"step": step, "action": asdict(action), "trace": trace,
                          "execution": result.observation.last_action, "before": before,
                          "after": result.info["reading"]})
            if step and step % 15 == 0:
                print("DIVERSITY_COLLECTING", json.dumps({"game": game_id, "seed": seed, "step": step,
                    "last_kind": teacher.records[-1]["kind"] if teacher.records else None,
                    "inputs": teacher.inputs, "reading": result.info["reading"]}), flush=True)
            if len(teacher.records) >= 12 and all(r["kind"] == "settle" for r in teacher.records[-12:]):
                error = "public state did not settle within the bounded wait"
                break
            if result.terminated or result.truncated:
                break
        final = copy.deepcopy(result.info["reading"])
    valid_reading = final.get("metric_valid") is True
    gain = float(final.get("value") or 0) - float(initial.get("value") or 0)
    failed_input = any(s["execution"].get("ok") is not True for s in steps)
    if "lights_out" in game_id or "tic_tac_toe" in game_id:
        positive = valid_reading and final["state"] == "terminal" and gain > 0
    elif "math_sprint" in game_id:
        details = final.get("details", {})
        positive = valid_reading and gain >= 3 and details.get("answered") == details.get("correct")
    else:
        positive = valid_reading and gain >= 5
    positive = positive and not failed_input
    events = {e.get("sample_id"): (s, e) for s in steps for e in s["trace"].get("events", [])}
    rows = []
    for record in teacher.records:
        if not positive or record["kind"] == "settle":
            continue
        found = events.get(record["sample_id"])
        if not found:
            continue
        step, event = found
        if step["trace"].get("status") != "complete" or event.get("operation") == "invalid":
            continue
        if event.get("tool_result", {}).get("status") == "tool_error":
            continue
        # An arithmetic click is eligible only if its actual input increased the
        # native correct count, not merely because another answer succeeded.
        if record["kind"] == "arithmetic_answer":
            if step["after"].get("details", {}).get("correct", 0) <= step["before"].get("details", {}).get("correct", 0):
                continue
        request = public_request(record["request"], out)
        rows.append({"id": context_key(record["request"]), "game": game_id, "seed": seed,
                     "role": request["metadata"]["agent_role"], "kind": record["kind"], "split": split,
                     "messages": request["messages"], "target": record["target"],
                     "response_schema": request["response_schema"], "request_metadata": request["metadata"],
                     "interaction_harness": VERSION, "native_event_verified": True, "sft_weight": 1.,
                     "source_episode": f"{game_id}-{seed}", "source_step": record["step"],
                     "supervision": {"kind": "scripted-public-pixel-demonstration", "tool_call_verified": True,
                         "source_native_event_verified": True,
                         "scope": "successful whole puzzle or bounded positive progress; not proof of individual tool causality"},
                     "verification": {"initial": initial, "final": final, "gain": gain},
                     "public_evidence": record["public_evidence"], "ppo_eligible": False})
    summary = {"game": game_id, "seed": seed, "split": split, "rows": len(rows),
               "accepted": bool(positive and rows), "initial": initial, "final": final, "gain": gain,
               "ended_reason": error, "steps": len(steps), "failed_input": failed_input,
               "runtime_fallbacks": sum(s["trace"].get("status") == "fallback" for s in steps),
               "fixed_step": True, "neural_policy_evaluated": False}
    return {"summary": summary, "rows": rows, "audit_steps": steps}


def export(episodes, out):
    # Same public context cannot leak from train into validation just because a
    # seed, frame counter or sample ID differs. Keep conflicting duplicate
    # alternatives deterministic; this is SFT, not an unlabelled preference set.
    unique = {}
    removed = Counter()
    for episode in sorted(episodes, key=lambda e: e["summary"]["split"] != "train"):
        for row in episode["rows"]:
            key = (row["game"], row["id"])
            if key in unique:
                removed[row["split"]] += 1
            else:
                unique[key] = row
    rows = list(unique.values())
    for split in ("train", "validation"):
        path = out / ("train.jsonl" if split == "train" else "validation.jsonl")
        temp = path.with_suffix(".jsonl.partial")
        temp.write_text("".join(json.dumps(r, ensure_ascii=False, separators=(",", ":"))+"\n"
                                for r in rows if r["split"] == split), encoding="utf-8")
        temp.replace(path)
    manifest = {"schema": "gga-rendered-sft-v2", "rows": sum(r["split"] == "train" for r in rows),
                "validation_rows": sum(r["split"] == "validation" for r in rows),
                "games": dict(Counter(r["game"] for r in rows if r["split"] == "train")),
                "validation_games": dict(Counter(r["game"] for r in rows if r["split"] == "validation")),
                "tools": dict(Counter(r["target"].get("name", r["target"].get("op")) for r in rows)),
                "removed_duplicate_contexts": dict(removed),
                "episodes": [e["summary"] for e in episodes], "ppo_eligible": False,
                "teacher": "CPU scripted public-pixel teacher, not the learned policy",
                "limitations": "4 new games have teacher support; other registered assets are not demonstrations. Fixed 800x900 viewport and one arcade source. Cookie is simple positive progress, not expert resource management.",
                "files_sha256": {p.relative_to(out).as_posix(): digest(p) for p in [out/"train.jsonl", out/"validation.jsonl", *sorted((out/"images").iterdir())]}}
    dump(out / "manifest.json", manifest)
    return manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--store", type=Path, default=ROOT / "external_games/diversity-v1/games")
    p.add_argument("--out", type=Path, default=ROOT / ".tools/diverse-demonstrations-v2")
    p.add_argument("--games", nargs="+", choices=SUPPORTED, default=SUPPORTED)
    p.add_argument("--train-seeds", type=int, default=6)
    p.add_argument("--validation-seeds", type=int, default=2)
    p.add_argument("--max-inputs", type=int, default=12)
    p.add_argument("--seed-base", type=int, default=2062000)
    p.add_argument("--ocr-python", type=Path, default=ROOT / ".tools/perception/venv/Scripts/python.exe")
    p.add_argument("--ocr-bundle", type=Path, default=ROOT / ".tools/perception/bundle")
    args = p.parse_args()
    if min(args.train_seeds, args.validation_seeds) < 0 or not 1 <= args.max_inputs <= 30:
        p.error("invalid bounded collection counts")
    out = args.out.resolve(); out.mkdir(parents=True, exist_ok=True); (out / "images").mkdir(exist_ok=True)
    from offline_ocr import OCRProcess
    identity = {"games": args.games, "train_seeds": args.train_seeds, "validation_seeds": args.validation_seeds,
                "seed_base": args.seed_base, "max_inputs": args.max_inputs,
                "source_sha256": {name: digest(ROOT / name) for name in
                    ["scripts/collect_diverse_demonstrations.py", "kaggle/diversity_teacher.py",
                     "config/diversity_games.json", "kaggle/agent_runtime.py", "kaggle/skill_runtime.py"]},
                "game_contents": {g: digest(args.store/g/"game.json") for g in args.games}}
    lock = out / "collection-lock.json"
    if lock.exists() and json.loads(lock.read_text(encoding="utf-8")) != identity:
        raise ValueError("collection identity changed; use a new output directory")
    dump(lock, identity)
    for name, expected in identity["source_sha256"].items():
        target=out/"provenance"/name
        target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists() and digest(target)!=expected:
            raise ValueError("archived collector source differs")
        if not target.exists():target.write_bytes((ROOT/name).read_bytes())
    episodes = []
    with OCRProcess(args.ocr_python, args.ocr_bundle) as worker:
        cache = {}
        def ocr(raw):
            key = hashlib.sha256(raw).hexdigest()
            if key not in cache:
                cache[key] = worker(raw)
                if len(cache) > 96: cache.pop(next(iter(cache)))
            return copy.deepcopy(cache[key])
        for game in args.games:
            # Independent of selection/order, so adding a game never changes old seeds.
            offset = int(hashlib.sha256(game.encode()).hexdigest()[:6], 16) % 1000 * 100
            for split, count, delta in [("train", args.train_seeds, 0), ("validation", args.validation_seeds, 1000000)]:
                for j in range(count):
                    seed = args.seed_base+offset+delta+j
                    path = out / "episodes" / f"{game}-{seed}.json"
                    if path.exists():
                        episode = json.loads(path.read_text(encoding="utf-8"))
                    else:
                        try:
                            episode = collect(game, seed, split, args.store, out, ocr, args.max_inputs)
                        except Exception as error:
                            episode = {"summary": {"game": game, "seed": seed, "split": split,
                                       "rows": 0, "accepted": False, "error": repr(error)}, "rows": [], "audit_steps": []}
                        dump(path, episode)
                    episodes.append(episode)
                    manifest = export(episodes, out)
                    print("DIVERSITY_EPISODE", json.dumps(episode["summary"]), flush=True)
    print("DIVERSITY_READY", json.dumps({k:v for k,v in manifest.items() if k not in {"files_sha256", "episodes"}}), flush=True)


if __name__ == "__main__":
    main()
