"""Compact the bounded corpus, freeze validation, and cache lengths (never pixels)."""

from __future__ import annotations

import argparse
import collections
import itertools
import json
import pathlib
import random

from . import ROOT
from . import full_corpus as fc
from .compact_inputs import pack_native, repack

NATIVE = {"jat", "procgen", "coinrun", "smallworlds"}


def subset(rows, provenance, count, seed):
    groups = collections.defaultdict(list)
    for row, proof in zip(rows, provenance):
        group = proof.get("family") or proof.get("task") or proof.get("source")
        groups[str(group)].append((row, proof))
    rng = random.Random(seed)
    for group in groups.values():
        rng.shuffle(group)
    keys = sorted(groups)
    chosen = []
    while keys and len(chosen) < count:
        live = []
        for key in keys:
            if len(chosen) >= count:
                break
            if groups[key]:
                chosen.append(groups[key].pop())
                live.append(key)
        keys = live
    return chosen


def validation_rows():
    m = fc.load(ROOT / "data/qwen_sft/native-v2/manifest.json")
    gui = fc.load(ROOT / "data/qwen_sft/miniwob-v1/manifest.json")
    out = []
    for stage, n in [("policy", 384), ("inverse", 128), ("gui", 512)]:
        base = (
            ROOT / "data/qwen_sft" / ("miniwob-v1" if stage == "gui" else "native-v2")
        )
        name = "validation" if stage == "gui" else stage + ".validation"
        rows_path = base / (name + ".jsonl")
        proof_path = base / (name + ".provenance.jsonl")
        expected = (gui if stage == "gui" else m)["files"]
        if (
            fc.sha256(rows_path) != expected[rows_path.name]
            or fc.sha256(proof_path) != expected[proof_path.name]
        ):
            raise ValueError("Frozen validation changed")
        for row, proof in subset(
            fc.native.lines(rows_path), fc.native.lines(proof_path), n, 20261210
        ):
            if stage != "gui":
                row = pack_native([row])
            out.append((row, dict(proof, kind="validation_" + stage)))
    return out


def pilot_rows(source):
    m = fc.load(ROOT / "data/qwen_sft/full-v1/manifest.json")
    entries = [e for e in m["entries"] if e["assigned_split"] in {"train", "by_record"}]
    selected = []
    counts = collections.Counter()
    for e in entries:
        k = e["kind"]
        if k == "jat":
            k = "jat_babyai" if "/babyai-" in e["path"] else "jat_atari"
        if counts[k] >= 2:
            continue
        state = source / "state" / (e["id"] + ".json")
        if not state.exists():
            continue
        for packed in fc.native.lines(source / "shards" / (e["id"] + ".jsonl")):
            proof = packed.pop("provenance")
            kind = e["kind"]
            row = repack(packed) if kind in NATIVE else packed
            selected.append((row, dict(proof, kind=kind)))
            counts[k] += 1
            if counts[k] >= 2:
                break
    # Original curated train fallback supplies any not-yet-finished native type.
    if counts["procgen"] < 2:
        for row, proof in zip(
            fc.native.lines(ROOT / "data/qwen_sft/native-v2/policy.train.jsonl"),
            fc.native.lines(
                ROOT / "data/qwen_sft/native-v2/policy.train.provenance.jsonl"
            ),
        ):
            if proof["source"] == "EpicPinkPenguin/procgen":
                selected.append((pack_native([row]), dict(proof, kind="procgen")))
                counts["procgen"] += 1
                if counts["procgen"] >= 2:
                    break
    for row in itertools.islice(
        fc.native.lines(ROOT / "data/qwen_sft/miniwob-v1/train.jsonl"), 4
    ):
        selected.append((row, {"kind": "gui", "action_targets": 1}))
    if not counts["jat_babyai"] or not counts["jat_atari"]:
        raise ValueError("Wait for native pilot shards")
    return selected


def compose(source, output, pilot=False):
    source = pathlib.Path(source).resolve()
    output = pathlib.Path(output).resolve()
    if (output / "manifest.json").exists():
        return fc.load(output / "manifest.json")
    output.mkdir(parents=True, exist_ok=True)
    parent = (
        fc.load(source / "manifest.json")
        if not pilot
        else {"rows": 0, "config": {"pilot": True}}
    )
    if not pilot and (
        fc.sha256(source / "train.jsonl") != parent["train_sha256"]
        or fc.sha256(source / "train.provenance.jsonl") != parent["provenance_sha256"]
    ):
        raise ValueError("Parent training data changed")
    if not pilot and parent["status"] != "ready":
        raise ValueError("Source corpus not ready")
    train = output / "train.jsonl"
    provenance = output / "train.provenance.jsonl"
    counts = collections.Counter()

    def converted():
        for row, proof in zip(
            fc.native.lines(source / "train.jsonl"),
            fc.native.lines(source / "train.provenance.jsonl"),
        ):
            before = [x for x in row["messages"] if x["role"] == "assistant"]
            if proof["kind"] in NATIVE:
                row = repack(row)
            if [x for x in row["messages"] if x["role"] == "assistant"] != before:
                raise ValueError("Action labels changed")
            if sum(x["content"].count("<image>") for x in row["messages"]) != len(
                row["images"]
            ):
                raise ValueError("Image alignment changed")
            yield row, proof

    rows = pilot_rows(source) if pilot else converted()
    with train.open("w") as f, provenance.open("w") as p:
        for row, proof in rows:
            counts[proof["kind"]] += 1
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
            p.write(json.dumps(proof, ensure_ascii=False) + "\n")
    validation = validation_rows()
    with (
        (output / "validation.jsonl").open("w") as f,
        (output / "validation.provenance.jsonl").open("w") as p,
    ):
        for row, proof in validation:
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
            p.write(json.dumps(proof, ensure_ascii=False) + "\n")
    report = dict(
        parent,
        format="gga-balanced-compact-v2",
        status="prepared",
        train=str(train),
        train_sha256=fc.sha256(train),
        provenance_sha256=fc.sha256(provenance),
        validation_sha256=fc.sha256(output / "validation.jsonl"),
        parent_budget_manifest=str(source / "manifest.json"),
        parent_budget_manifest_sha256=fc.sha256(source / "manifest.json")
        if not pilot
        else None,
        compact_codec_sha256=fc.sha256(ROOT / "training/compact_inputs.py"),
        rows=sum(counts.values()),
        rows_by_kind=dict(counts),
        pilot=pilot,
        validation_rows=len(validation),
    )
    fc.dump(output / "manifest.json", report)
    return report


def cache_lengths(output, workers=4):
    output = pathlib.Path(output).resolve()
    m = fc.load(output / "manifest.json")
    if m["status"] == "ready":
        return m
    import torch
    from datasets import Dataset
    from swift import get_model_processor, get_template

    from .balance_tokens import choose

    torch.set_num_threads(1)
    _, processor = get_model_processor(
        str(ROOT / ".tools/models/Qwen3.5-4B"),
        load_model=False,
        use_hf=True,
        model_kwargs={"use_kernels": False},
    )
    template = get_template(
        processor,
        max_length=8192,
        max_pixels=393216,
        loss_scale="default+ignore_empty_think",
        enable_thinking=False,
    )
    template.mode = "train"
    memo = {}

    def length(row):
        row = dict(row)
        key = fc.digest(row)
        if key not in memo:
            encoded = template.encode(row)
            labels = encoded["labels"]
            memo[key] = {
                "lengths": len(encoded["input_ids"]),
                "_gga_target_tokens": sum(t != -100 for t in labels),
                "_gga_responses": sum(t == 248046 for t in labels),
            }
            if len(memo) > 8192:
                memo.pop(next(iter(memo)))
        return memo[key]

    cached = {}
    for name in ["train", "validation"]:
        source = (
            pathlib.Path(m["train"]) if name == "train" else output / "validation.jsonl"
        )
        dataset = Dataset.from_json(
            str(source), cache_dir=str(ROOT / ".tools/budget-arrow")
        )
        dataset = dataset.map(
            length,
            num_proc=workers,
            writer_batch_size=32,
            load_from_cache_file=True,
            desc="Length and target count: " + name,
        )
        if len(dataset) != m["rows" if name == "train" else "validation_rows"]:
            raise ValueError("Preprocessing changed row count")
        cached[name] = dataset
    proof_path = pathlib.Path(
        m.get("provenance_file", output / "train.provenance.jsonl")
    )
    provenance = list(fc.native.lines(proof_path))
    if len(provenance) != len(cached["train"]):
        raise ValueError("Provenance row alignment")
    if not m.get("balanced_selection") and not m.get("pilot"):
        kinds = [p["kind"] for p in provenance]
        sources = [p.get("source_path", p.get("source", "")) for p in provenance]
        costs = list(cached["train"]["_gga_target_tokens"])
        selected, balance = choose(kinds, sources, costs)
        selected_dataset = cached["train"].select(selected)
        train = output / "train.selected.jsonl"
        proof_file = output / "train.selected.provenance.jsonl"
        with train.open("w") as f, proof_file.open("w") as p:
            for i, row in zip(selected, selected_dataset):
                canonical = {k: row[k] for k in ["messages", "images"]}
                f.write(
                    json.dumps(canonical, ensure_ascii=False, separators=(",", ":"))
                    + "\n"
                )
                p.write(json.dumps(provenance[i], ensure_ascii=False) + "\n")
        m.update(
            candidate_rows=m["rows"],
            candidate_train_sha256=m["train_sha256"],
            rows=len(selected),
            train=str(train),
            train_sha256=fc.sha256(train),
            provenance_file=str(proof_file),
            provenance_sha256=fc.sha256(proof_file),
            balanced_selection=balance,
        )
        provenance = [provenance[i] for i in selected]
        cached["train"] = selected_dataset
        m["rows_by_kind"] = dict(collections.Counter(p["kind"] for p in provenance))
        fc.dump(output / "manifest.json", m)
    for name, dataset in cached.items():
        dataset.save_to_disk(str(output / "cached" / name))
    chosen = []
    seen = collections.Counter()
    for i, proof in enumerate(provenance):
        kind = proof["kind"]
        if kind == "jat":
            kind = (
                "jat_babyai"
                if "/babyai-" in proof.get("source_path", "")
                else "jat_atari"
            )
        if seen[kind] < 2:
            chosen.append(i)
            seen[kind] += 1
    lengths = list(cached["train"]["lengths"])
    chosen += sorted(range(len(lengths)), key=lambda i: lengths[i])[:2]
    chosen += sorted(range(len(lengths)), key=lambda i: lengths[i])[-4:]
    chosen = sorted(set(chosen))
    cached["train"].select(chosen).save_to_disk(str(output / "cached/smoke_train"))
    n = len(cached["validation"])
    indices = sorted({i * (n - 1) // 63 for i in range(min(n, 64))})
    cached["validation"].select(indices).save_to_disk(
        str(output / "cached/smoke_validation")
    )
    totals = collections.Counter()
    responses = collections.Counter()
    for p, t, r in zip(
        provenance,
        cached["train"]["_gga_target_tokens"],
        cached["train"]["_gga_responses"],
    ):
        key = ("native_" + p["stage"]) if p["kind"] in NATIVE else p["kind"]
        totals[key] += t
        responses[key] += r
    files = {
        str(p.relative_to(output / "cached")): fc.sha256(p)
        for p in (output / "cached").rglob("*")
        if p.is_file()
    }
    stats = {
        "train_lengths_min": min(lengths),
        "train_lengths_max": max(lengths),
        "train_lengths_mean": sum(lengths) / len(lengths),
        "train_rows": len(lengths),
        "smoke_rows": len(chosen),
        "files": files,
        "train_sha256": m["train_sha256"],
        "validation_sha256": m["validation_sha256"],
        "max_length": 8192,
        "max_pixels": 393216,
        "pixels_cached": False,
        "target_tokens_by_kind": dict(totals),
        "responses_by_kind": dict(responses),
    }
    fc.dump(output / "cache.json", stats)
    m.update(
        status="ready",
        cache_sha256=fc.sha256(output / "cache.json"),
        cached_root=str(output / "cached"),
        length_statistics={k: v for k, v in stats.items() if k != "files"},
    )
    fc.dump(output / "manifest.json", m)
    return m


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--source", type=pathlib.Path, default=ROOT / "data/qwen_sft/budget-v1"
    )
    p.add_argument(
        "--output", type=pathlib.Path, default=ROOT / "data/qwen_sft/budget-v2"
    )
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    compose(a.source, a.output, a.pilot)
    print(json.dumps(cache_lengths(a.output, a.workers), indent=2))


if __name__ == "__main__":
    main()
