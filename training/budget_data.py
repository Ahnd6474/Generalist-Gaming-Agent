"""Build a bounded, source-covering training mixture from the full audited catalog."""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import datetime
import hashlib
import io
import json
import math
import os
import pathlib
import random

from . import ROOT
from . import full_corpus as fc
from . import native_data as nd
from .source_cache import AuditedGuard
from .trajectory_data import chunks

SEED = 20261210
NATIVE = {"jat", "procgen", "smallworlds", "coinrun"}


def rng_for(e):
    return random.Random(SEED + int(e["id"][:12], 16))


def distribute(total, entries):
    entries = sorted(entries, key=lambda e: e["id"])
    return {
        e["id"]: total // len(entries) + (i < total % len(entries))
        for i, e in enumerate(entries)
    }


def parquet_rows(path, columns, indices):
    import pyarrow.parquet as pq

    p = pq.ParquetFile(path)
    offset = 0
    indices = sorted(indices)
    position = 0
    batch_size = 1 if "image_observations" in columns else 128
    for group in range(p.num_row_groups):
        n = p.metadata.row_group(group).num_rows
        local = []
        while position < len(indices) and indices[position] < offset + n:
            local.append(indices[position] - offset)
            position += 1
        if local:
            cursor = 0
            consumed = 0
            for batch in p.iter_batches(
                batch_size=batch_size,
                row_groups=[group],
                columns=columns,
                use_threads=False,
            ):
                stop = consumed + batch.num_rows
                while cursor < len(local) and local[cursor] < stop:
                    i = local[cursor] - consumed
                    yield (
                        offset + local[cursor],
                        {c: batch.column(c)[i] for c in columns},
                    )
                    cursor += 1
                consumed = stop
                if cursor == len(local):
                    break
        offset += n
        if position == len(indices):
            break


def jat_samples(path, e, overlay, quota):
    import pyarrow.parquet as pq

    rng = rng_for(e)
    task = nd.game(e)
    baby = task.startswith("babyai-")
    domain = ("babyai/" if baby else "atari/") + task.split("-", 1)[1]
    p = pq.ParquetFile(path)
    n = p.metadata.num_rows
    selected = sorted(rng.sample(range(n), min(n, max(4, math.ceil(quota / 8)))))
    selected = [i for i in selected if nd.permitted(i, overlay)]
    per_episode = math.ceil(quota / max(1, len(selected)))
    yielded = 0
    columns = (
        ["discrete_actions", "discrete_observations", "text_observations"]
        if baby
        else ["discrete_actions", "image_observations"]
    )
    for index, row in parquet_rows(path, columns, selected):
        a = row["discrete_actions"]
        obs = row["discrete_observations" if baby else "image_observations"]
        if len(a) != len(obs) or not len(a):
            raise ValueError("JAT alignment")
        block_ids = sorted(
            rng.sample(
                range(math.ceil(len(a) / 8)),
                min(math.ceil(len(a) / 8), math.ceil(per_episode / 8) + 1),
            )
        )
        used = 0
        for block in block_ids:
            for t in range(block * 8, min(len(a), (block + 1) * 8)):
                if used >= per_episode or yielded >= quota:
                    break
                context = {
                    "game": task,
                    "objective": "Choose the next action in this game.",
                }
                images = []
                if baby:
                    symbolic = obs[t].as_py()
                    if len(symbolic) != 148:
                        raise ValueError("BabyAI observation")
                    context.update(
                        goal=row["text_observations"][t].as_py(),
                        direction=symbolic[0],
                        symbolic_grid_flat=symbolic[1:],
                        grid_shape=[7, 7, 3],
                        encoding="MiniGrid object/color/state; original x,y,channel order; partial egocentric view",
                    )
                else:
                    images = nd.atari_frames(obs[t].as_py())
                    context["image_order"] = (
                        "four grayscale history channels, oldest to newest"
                    )
                proof = nd.origin(
                    e,
                    index,
                    t,
                    "policy",
                    "train",
                    e["id"] + ":" + str(index),
                    task=task,
                    domain=domain,
                )
                yield domain, a[t].as_py(), context, images, proof
                used += 1
                yielded += 1


def procgen_samples(path, e, overlay, quota):
    import pyarrow.parquet as pq

    rng = rng_for(e)
    p = pq.ParquetFile(path)
    groups = p.num_row_groups
    # Stratify over up to four row groups; avoid reading every large image column.
    selected_groups = sorted(rng.sample(range(groups), min(4, groups)))
    counts = distribute(quota, [{"id": str(i)} for i in selected_groups])
    offsets = []
    offset = 0
    for i in range(groups):
        offsets.append(offset)
        offset += p.metadata.row_group(i).num_rows
    indices = []
    for i in selected_groups:
        n = p.metadata.row_group(i).num_rows
        indices.extend(
            offsets[i] + j for j in rng.sample(range(n), min(n, counts[str(i)]))
        )
    task = nd.game(e)
    for index, ar in parquet_rows(path, ["observation", "action"], indices):
        if not nd.permitted(index, overlay):
            continue
        row = {k: v.as_py() for k, v in ar.items()}
        row.update(overlay[2].get(index, {}))
        proof = nd.origin(
            e,
            index,
            None,
            "policy",
            "train",
            "unknown-procgen-episode:" + e["id"],
            task=task,
            domain="procgen/" + task,
        )
        yield (
            "procgen/" + task,
            row["action"],
            {"game": task, "objective": "Choose the next action in this game."},
            [nd.rgb_image(row["observation"])],
            proof,
        )


def small_samples(root, path, e, policy_quota, inverse_quota):
    import numpy as np

    rng = rng_for(e)
    with (
        np.load(path, allow_pickle=False) as d,
        np.load(root / "data" / e["transition_mask"], allow_pickle=False) as masks,
    ):
        actions, terminal, ep = d["actions"], d["terminal"], d["ep_id"]
        expected = (
            np.isin(actions, np.arange(6))
            & ~terminal
            & np.isfinite(d["rewards"])
            & np.isfinite(d["action_vecs"]).all(axis=1)
        )
        expected[:-1] &= ep[:-1] == ep[1:]
        expected[-1] = False
        if not np.array_equal(expected, masks["valid_transition"]):
            raise ValueError("SmallWorlds audit mask changed")
        by_episode = dict(zip(list(dict.fromkeys(ep.tolist())), d["policies"].tolist()))
        frames = None
        for stage, quota in [("policy", policy_quota), ("inverse", inverse_quota)]:
            candidates = np.flatnonzero(expected).tolist()
            if stage == "policy":
                candidates = [
                    t for t in candidates if by_episode[int(ep[t])] == "scripted"
                ]
            rng.shuffle(candidates)
            selected = set()
            for start in candidates:
                for t in range(start, min(len(actions), start + 8)):
                    if len(selected) >= quota:
                        break
                    if (
                        expected[t]
                        and ep[t] == ep[start]
                        and (stage != "policy" or by_episode[int(ep[t])] == "scripted")
                    ):
                        selected.add(t)
                if len(selected) >= quota:
                    break
            for t in sorted(selected):
                if frames is None:
                    frames = d["frames"]
                images = [nd.rgb_image(frames[t])]
                if stage == "inverse":
                    images.append(nd.rgb_image(frames[t + 1]))
                proof = nd.origin(
                    e,
                    t,
                    t,
                    stage,
                    "train",
                    e["id"] + ":" + str(ep[t]),
                    policy=by_episode[int(ep[t])],
                    task="smallworlds",
                    domain="smallworlds/v2",
                )
                yield (
                    "smallworlds/v2",
                    int(actions[t]),
                    {"game": "smallworlds", "goal_id": int(d["goal"][t])},
                    images,
                    proof,
                )


def coin_samples(path, e, overlay, quota):
    import numpy as np
    from arrayrecord_portable import records
    from audit_arrayrecord import DataOnlyUnpickler

    rng = rng_for(e)
    target = rng.randrange(int(e["stats"]["records"]))
    for i, raw in enumerate(records(path)):
        if i < target or not nd.permitted(i, overlay):
            continue
        x = DataOnlyUnpickler(io.BytesIO(raw)).load()
        n = int(x["sequence_length"])
        if n < 3:
            continue
        a = np.asarray(x["actions"])
        video = x["raw_video"]
        if (
            a.shape != (n,)
            or len(video) != n * 64 * 64 * 3
            or not np.isin(a, np.arange(15)).all()
        ):
            raise ValueError("CoinRun audit mismatch")
        f = np.frombuffer(video, dtype=np.uint8).reshape(n, 64, 64, 3)
        count = min(quota, n - 2)
        start = rng.randrange(n - 2 - count + 1)
        for t in range(start, start + count):
            proof = nd.origin(
                e,
                i,
                t,
                "inverse",
                "train",
                e["id"] + ":chunk:" + str(i),
                policy="random",
                domain="coinrun/procgen",
            )
            yield (
                "coinrun/procgen",
                int(a[t]),
                {"game": "coinrun"},
                [nd.rgb_image(f[t]), nd.rgb_image(f[t + 1])],
                proof,
            )
        return


def plan_entries(m, per_game=2048):
    entries = [e for e in m["entries"] if e["assigned_split"] in {"train", "by_record"}]
    bygame = collections.defaultdict(list)
    for e in entries:
        if e["kind"] in {"jat", "procgen"}:
            bygame[(e["kind"], nd.game(e))].append(e)
    q = {}
    for es in bygame.values():
        q.update(distribute(per_game, es))
    small = [e for e in entries if e["kind"] == "smallworlds"]
    sq = distribute(8192, small)
    aux = collections.defaultdict(list)
    for e in entries:
        if e["kind"] not in NATIVE:
            aux[e["kind"]].append(e)
    aq = {}
    for kind, es in aux.items():
        aq.update({e["id"]: 4 for e in es} if kind == "code" else distribute(4096, es))
    return entries, q, sq, aq


def build(output, workers=4, per_game=2048, clip=8, gui_repeat=3):
    output = pathlib.Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    if (output / "manifest.json").exists():
        raise FileExistsError("Completed corpus already exists")
    for n in ["images", "shards", "state"]:
        (output / n).mkdir(exist_ok=True)
    manifest_path = ROOT / "data/qwen_sft/full-v1/manifest.json"
    m = fc.load(manifest_path)
    nd.setup_imports(ROOT)
    entries, q, sq, aq = plan_entries(m, per_game)
    config = {
        "seed": SEED,
        "per_game": per_game,
        "trajectory_steps": clip,
        "gui_repeat": gui_repeat,
        "coinrun_steps_per_file": 4,
        "smallworlds_targets_per_stage": 8192,
        "auxiliary_targets_per_kind": 4096,
        "code_chunks_per_repository": 4,
    }
    config["code_sha256"] = {
        n: fc.sha256(ROOT / n)
        for n in [
            "training/budget_data.py",
            "training/trajectory_data.py",
            "training/full_corpus.py",
            "training/native_data.py",
            "training/source_cache.py",
        ]
    }
    config_sha = fc.digest(config)
    fc.Guard(ROOT, m, "train")  # Prime frozen validation fingerprints once.

    def image_path(image):
        if image.get("bytes") is None:
            p = pathlib.Path(image["path"])
            if not p.is_file() or not p.is_relative_to(ROOT / "data"):
                raise ValueError("Image outside corpus")
            return str(p)
        raw = image["bytes"]
        h = hashlib.sha256(raw).hexdigest()
        p = output / "images" / (h + ".png")
        if not p.exists():
            tmp = p.with_suffix(
                ".png."
                + str(os.getpid())
                + "."
                + str(__import__("threading").get_ident())
                + ".part"
            )
            tmp.write_bytes(raw)
            tmp.replace(p)
        return str(p)

    def job(e):
        state = output / "state" / (e["id"] + ".json")
        shard = output / "shards" / (e["id"] + ".jsonl")
        if state.exists():
            s = fc.load(state)
            allowed_config = s["config_sha256"] == config_sha
            migration = output / "reader_upgrade.json"
            if not allowed_config and migration.exists():
                upgrade = fc.load(migration)
                allowed_config = (
                    s["config_sha256"]
                    in upgrade.get(
                        "accepted_previous_config_sha256",
                        [upgrade["old_config_sha256"]],
                    )
                    and config_sha == upgrade["new_config_sha256"]
                )
            if not allowed_config or s["source_sha256"] != e["sha256"]:
                raise ValueError("Prepare resume config/source mismatch")
            if fc.sha256(shard) != s["shard_sha256"]:
                raise ValueError("Prepared shard changed")
            source = ROOT / "data" / e["path"]
            st = source.stat()
            if st.st_size != s["source_size"] or st.st_mtime_ns != s["source_mtime_ns"]:
                raise ValueError("Source attestation changed")
            return s
        guard = AuditedGuard(ROOT, m, "train")
        p, overlay = guard.verify(e)
        kind = e["kind"]
        if kind == "jat":
            it = jat_samples(p, e, overlay, q[e["id"]])
        elif kind == "procgen":
            it = procgen_samples(p, e, overlay, q[e["id"]])
        elif kind == "smallworlds":
            it = small_samples(ROOT, p, e, sq[e["id"]], sq[e["id"]])
        elif kind == "coinrun":
            it = coin_samples(p, e, overlay, 4)
        else:
            it = None
        rows = []
        if it is not None:

            def checked():
                for sample in it:
                    if sample[-1]["split"] != "train":
                        continue
                    row = fc.native_row(sample, guard)
                    if row is not None:
                        row["images"] = [
                            {"bytes": None, "path": image_path(im)}
                            for im in row["images"]
                        ]
                        yield row, sample[-1]

            rows = list(chunks(checked(), clip))
        else:
            rng = rng_for(e)
            reservoir = []
            limit = aq[e["id"]]
            count = 0
            for i, row in enumerate(fc.file_rows(e, guard)):
                if row is None:
                    continue
                count += 1
                proof = {
                    "source": e["source"],
                    "source_path": e["path"],
                    "source_sha256": e["sha256"],
                    "source_row": None,
                    "source_revision": e["revision"],
                    "license": e["license"],
                    "conversion_index": i,
                    "episode": e["id"] + ":aux",
                    "step": None,
                    "stage": "aux",
                    "action_targets": 0,
                }
                if len(reservoir) < limit:
                    reservoir.append((row, proof))
                else:
                    j = rng.randrange(count)
                    if j < limit:
                        reservoir[j] = (row, proof)
            rows = sorted(reservoir, key=lambda x: x[1]["conversion_index"])
        temporary = shard.with_suffix(".jsonl.part")
        targets = 0
        with temporary.open("w") as f:
            for row, proof in rows:
                row["images"] = [image_path(im) for im in row.get("images", [])]
                targets += proof.get(
                    "action_targets", 1 if proof["stage"] != "aux" else 0
                )
                f.write(
                    json.dumps(dict(row, provenance=proof), ensure_ascii=False) + "\n"
                )
        temporary.replace(shard)
        st = p.stat()
        s = {
            "id": e["id"],
            "source": e["source"],
            "source_path": e["path"],
            "kind": kind,
            "game": nd.game(e) if kind in {"jat", "procgen"} else kind,
            "config_sha256": config_sha,
            "source_sha256": e["sha256"],
            "source_size": st.st_size,
            "source_mtime_ns": st.st_mtime_ns,
            "shard_sha256": fc.sha256(shard),
            "rows": len(rows),
            "action_targets": targets,
            "excluded": dict(guard.excluded),
        }
        fc.dump(state, s)
        return s

    status = {
        "status": "building",
        "config": config,
        "total_sources": len(entries),
        "completed_sources": 0,
        "rows": 0,
        "action_targets": 0,
        "started_utc": datetime.datetime.now(datetime.UTC).isoformat(),
    }
    fc.dump(output / "progress.json", status)
    summaries = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(job, e): e["id"] for e in entries}
        for future in concurrent.futures.as_completed(futures):
            s = future.result()
            summaries.append(s)
            status["completed_sources"] += 1
            status["rows"] += s["rows"]
            status["action_targets"] += s["action_targets"]
            if status["completed_sources"] % 10 == 0:
                fc.dump(output / "progress.json", status)
    counts = collections.Counter()
    targets = collections.Counter()
    seen = set()
    dedup = 0
    train = output / "train.jsonl"
    proof_file = output / "train.provenance.jsonl"
    with train.open("w") as dst, proof_file.open("w") as proofs:

        def write(row, proof, kind, repetition=0):
            nonlocal dedup
            signature = fc.digest(row)
            if repetition == 0 and signature in seen:
                dedup += 1
                return
            if repetition == 0:
                seen.add(signature)
            dst.write(json.dumps(row, ensure_ascii=False) + "\n")
            proofs.write(
                json.dumps(
                    dict(proof, kind=kind, repetition=repetition), ensure_ascii=False
                )
                + "\n"
            )
            counts[kind] += 1
            targets[kind] += proof.get("action_targets", 0)

        for s in sorted(summaries, key=lambda x: x["id"]):
            for packed in nd.lines(output / "shards" / (s["id"] + ".jsonl")):
                proof = packed.pop("provenance")
                write(packed, proof, s["kind"])
        for index, row in enumerate(fc.gui_rows(m, "train")):
            row["images"] = [image_path(im) for im in row["images"]]
            proof = {
                "source": "gavinlaw/miniwob-qwen3vl4b-rollouts",
                "source_row": index,
                "stage": "gui",
                "action_targets": 1,
            }
            # Preserve curated records and explicitly account for the planned GUI replay.
            for repeat in range(gui_repeat):
                write(row, proof, "gui", repeat + 1)
    report = {
        "format": "gga-budgeted-trajectory-v1",
        "status": "ready",
        "root": str(ROOT),
        "config": config,
        "full_manifest_sha256": fc.sha256(manifest_path),
        "train": str(train),
        "train_sha256": fc.sha256(train),
        "provenance_sha256": fc.sha256(proof_file),
        "source_files_considered": len(entries),
        "source_files_with_samples": sum(s["rows"] > 0 for s in summaries),
        "sources_with_no_samples": [
            s["source_path"] for s in summaries if s["rows"] == 0
        ],
        "rows": sum(counts.values()),
        "rows_by_kind": dict(counts),
        "native_or_gui_targets_by_kind": dict(targets),
        "exact_conversation_duplicates_removed": dedup,
        "gui_unique_records": fc.load(
            pathlib.Path(m["gui_train"]).parent / "manifest.json"
        )["splits"]["train"]["records"],
        "images_materialized": len(list((output / "images").glob("*.png"))),
        "heldout_games": m["heldout_games"],
        "all_raw_sources_preserved": True,
        "limits": [
            "Bounded three-day mixture, not all raw frames consumed.",
            "Procgen unknown episode boundaries remain single-frame.",
            "Only consecutive same-source/episode/stage steps are merged.",
            "Every assistant action in a chunk must be supervised; verified by tokenizer tests.",
            "Auxiliary code/QA/classification is not a gameplay demonstration.",
            "GUI replay is explicit and is not additional unique data.",
        ],
    }
    fc.dump(output / "manifest.json", report)
    status.update(status="ready", rows=report["rows"])
    fc.dump(output / "progress.json", status)
    return report


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--output", type=pathlib.Path, default=ROOT / "data/qwen_sft/budget-v1"
    )
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--per-game", type=int, default=2048)
    a = p.parse_args()
    print(json.dumps(build(a.output, a.workers, a.per_game), indent=2), flush=True)


if __name__ == "__main__":
    main()
