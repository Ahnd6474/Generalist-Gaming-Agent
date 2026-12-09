"""Audited external-game adapters and bounded Qwen policy/inverse-dynamics exports."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import math
import random
import shutil
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

from . import ROOT
from .native_actions import decode, description, encode
from .qwen_data import MODEL, MODEL_REVISION, confined, read_json, sha256, write_json

SOURCES = {
    "jat-project/jat-dataset": "episode_policy",
    "EpicPinkPenguin/procgen": "frame_policy",
    "maxmill/small-worlds-pixel-platformer": "scripted_policy_and_inverse",
    "p-doom/coinrun-dataset": "inverse_only_random_policy",
}
FORMAT = "gga-qwen-native-mixture-v1"
JASMINE = "https://github.com/p-doom/jasmine/blob/420859bc99eecf6b07a7e9edf65d5d145935f1e1/data/jasmine_data/coinrun/generate_coinrun_dataset.py"


def lines(path):
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def json_line(stream, row):
    stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def rank(seed, value):
    return hashlib.sha256(f"{seed}:{value}".encode()).hexdigest()


def observation_key(context, *, legacy=False):
    ignored = {"action_space", "task_type"}
    if not legacy:
        ignored |= {"game", "objective"}
    values = {key: value for key, value in context.items() if key not in ignored}
    return hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()


def game(entry):
    return Path(entry["path"]).parent.name


def setup_imports(root):
    path = str(root / "scripts")
    if path not in sys.path:
        sys.path.insert(0, path)


def check_entry(root, entry):
    """Rehash every consumed source and bind its overlay to the existing audit."""
    if entry["status"] not in {"pass", "filtered"} or entry.get("duplicate_of"):
        raise ValueError("ineligible catalog source")
    path = confined(root / "data", entry["path"])
    result = read_json(root / "data/audit/results" / (entry["id"] + ".json"))
    stat = path.stat()
    if (
        result.get("status") not in {"pass", "filtered"}
        or result.get("version") != 1
        or result.get("size") != stat.st_size
        or result.get("mtime_ns") != stat.st_mtime_ns
        or sha256(path) != entry["sha256"]
    ):
        raise ValueError("source changed since audit: " + entry["path"])
    if not entry.get("overlay"):
        raise ValueError("missing audited row overlay")
    overlay = confined(root / "data", entry["overlay"])
    return path, overlay


def policy_overlay(path):
    blocked, ranges, fixes = set(), [], {}
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            key = row["record"]
            if row["operation"] == "replace_field" and type(key) is int:
                fixes.setdefault(key, {})[row["field"]] = row["replacement"]
            elif row["operation"] == "exclude":
                if type(key) is int:
                    blocked.add(key)
                elif isinstance(key, list) and len(key) == 2:
                    ranges.append(key)
    return blocked, ranges, fixes


def permitted(index, overlay):
    blocked, ranges, _ = overlay
    return index not in blocked and not any(a <= index < b for a, b in ranges)


def atari_frames(value):
    """RGBA here encodes FOUR grayscale timesteps, never transparency."""
    raw = value["bytes"] if isinstance(value, dict) else value
    with Image.open(io.BytesIO(raw)) as image:
        image.load()
        if image.mode != "RGBA" or image.size != (84, 84):
            raise ValueError("expected JAT 84x84 four-frame stack")
        return [channel.convert("RGB") for channel in image.split()]


def rgb_image(value):
    if isinstance(value, dict):
        value = value["bytes"]
    if isinstance(value, bytes):
        with Image.open(io.BytesIO(value)) as image:
            image.load()
            return image.convert("RGB")
    return Image.fromarray(value).convert("RGB")


def origin(entry, row, step, stage, split, episode, **extra):
    return {
        "source": entry["source"],
        "source_path": entry["path"],
        "source_sha256": entry["sha256"],
        "source_revision": entry["revision"],
        "source_split": entry["split"],
        "license": entry["license"],
        "source_row": row,
        "step": step,
        "episode": episode,
        "stage": stage,
        "split": split,
        **extra,
    }


def iter_jat(path, entry, overlay, config, split, limit):
    import pyarrow.parquet as pq

    task = game(entry)
    baby = task.startswith("babyai-")
    domain = ("babyai/" if baby else "atari/") + task.split("-", 1)[1]
    rng = random.Random(config["seed"] + int(entry["id"][:8], 16))
    for i, batch in enumerate(pq.ParquetFile(path).iter_batches(batch_size=1)):
        if not permitted(i, overlay):
            continue
        actions = batch.column("discrete_actions")[0]
        observations = batch.column(
            "discrete_observations" if baby else "image_observations"
        )[0]
        n = len(actions)
        if n == 0 or len(observations) != n:
            raise ValueError("episode alignment mismatch")
        indexes = sorted(
            rng.sample(range(n), min(n, config["steps_per_episode"], limit))
        )
        for t in indexes:
            action = actions[t].as_py()
            context = {
                "game": task,
                "objective": "Choose the next action in this game.",
            }
            images = []
            if baby:
                symbolic = observations[t].as_py()
                if len(symbolic) != 148 or not 0 <= symbolic[0] < 4:
                    raise ValueError("invalid BabyAI symbolic observation")
                context.update(
                    goal=batch.column("text_observations")[0][t].as_py(),
                    direction=symbolic[0],
                    symbolic_grid_flat=symbolic[1:],
                    grid_shape=[7, 7, 3],
                    encoding="MiniGrid object/color/state; original x,y,channel order; partial egocentric view",
                )
            else:
                images = atari_frames(observations[t].as_py())
                context["image_order"] = (
                    "four grayscale history channels, oldest to newest"
                )
            proof = origin(
                entry, i, t, "policy", split, entry["id"] + ":" + str(i), task=task
            )
            yield domain, action, context, images, proof
            limit -= 1
            if not limit:
                return


def iter_procgen(path, entry, overlay, split, limit):
    import pyarrow.parquet as pq

    task = game(entry)
    index = 0
    for batch in pq.ParquetFile(path).iter_batches(batch_size=128):
        for row in batch.to_pylist():
            i = index
            index += 1
            if not permitted(i, overlay):
                continue
            row.update(overlay[2].get(i, {}))
            context = {
                "game": task,
                "objective": "Choose the next action in this game.",
            }
            # Whole games are held out: shard boundary/terminal conventions cannot
            # accidentally put parts of one episode into both splits.
            proof = origin(
                entry, i, None, "policy", split, "procgen-game:" + task, task=task
            )
            yield (
                "procgen/" + task,
                row["action"],
                context,
                [rgb_image(row["observation"])],
                proof,
            )
            limit -= 1
            if not limit:
                return


def iter_smallworlds(root, path, entry, config, limits):
    import numpy as np

    with np.load(path, allow_pickle=False) as data:
        if int(data["action_space_version"]) != 2 or int(data["n_actions"]) != 6:
            raise ValueError("unsupported Small Worlds action version")
        actions, terminal, ep = data["actions"], data["terminal"], data["ep_id"]
        expected = (
            np.isin(actions, np.arange(6))
            & ~terminal
            & np.isfinite(data["rewards"])
            & np.isfinite(data["action_vecs"]).all(axis=1)
        )
        expected[:-1] &= ep[:-1] == ep[1:]
        expected[-1] = False
        with np.load(
            confined(root / "data", entry["transition_mask"]), allow_pickle=False
        ) as masks:
            if not np.array_equal(expected, masks["valid_transition"]):
                raise ValueError("transition mask changed")
        policies = data["policies"]
        episode_ids = list(dict.fromkeys(ep.tolist()))
        if len(episode_ids) != len(policies):
            raise ValueError("episode policy metadata mismatch")
        by_episode = dict(zip(episode_ids, policies.tolist()))
        indexes = np.flatnonzero(expected).tolist()
        random.Random(config["seed"] + int(entry["id"][:8], 16)).shuffle(indexes)
        frames = None
        split = "validation" if entry["split"] == "val" else "train"
        for t in indexes:
            policy = by_episode[int(ep[t])]
            stages = ["inverse"] + (["policy"] if policy == "scripted" else [])
            for stage in stages:
                if limits[(stage, split)] <= 0:
                    continue
                if frames is None:
                    frames = data["frames"]
                context = {"game": "smallworlds", "goal_id": int(data["goal"][t])}
                images = [rgb_image(frames[t])]
                if stage == "inverse":
                    images.append(rgb_image(frames[t + 1]))
                proof = origin(
                    entry,
                    int(t),
                    int(t),
                    stage,
                    split,
                    entry["id"] + ":" + str(ep[t]),
                    policy=policy,
                    action_vec=data["action_vecs"][t].tolist(),
                    reward=float(data["rewards"][t]),
                    task="smallworlds",
                )
                yield "smallworlds/v2", int(actions[t]), context, images, proof
                limits[(stage, split)] -= 1
            if all(limits[(stage, split)] <= 0 for stage in ("policy", "inverse")):
                return


def iter_coinrun(path, entry, overlay, limit, seed):
    import numpy as np
    from arrayrecord_portable import records
    from audit_arrayrecord import DataOnlyUnpickler

    rng = random.Random(seed)
    for i, record in enumerate(records(path)):
        if not permitted(i, overlay):
            continue
        chunk = DataOnlyUnpickler(io.BytesIO(record)).load()
        n = chunk["sequence_length"]
        video = chunk["raw_video"]
        actions = np.asarray(chunk["actions"])
        if (
            not isinstance(video, bytes)
            or len(video) != n * 64 * 64 * 3
            or actions.shape != (n,)
        ):
            raise ValueError("invalid CoinRun chunk")
        if actions.dtype.kind not in "iu" or not np.all(
            (actions >= 0) & (actions < 15)
        ):
            raise ValueError("invalid CoinRun actions")
        frames = np.frombuffer(video, dtype=np.uint8).reshape(n, 64, 64, 3)
        # Generator may store a reset observation at the END of the last chunk.
        # Never form a pair across chunks, and omit the last pair in every chunk.
        indexes = list(range(max(0, n - 2)))
        rng.shuffle(indexes)
        for t in indexes[: min(16, limit)]:
            proof = origin(
                entry,
                i,
                t,
                "inverse",
                "train",
                "coinrun-training-only",
                task="coinrun",
                policy="random",
            )
            yield (
                "coinrun/procgen",
                int(actions[t]),
                {"game": "coinrun"},
                [rgb_image(frames[t]), rgb_image(frames[t + 1])],
                proof,
            )
            limit -= 1
            if not limit:
                return


class Writer:
    def __init__(self, folder, declared):
        self.folder, self.declared = folder, declared
        (folder / "images").mkdir()
        self.images, self.streams, self.counts, self.excluded = (
            {},
            {},
            Counter(),
            Counter(),
        )
        self.rows = defaultdict(int)
        (
            self.validation_images,
            self.validation_observations,
            self.validation_episodes,
        ) = set(), set(), set()
        self.seen = set()

    def image(self, image):
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        raw = buffer.getvalue()
        digest = hashlib.sha256(raw).hexdigest()
        relative = "images/" + digest[:2] + "/" + digest + ".png"
        if digest not in self.images:
            path = self.folder / relative
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(raw)
            self.images[digest] = {
                "path": relative,
                "sha256": digest,
                "width": image.width,
                "height": image.height,
            }
        return str(self.declared / relative), digest

    def add(self, domain, action, context, images, proof):
        command = encode(domain, action)
        stage, split = proof["stage"], proof["split"]
        encoded = [self.image(image) for image in images]
        hashes = {digest for _, digest in encoded}
        observation = observation_key(context) if not images else None
        if split == "train" and (
            hashes & self.validation_images
            or observation in self.validation_observations
            or proof["episode"] in self.validation_episodes
        ):
            self.excluded["validation_overlap"] += 1
            return
        key = json.dumps(
            [stage, domain, context, [v for _, v in encoded], action], sort_keys=True
        )
        if key in self.seen:
            self.excluded["exact_sample_duplicate"] += 1
            return
        self.seen.add(key)
        if split == "validation":
            self.validation_images.update(hashes)
            if observation is not None:
                self.validation_observations.add(observation)
            self.validation_episodes.add(proof["episode"])
        context = {**context, "action_space": description(domain), "task_type": stage}
        prompt = (
            "Infer the action between the first and second image. This is inverse dynamics with a future observation, NOT a policy decision."
            if stage == "inverse"
            else "Choose the next native environment action using only the supplied observation and goal."
        )
        row = {
            "messages": [
                {
                    "role": "system",
                    "content": prompt
                    + ' Return one JSON object: {"tool":"native_step","params":{"domain":"...","action":0}}. Preserve native action IDs. Do not invent browser keys, duration or thinking.',
                },
                {
                    "role": "user",
                    "content": "<image>\n" * len(images)
                    + json.dumps(context, ensure_ascii=False)
                    .replace("<", "\\u003c")
                    .replace(">", "\\u003e"),
                },
                {"role": "assistant", "content": json.dumps(command)},
            ],
            "images": [p for p, _ in encoded],
        }
        name = stage + "." + split
        if name not in self.streams:
            self.streams[name] = (
                (self.folder / (name + ".jsonl")).open("w", encoding="utf-8"),
                (self.folder / (name + ".provenance.jsonl")).open(
                    "w", encoding="utf-8"
                ),
            )
        proof = {
            **proof,
            "row": self.rows[name],
            "domain": domain,
            "native_action": action,
            "image_sha256": [v for _, v in encoded],
            "observation_key": observation,
        }
        json_line(self.streams[name][0], row)
        json_line(self.streams[name][1], proof)
        self.rows[name] += 1
        self.counts[(stage, split, proof["source"])] += 1

    def close(self):
        for streams in self.streams.values():
            for stream in streams:
                stream.close()


def export(root, output, config):
    root, output = Path(root).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError("choose a new dataset version")
    if not output.is_relative_to(root / "data/qwen_sft"):
        raise ValueError("native export must be inside data/qwen_sft")
    for key in (
        "per_game_records",
        "files_per_game",
        "steps_per_episode",
        "smallworlds_records_per_split",
        "coinrun_inverse_records",
    ):
        if type(config[key]) is not int or config[key] <= 0:
            raise ValueError("data budgets must be positive integers")
    if not 0 < config["heldout_game_fraction"] < 0.5:
        raise ValueError("held-out game fraction must be between zero and one half")
    setup_imports(root)
    if read_json(root / "data/READY.json").get("status") != "ready" or not read_json(
        root / "data/audit/completion_summary.json"
    ).get("snapshot_audit_and_repairs_complete"):
        raise ValueError("collection not ready")
    catalog = list(lines(root / "data/curated/catalog.jsonl"))
    selected, heldout = {}, {}
    for source in ("jat-project/jat-dataset", "EpicPinkPenguin/procgen"):
        groups = defaultdict(list)
        for entry in catalog:
            if (
                entry["source"] == source
                and entry["split"] == "train"
                and entry["path"].endswith(".parquet")
            ):
                groups[game(entry)].append(entry)
        for prefix in ("atari-", "babyai-", ""):
            tasks = [
                t
                for t in groups
                if (
                    t.startswith(prefix)
                    if prefix
                    else not t.startswith(("atari-", "babyai-"))
                )
            ]
            if not tasks:
                continue
            tasks.sort(key=lambda t: rank(config["seed"], source + t))
            validation = set(
                tasks[: max(1, math.ceil(len(tasks) * config["heldout_game_fraction"]))]
            )
            heldout[source + ":" + prefix] = sorted(validation)
            for task in tasks:
                split = "validation" if task in validation else "train"
                entries = sorted(
                    groups[task], key=lambda e: rank(config["seed"], e["id"])
                )[: config["files_per_game"]]
                selected[(source, task)] = (split, entries)
    if not selected:
        raise ValueError("no native policy sources")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=".native-export-", dir=output.parent
    ) as temp:
        stage = Path(temp) / "bundle"
        stage.mkdir()
        writer = Writer(stage, output)
        consumed, inventory = {}, Counter()
        for entry in catalog:
            inventory[(entry["source"], entry["training_use"])] += 1

        def checked(entry):
            print(json.dumps({"checking": entry["path"]}), flush=True)
            path, overlay = check_entry(root, entry)
            consumed[entry["id"]] = {
                "path": entry["path"],
                "sha256": entry["sha256"],
                "overlay": entry["overlay"],
                "overlay_sha256": sha256(overlay),
            }
            return path, policy_overlay(overlay)

        try:
            # All validation observations must be registered before any training.
            for split in ("validation", "train"):
                for (source, _), (assigned, entries) in selected.items():
                    if assigned != split:
                        continue
                    budget = config["per_game_records"]
                    for entry in entries:
                        if budget <= 0:
                            break
                        path, overlay = checked(entry)
                        cap = min(
                            budget, math.ceil(config["per_game_records"] / len(entries))
                        )
                        iterator = (
                            iter_jat(path, entry, overlay, config, split, cap)
                            if source == "jat-project/jat-dataset"
                            else iter_procgen(path, entry, overlay, split, cap)
                        )
                        for sample in iterator:
                            writer.add(*sample)
                            budget -= 1
                limits = {
                    (kind, split): config["smallworlds_records_per_split"]
                    for kind in ("policy", "inverse")
                }
                entries = [
                    e
                    for e in catalog
                    if e["source"] == "maxmill/small-worlds-pixel-platformer"
                    and e["split"] == ("val" if split == "validation" else "train")
                    and e["path"].endswith(".npz")
                ]
                entries.sort(key=lambda e: rank(config["seed"], e["id"]))
                for entry in entries:
                    if all(v <= 0 for v in limits.values()):
                        break
                    path, _ = checked(entry)
                    for sample in iter_smallworlds(root, path, entry, config, limits):
                        writer.add(*sample)
                if split == "train":
                    budget = config["coinrun_inverse_records"]
                    entries = [
                        e
                        for e in catalog
                        if e["source"] == "p-doom/coinrun-dataset"
                        and e["split"] == "train"
                        and e["path"].endswith(".array_record")
                    ]
                    entries.sort(key=lambda e: rank(config["seed"], e["id"]))
                    for entry in entries:
                        if budget <= 0:
                            break
                        path, overlay = checked(entry)
                        for sample in iter_coinrun(
                            path, entry, overlay, budget, config["seed"]
                        ):
                            writer.add(*sample)
                            budget -= 1
            writer.close()
            # GUI stays a separate curriculum stage. Its own held-out families
            # are retained, rather than leaked through another browser source.
            manifest = {
                "version": 1,
                "status": "ready",
                "format": FORMAT,
                "model": MODEL,
                "model_revision": MODEL_REVISION,
                "export_root": str(output),
                "config": config,
                "heldout_games": heldout,
                "catalog_sha256": sha256(root / "data/curated/catalog.jsonl"),
                "consumed_sources": list(consumed.values()),
                "source_inventory": [
                    {"source": k[0], "use": k[1], "files": v}
                    for k, v in inventory.items()
                ],
                "counts": [
                    {"stage": k[0], "split": k[1], "source": k[2], "records": v}
                    for k, v in writer.counts.items()
                ],
                "rows": dict(writer.rows),
                "excluded": dict(writer.excluded),
                "images": list(writer.images.values()),
                "files": {},
                "alignment_reference": JASMINE,
                "limits": [
                    "Bounded initial corpus, not an export of every raw frame.",
                    "Native API actions are not GGA keyboard actions. Atari IDs are game-specific.",
                    "No CoinRun validation split: only source train was collected; inverse validation uses Small Worlds official val.",
                    "Inverse inputs include future images; never mix them into policy evaluation.",
                    "BabyAI symbolic observations are retained as text, not invented screenshots.",
                    "GUI is a separate verified curriculum dataset. Caption/classification/QA/environment assets are not action demonstrations.",
                ],
            }
            for path in stage.glob("*.jsonl"):
                manifest["files"][path.name] = sha256(path)
            write_json(stage / "manifest.json", manifest)
            verify(stage, declared_root=output)
            stage.replace(output)
        finally:
            writer.close()
    return {
        "rows": manifest["rows"],
        "excluded": manifest["excluded"],
        "images": len(manifest["images"]),
    }


def verify(folder, *, declared_root=None, legacy_observation_keys=False):
    folder = Path(folder).resolve()
    manifest = read_json(folder / "manifest.json")
    if (folder / "SUPERSEDED.json").exists() and not legacy_observation_keys:
        raise ValueError("native export superseded; use the normalized version")
    declared = Path(declared_root or manifest["export_root"])
    if (
        manifest.get("format") != FORMAT
        or manifest.get("status") != "ready"
        or manifest.get("model") != MODEL
        or manifest.get("model_revision") != MODEL_REVISION
        or (declared_root is None and folder != declared.resolve())
    ):
        raise ValueError("wrong or moved native export")
    expected = {
        stage + "." + split + suffix
        for stage in ("policy", "inverse")
        for split in ("train", "validation")
        for suffix in (".jsonl", ".provenance.jsonl")
    }
    if set(manifest["files"]) != expected:
        raise ValueError("missing curriculum files")
    if set(manifest["rows"]) != {
        stage + "." + split
        for stage in ("policy", "inverse")
        for split in ("train", "validation")
    }:
        raise ValueError("missing curriculum counts")
    for name, digest in manifest["files"].items():
        if sha256(folder / name) != digest:
            raise ValueError("native export hash mismatch")
    images = {}
    for image in manifest["images"]:
        path = confined(folder, image["path"])
        if sha256(path) != image["sha256"]:
            raise ValueError("native image hash mismatch")
        with Image.open(path) as decoded:
            decoded.load()
            if decoded.size != (image["width"], image["height"]):
                raise ValueError("native image dimensions mismatch")
        images[str(declared / image["path"])] = image["sha256"]
    keys = {
        split: {"images": set(), "episodes": set(), "observations": set()}
        for split in ("train", "validation")
    }
    for name, count in manifest["rows"].items():
        stage, split = name.split(".")
        n = 0
        from itertools import zip_longest

        for row, proof in zip_longest(
            lines(folder / (name + ".jsonl")),
            lines(folder / (name + ".provenance.jsonl")),
        ):
            if row is None or proof is None:
                raise ValueError("native provenance length mismatch")
            if proof["stage"] != stage or proof["split"] != split or proof["row"] != n:
                raise ValueError("native provenance alignment mismatch")
            if proof["source_split"] != "train" and not (
                split == "validation" and proof["source_split"] == "val"
            ):
                raise ValueError("evaluation data leaked into training")
            if stage == "policy" and (
                proof.get("policy") == "random"
                or proof["source"] == "p-doom/coinrun-dataset"
            ):
                raise ValueError("random action imitation forbidden")
            messages = row["messages"]
            if [m["role"] for m in messages] != [
                "system",
                "user",
                "assistant",
            ] or messages[1]["content"].count("<image>") != len(row["images"]):
                raise ValueError("invalid native conversation")
            if stage == "inverse" and len(row["images"]) != 2:
                raise ValueError("inverse dynamics requires exactly two images")
            if stage == "policy":
                expected_images = (
                    0
                    if proof["domain"].startswith("babyai/")
                    else 4
                    if proof["domain"].startswith("atari/")
                    else 1
                )
                if len(row["images"]) != expected_images:
                    raise ValueError("wrong policy observation encoding")
            target = json.loads(messages[2]["content"])
            if decode(target, proof["domain"]) != proof["native_action"]:
                raise ValueError("native round trip mismatch")
            hashes = [images[path] for path in row["images"]]
            if hashes != proof["image_sha256"]:
                raise ValueError("native image provenance mismatch")
            if not row["images"]:
                context = json.loads(messages[1]["content"])
                if proof["observation_key"] != observation_key(
                    context, legacy=legacy_observation_keys
                ):
                    raise ValueError("symbolic observation fingerprint mismatch")
            keys[split]["images"].update(hashes)
            keys[split]["episodes"].add(proof["episode"])
            if proof["observation_key"] is not None:
                keys[split]["observations"].add(proof["observation_key"])
            n += 1
        if n != count or n == 0:
            raise ValueError("native row count mismatch")
    for key in ("images", "episodes", "observations"):
        if keys["train"][key] & keys["validation"][key]:
            raise ValueError("native split overlap: " + key)
    return {
        "status": "verified",
        "rows": manifest["rows"],
        "images": len(images),
        "split_overlap": 0,
    }


def normalize(source, output):
    """Migrate the first exporter snapshot to global symbolic split isolation."""
    from itertools import zip_longest

    source, output = Path(source).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError("choose a new normalized dataset version")
    if not output.is_relative_to(source.parent) or output.is_relative_to(source):
        raise ValueError("normalization output must be a sibling dataset")
    verify(source, legacy_observation_keys=True)
    manifest = read_json(source / "manifest.json")
    original_sha = sha256(source / "manifest.json")
    old_root = Path(manifest["export_root"])
    image_paths = {
        str(old_root / image["path"]): image["path"] for image in manifest["images"]
    }
    with tempfile.TemporaryDirectory(
        prefix=".native-normalize-", dir=output.parent
    ) as temp:
        folder = Path(temp) / "bundle"
        folder.mkdir()
        shutil.copytree(source / "images", folder / "images")
        validation_keys, removed, counts, rows = set(), 0, Counter(), {}
        for split in ("validation", "train"):
            for stage in ("policy", "inverse"):
                name = stage + "." + split
                n = 0
                with (
                    (folder / (name + ".jsonl")).open("w", encoding="utf-8") as data,
                    (folder / (name + ".provenance.jsonl")).open(
                        "w", encoding="utf-8"
                    ) as provenance,
                ):
                    for row, proof in zip_longest(
                        lines(source / (name + ".jsonl")),
                        lines(source / (name + ".provenance.jsonl")),
                    ):
                        if row is None or proof is None:
                            raise ValueError("legacy provenance mismatch")
                        key = None
                        if not row["images"]:
                            key = observation_key(
                                json.loads(row["messages"][1]["content"])
                            )
                            proof["observation_key"] = key
                            if split == "validation":
                                validation_keys.add(key)
                            elif key in validation_keys:
                                removed += 1
                                continue
                        row["images"] = [
                            str(output / image_paths[path]) for path in row["images"]
                        ]
                        proof["row"] = n
                        json_line(data, row)
                        json_line(provenance, proof)
                        counts[(stage, split, proof["source"])] += 1
                        n += 1
                rows[name] = n
        manifest["export_root"] = str(output)
        manifest["rows"] = rows
        manifest["counts"] = [
            {"stage": key[0], "split": key[1], "source": key[2], "records": count}
            for key, count in counts.items()
        ]
        manifest.setdefault("excluded", {})["symbolic_cross_task_validation_overlap"] = removed
        manifest["normalization"] = {
            "source": str(source),
            "source_manifest_sha256": original_sha,
            "policy": "exact symbolic observation and goal independent of task name",
        }
        manifest["files"] = {name: sha256(folder / name) for name in manifest["files"]}
        write_json(folder / "manifest.json", manifest)
        verify(folder, declared_root=output)
        folder.replace(output)
    write_json(
        source / "SUPERSEDED.json",
        {"use": str(output), "reason": "global symbolic split isolation"},
    )
    return {
        "rows": rows,
        "symbolic_overlap_removed": removed,
        "images": len(manifest["images"]),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["convert", "verify", "normalize"])
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--config", type=Path, default=ROOT / "config/qwen35_native_data.json"
    )
    args = parser.parse_args(argv)
    if args.command == "normalize":
        if args.output is None:
            parser.error("normalize requires --output")
        result = normalize(args.data, args.output)
    else:
        result = (
            export(args.root, args.data, read_json(args.config))
            if args.command == "convert"
            else verify(args.data)
        )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
