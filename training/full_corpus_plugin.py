"""ms-swift registration for the full audited streaming corpus."""

import itertools
import json
import os
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from datasets import Features, IterableDataset, List, Value
from swift.callbacks import TrainerCallback, callbacks_map
from swift.dataset import DatasetMeta, register_dataset
from swift.dataset.dataset_meta import BaseDatasetLoader

from training.full_corpus import SEED, generate, gui_rows, load, native

FEATURES = Features(
    {
        "messages": List({"role": Value("string"), "content": Value("string")}),
        "images": List({"bytes": Value("binary"), "path": Value("string")}),
    }
)


def dataset_generator(manifest_path, bundles):
    m = load(manifest_path)
    for bundle in bundles:
        sources = [x for x in bundle if x.get("kind") != "gui_shard"]
        gui = [x for x in bundle if x.get("kind") == "gui_shard"]
        its = []
        if sources:
            its.append(iter(generate(manifest_path, bundles=[sources])))
        for g in gui:
            its.append(
                iter(itertools.islice(gui_rows(m, "train"), g["start"], g["end"]))
            )
        while its:
            active = []
            for it in its:
                try:
                    yield next(it)
                    active.append(it)
                except StopIteration:
                    pass
            its = active


def validation_generator(manifest_path):
    m = load(manifest_path)
    root = pathlib.Path(m["root"])
    for name in ["policy", "inverse"]:
        path = root / f"data/qwen_sft/native-v2/{name}.validation.jsonl"
        for row in native.lines(path):
            yield {
                "messages": row["messages"],
                "images": [{"bytes": None, "path": p} for p in row["images"]],
            }
    yield from gui_rows(m, "validation")


class FullCorpusLoader(BaseDatasetLoader):
    def __init__(self, **kwargs):
        self.options = kwargs

    def load(self, dataset_syntax=None, dataset_meta=None, *, use_hf=None):
        manifest_path = os.environ.get(
            "GGA_FULL_CORPUS_MANIFEST",
            str(ROOT / "data/qwen_sft/full-v1/manifest.json"),
        )
        m = load(manifest_path)
        if dataset_meta.dataset_name == "gga-full-validation":
            return IterableDataset.from_generator(
                validation_generator,
                gen_kwargs={"manifest_path": manifest_path},
                features=FEATURES,
            )
        entries = [
            e for e in m["entries"] if e["assigned_split"] in {"train", "by_record"}
        ]
        entries.sort(key=lambda e: native.rank(SEED, e["id"]))
        bundles = [entries[i : i + 8] for i in range(0, len(entries), 8)]
        # Spread the whole verified GUI train split across source shards exactly once.
        gui_count = load(pathlib.Path(m["gui_train"]).parent / "manifest.json")[
            "splits"
        ]["train"]["records"]
        for i, b in enumerate(bundles):
            start = gui_count * i // len(bundles)
            end = gui_count * (i + 1) // len(bundles)
            if start < end:
                b.append({"kind": "gui_shard", "start": start, "end": end})
        if os.environ.get("GGA_FULL_SMOKE") == "1":
            # Diagnostic-only tiny, diverse iterator; never used by the main full run.
            by_kind = {}
            for entry in entries:
                by_kind.setdefault(entry["kind"], entry)

            def smoke(manifest_path):
                for entry in by_kind.values():
                    yield from itertools.islice(
                        generate(manifest_path, bundles=[[entry]]), 2
                    )
                yield from itertools.islice(gui_rows(load(manifest_path), "train"), 2)

            return IterableDataset.from_generator(
                smoke, gen_kwargs={"manifest_path": manifest_path}, features=FEATURES
            )
        return IterableDataset.from_generator(
            dataset_generator,
            gen_kwargs={"manifest_path": manifest_path, "bundles": bundles},
            features=FEATURES,
        )


class FullPassCallback(TrainerCallback):
    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step == 10:
            control.should_save = True
        return control

    def on_epoch_end(self, args, state, control, **kwargs):
        # Iterable training needs max_steps to be configured. The sentinel must not
        # cause repeated epochs: stop after exhausting the finite full-corpus pass.
        control.should_training_stop = True
        control.should_save = True
        return control

    def on_save(self, args, state, control, **kwargs):
        if state.is_world_process_zero:
            p = pathlib.Path(args.output_dir) / "full-corpus-progress.json"
            p.write_text(
                json.dumps(
                    {
                        "global_step": state.global_step,
                        "epoch": state.epoch,
                        "pass_policy": "one finite full-corpus pass; max_steps is only a scheduler sentinel",
                        "updated_unix": time.time(),
                    },
                    indent=2,
                )
            )


callbacks_map["gga_full_pass"] = FullPassCallback
for name in ["gga-full-train", "gga-full-validation"]:
    register_dataset(
        DatasetMeta(
            dataset_name=name,
            hf_dataset_id=name,
            loader=FullCorpusLoader,
            huge_dataset=True,
        ),
        exist_ok=True,
    )

from training.qwen_compat import install_qwen35_position_compat

install_qwen35_position_compat()
