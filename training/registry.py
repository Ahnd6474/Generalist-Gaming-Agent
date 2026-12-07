"""Versioned local game imports, asset integrity and explicit dataset splits."""

from __future__ import annotations

import hashlib
import json
import math
import re
import shutil
import tempfile
import zipfile
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from urllib.request import urlopen

from gga.spec import GameSpec, load_games
from gga.state import Reader, reader_js

from . import HARNESS, ROOT
from .readers import READERS

DEFAULT_STORE = ROOT / "data" / "games"


@dataclass(frozen=True)
class LocalSpec(GameSpec):
    asset_root: Path = HARNESS / "assets"

    @property
    def entry_path(self) -> Path:
        return self.asset_root / self.entry


@dataclass(frozen=True)
class GameDefinition:
    spec: LocalSpec
    reader: Reader | None
    init_script: str
    provenance: dict
    split: str


def _files(root: Path) -> dict[str, str]:
    result = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError("game bundles must not contain symlinks")
        if path.is_file():
            with path.open("rb") as handle:
                result[path.relative_to(root).as_posix()] = hashlib.file_digest(
                    handle, "sha256"
                ).hexdigest()
    return result


def content_id(files: dict) -> str:
    return hashlib.sha256(
        json.dumps(files, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _relative(root: Path, value: str) -> Path:
    path = (root / value).resolve()
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        raise ValueError(f"file is missing or outside the game bundle: {value}")
    return path


def import_game(
    source: Path,
    *,
    game_id: str,
    entry: str,
    reader_file: Path,
    description: str,
    controls: str,
    license_name: str,
    source_url: str = "",
    viewport=(640, 640),
    reference=1.0,
    direction="maximize",
    floor=0.0,
    split="train",
    family: str | None = None,
    store: Path = DEFAULT_STORE,
) -> Path:
    if not re.fullmatch(r"[a-z][a-z0-9_]{0,63}", game_id):
        raise ValueError(
            "game id must be a lowercase slug using letters, digits and underscores"
        )
    if game_id in load_games():
        raise ValueError("external game id collides with a competition sample")
    family = family or game_id
    if not re.fullmatch(r"[a-z][a-z0-9_]{0,63}", family):
        raise ValueError("family must be a lowercase game slug")
    if split not in {"train", "validation", "test"}:
        raise ValueError("split must be train, validation or test")
    if not license_name.strip() or not description.strip() or not controls.strip():
        raise ValueError("license, description and controls are required")
    if len(viewport) != 2 or any(
        type(v) is not int or not 64 <= v <= 4096 for v in viewport
    ):
        raise ValueError("viewport dimensions must be integers in [64, 4096]")
    if direction not in {"maximize", "minimize"} or not all(
        math.isfinite(v) for v in (reference, floor)
    ):
        raise ValueError("invalid scoring configuration")
    if (direction == "maximize" and reference <= floor) or (
        direction == "minimize" and reference <= 0
    ):
        raise ValueError("reference must exceed floor (maximize), or zero (minimize)")
    source, reader_file = source.resolve(), reader_file.resolve()
    if not source.is_dir():
        raise ValueError("source must be an extracted local web game directory")
    _relative(source, entry)
    files = _files(source)
    digest = content_id(files)
    store.mkdir(parents=True, exist_ok=True)
    target = store / game_id
    if target.exists():
        raise FileExistsError(
            f"game already registered: {game_id}; use a new version id"
        )
    for existing in store.glob("*/game.json"):
        meta = json.loads(existing.read_text(encoding="utf-8"))
        if meta["content_id"] == digest and meta["split"] != split:
            raise ValueError("identical game content cannot appear in different splits")
        if meta.get("family", meta["id"]) == family and meta["split"] != split:
            raise ValueError(
                "versions of one game family cannot appear in different splits"
            )
    script = reader_file.read_text(encoding="utf-8")
    if not script.strip():
        raise ValueError("score reader JavaScript is empty")
    with tempfile.TemporaryDirectory(dir=store) as temporary:
        staged = Path(temporary) / game_id
        staged.mkdir()
        shutil.copytree(source, staged / "assets")
        (staged / "reader.js").write_text(script, encoding="utf-8")
        meta = {
            "schema_version": 1,
            "id": game_id,
            "entry": entry.replace("\\", "/"),
            "description": description,
            "controls": controls,
            "viewport": list(viewport),
            "minutes": 10,
            "reference": reference,
            "direction": direction,
            "floor": floor,
            "split": split,
            "family": family,
            "license": license_name,
            "source_url": source_url,
            "content_id": digest,
            "assets_sha256": files,
            "reader_sha256": hashlib.sha256(script.encode()).hexdigest(),
        }
        (staged / "game.json").write_text(
            json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        staged.rename(target)
    return target


def fetch_zip(
    url: str, destination: Path, sha256: str, *, max_bytes=256 * 1024 * 1024
) -> Path:
    """Explicit URL import; verify archive before bounded, traversal-free extraction."""
    if not url.startswith("https://") or not re.fullmatch(r"[0-9a-fA-F]{64}", sha256):
        raise ValueError("an HTTPS archive URL and its SHA-256 are required")
    if destination.exists():
        raise FileExistsError(destination)
    with tempfile.TemporaryDirectory() as temp:
        archive = Path(temp) / "game.zip"
        total = 0
        digest = hashlib.sha256()
        with urlopen(url, timeout=30) as response, archive.open("wb") as out:
            while block := response.read(1024 * 1024):
                total += len(block)
                if total > max_bytes:
                    raise ValueError("game archive exceeds download limit")
                digest.update(block)
                out.write(block)
        if digest.hexdigest() != sha256.lower():
            raise ValueError("game archive SHA-256 mismatch")
        extracted = Path(temp) / "extracted"
        extracted.mkdir()
        with zipfile.ZipFile(archive) as bundle:
            if sum(item.file_size for item in bundle.infolist()) > max_bytes * 4:
                raise ValueError("game archive exceeds extraction limit")
            for item in bundle.infolist():
                path = (extracted / item.filename).resolve()
                mode = (item.external_attr >> 16) & 0o170000
                if not path.is_relative_to(extracted) or mode == 0o120000:
                    raise ValueError("unsafe archive member")
            bundle.extractall(extracted)
        shutil.copytree(extracted, destination)
    return destination


def get_game(game_id: str, store: Path = DEFAULT_STORE) -> GameDefinition:
    samples = load_games()
    if game_id in samples:
        original = samples[game_id]
        spec = LocalSpec(**asdict(original), asset_root=HARNESS / "assets")
        parent = Path(original.entry).parent.as_posix() + "/"
        pins = {}
        for line in (
            (HARNESS / "assets.sha256").read_text(encoding="utf-8").splitlines()
        ):
            digest, relative = line.split("  ", 1)
            if relative.startswith(parent):
                pins[relative] = digest
        reader = replace(READERS[game_id], pins=tuple(pins.items()))
        return GameDefinition(
            spec,
            reader,
            "",
            {
                "source": "kaggle_sample",
                "id": game_id,
                "content_id": content_id(pins),
                "score_reader": "independent-local-v1",
            },
            "sample",
        )
    if not re.fullmatch(r"[a-z][a-z0-9_]{0,63}", game_id):
        raise ValueError("invalid game id")
    root = store / game_id
    meta = json.loads((root / "game.json").read_text(encoding="utf-8"))
    actual = _files(root / "assets")
    if actual != meta["assets_sha256"] or content_id(actual) != meta["content_id"]:
        raise ValueError("imported game assets changed; register a new version")
    script = (root / "reader.js").read_text(encoding="utf-8")
    if hashlib.sha256(script.encode()).hexdigest() != meta["reader_sha256"]:
        raise ValueError("imported score reader changed; register a new version")
    _relative(root / "assets", meta["entry"])
    spec = LocalSpec(
        id=game_id,
        title=game_id,
        genre="external",
        description=meta["description"],
        controls=meta["controls"],
        entry=meta["entry"],
        viewport=tuple(meta["viewport"]),
        minutes=meta["minutes"],
        published=False,
        asset_root=root / "assets",
        scoring={
            "reference": meta["reference"],
            "direction": meta["direction"],
            "floor": meta["floor"],
        },
    )
    # A reader with pins turns on per-frame observation; custom reader is initialized in the page.
    reader = Reader(game_id, (), pins=tuple(actual.items()))
    return GameDefinition(spec, reader, reader_js(script), meta, meta["split"])


def list_games(store: Path = DEFAULT_STORE) -> list[dict]:
    rows = [
        {"id": key, "split": "sample", "viewport": list(value.viewport)}
        for key, value in load_games().items()
    ]
    for path in sorted(store.glob("*/game.json")):
        value = json.loads(path.read_text(encoding="utf-8"))
        rows.append(
            {
                k: value[k]
                for k in (
                    "id",
                    "split",
                    "viewport",
                    "content_id",
                    "source_url",
                    "license",
                )
            }
        )
    return rows
