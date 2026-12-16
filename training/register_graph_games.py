"""Import a pinned, already collected 2048 bundle as a train-only environment."""

import hashlib
import json
import tempfile
import zipfile
from pathlib import Path

from . import ROOT
from .registry import get_game, import_game

SOURCE = "gabrielecirulli/2048"
COMMIT = "478b6ec346e3787f589e4af751378d06ded4cbbc"
GAME_ID = "external_2048_v2"
READER = """
const el=document.querySelector('.score-container');
if(!el||!document.querySelector('.tile-container>.tile'))return {state:'loading',value:0};
const value=Number((el.childNodes[0]||{}).textContent||0);
const terminal=!!document.querySelector('.game-message.game-over,.game-message.game-won');
return {state:terminal?'terminal':'playing',value};
"""


def prepare(store=None):
    from .registry import DEFAULT_STORE

    store = Path(store or DEFAULT_STORE)
    if (store / GAME_ID / "game.json").exists():
        game = get_game(GAME_ID, store)
        if (
            game.split != "train"
            or game.provenance.get("source_url")
            != f"https://github.com/{SOURCE}/tree/{COMMIT}"
        ):
            raise ValueError("existing game registration differs")
        return store / GAME_ID
    archive = ROOT / "data/raw/github/gabrielecirulli__2048" / (COMMIT + ".zip")
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    with tempfile.TemporaryDirectory(dir=ROOT / ".tools") as tmp:
        tmp = Path(tmp)
        assets = tmp / "assets"
        assets.mkdir()
        with zipfile.ZipFile(archive) as bundle:
            members = bundle.infolist()
            if sum(m.file_size for m in members) > 64 * 1024**2:
                raise ValueError("archive size exceeds bound")
            for item in members:
                parts = Path(item.filename).parts[1:]
                if not parts:
                    continue
                dest = (assets / Path(*parts)).resolve()
                if (
                    not dest.is_relative_to(assets.resolve())
                    or (item.external_attr >> 16) & 0o170000 == 0o120000
                ):
                    raise ValueError("unsafe archive member")
                if item.is_dir():
                    dest.mkdir(parents=True, exist_ok=True)
                else:
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.write_bytes(bundle.read(item))
        if "MIT License" not in (assets / "LICENSE.txt").read_text():
            raise ValueError("unexpected license")
        reader = tmp / "reader.js"
        reader.write_text(READER)
        target = import_game(
            assets,
            game_id=GAME_ID,
            entry="index.html",
            reader_file=reader,
            description="Combine equal numbered tiles on a 4 by 4 board. Maximize the visible score.",
            controls="ArrowUp, ArrowRight, ArrowDown, ArrowLeft: slide tiles one move. Equal tiles merge once per move. The board starts immediately.",
            license_name="MIT",
            source_url=f"https://github.com/{SOURCE}/tree/{COMMIT}",
            viewport=(640, 800),
            reference=2048,
            split="train",
            family="cirulli_2048",
            store=store,
        )
        proof = {
            "archive": str(archive.relative_to(ROOT)),
            "sha256": digest,
            "commit": COMMIT,
            "source_split": "train",
            "teacher": "visible DOM only, never exposed in student prompts",
        }
        (target / "import-proof.json").write_text(json.dumps(proof, indent=2))
        return target


if __name__ == "__main__":
    print(prepare())
