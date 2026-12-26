"""Fetch a small explicit, revision- and SHA-pinned allowlist of game files.

No archive-wide downloads, audio, dependencies, model weights or bulk datasets.
An existing mismatched file is retained and fails verification, never overwritten.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def prepare(source_root, store, lock):
    import training  # noqa: F401 -- Registers the official protocol import path.
    from training.registry import import_game, get_game
    cfg = json.loads(lock.read_text(encoding="utf-8"))
    downloaded = 0
    rows = []
    for spec in cfg["sources"]:
        upstream = source_root / spec["repo"].split("/")[-1] / "upstream"
        for name, expected in spec["files_sha256"].items():
            path = (upstream / name).resolve()
            if not path.is_relative_to(upstream.resolve()) or path.suffix.lower() in {".mp3", ".ogg", ".wav", ".flac", ".m4a"}:
                raise ValueError("disallowed source file")
            if not path.exists():
                url = f"https://raw.githubusercontent.com/{spec['repo']}/{spec['commit']}/{name}"
                req = urllib.request.Request(url, headers={"User-Agent": "GGA-diversity-collector"})
                with urllib.request.urlopen(req, timeout=30) as response:
                    raw = response.read(2*1024*1024+1)
                if len(raw) > 2*1024*1024 or hashlib.sha256(raw).hexdigest() != expected:
                    raise ValueError("source size/SHA differs: " + name)
                path.parent.mkdir(parents=True, exist_ok=True)
                temp = path.with_suffix(path.suffix + ".partial")
                temp.write_bytes(raw); temp.replace(path)
                downloaded += len(raw)
            if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise ValueError("cached source changed: " + str(path))
        target = store / spec["game_id"]
        if target.exists():
            game = get_game(spec["game_id"], store)
            if game.provenance["source_url"] != f"https://github.com/{spec['repo']}/tree/{spec['commit']}":
                raise ValueError("registered source differs")
            proof = json.loads((target/"import-proof.json").read_text(encoding="utf-8"))
            if proof["spec"] != spec:
                raise ValueError("registered adapter differs; use a new version ID")
        else:
            with tempfile.TemporaryDirectory(dir=ROOT / ".tools") as td:
                temp = Path(td)
                assets = temp / "assets"
                for name in spec["files_sha256"]:
                    dest = assets/name; dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(upstream/name, dest)
                html = assets/spec["entry"]
                text = html.read_text(encoding="utf-8")
                # Tracks whether play() actually ran; never awards points for starting.
                anchor = "function play() { hide('start'); reset();          playing = true;  }"
                if text.count(anchor) != 1:
                    raise ValueError("independent Tetris hook boundary changed")
                text = text.replace(anchor, anchor.replace("playing = true;", "playing = true; globalThis.__ggaJgStarted=true;"))
                html.write_text(text, encoding="utf-8")
                reader = temp/"reader.js"; reader.write_text(spec["reader"], encoding="utf-8")
                import_game(assets, game_id=spec["game_id"], entry=spec["entry"], reader_file=reader,
                            description=spec["description"], controls=spec["controls"], license_name=spec["license"],
                            source_url=f"https://github.com/{spec['repo']}/tree/{spec['commit']}",
                            viewport=(800,900), reference=spec["reference"], split="train",
                            family="jg_tetris", store=store)
                (target/"import-proof.json").write_text(json.dumps({"spec":spec,"changes":["startup phase flag only"],
                    "upstream_unchanged":True,"private_reader_never_in_actor_prompt":True}, indent=2)+"\n", encoding="utf-8")
        rows.append({"id":spec["game_id"],"ability":spec["ability"],"source":spec["repo"],
                     "family":"jg_tetris", "path":target.relative_to(ROOT).as_posix()})
    manifest = {"schema":"gga-diversity-independent-v1","games":rows,"downloaded_bytes":downloaded,
                "excluded_sources":cfg["excluded_sources"],"demonstration_rows":0}
    (store.parent/"independent-curriculum.json").write_text(json.dumps(manifest,indent=2)+"\n", encoding="utf-8")
    return manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-root",type=Path,default=ROOT/"external_games/independent-v1")
    p.add_argument("--store",type=Path,default=ROOT/"external_games/diversity-v1/games")
    p.add_argument("--lock",type=Path,default=ROOT/"config/diversity_sources.lock.json")
    args=p.parse_args(); print(json.dumps(prepare(args.source_root.resolve(),args.store.resolve(),args.lock.resolve())))


if __name__ == "__main__": main()
