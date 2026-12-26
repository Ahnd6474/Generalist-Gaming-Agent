"""Bounded, offline curriculum expansion from an already pinned small archive.

This never launches the legacy bulk collector or changes the production runtime.
Native readers are quality-control metadata, never actor-visible observations.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def prepare(archive, store, config):
    import training  # noqa: F401 -- Registers the official protocol import path.
    from training.general_games import _extract, READER
    from training.registry import import_game, get_game

    cfg = json.loads(config.read_text(encoding="utf-8"))
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    if digest != cfg["archive_sha256"]:
        raise ValueError("pinned archive SHA256 mismatch")
    store.mkdir(parents=True, exist_ok=True)
    rows = []
    with zipfile.ZipFile(archive) as bundle:
        license_members = [n for n in bundle.namelist()
                           if len(Path(n).parts) == 2 and Path(n).name.lower() == "license"]
        if len(license_members) != 1:
            raise ValueError("unique upstream license required")
        license_bytes = bundle.read(license_members[0])
        for spec in cfg["games"]:
            game_id = "diverse_" + spec["slug"].split("-", 1)[1].replace("-", "_") + "_v" + str(spec.get("version", 1))
            path = store / game_id
            if path.exists():
                game = get_game(game_id, store)
                proof = json.loads((path / "import-proof.json").read_text(encoding="utf-8"))
                if proof["archive_sha256"] != digest or proof["spec"] != spec or game.split != "train":
                    raise ValueError("existing import differs: " + game_id)
            else:
                with tempfile.TemporaryDirectory(dir=ROOT / ".tools") as td:
                    tmp = Path(td)
                    assets = tmp / "assets"
                    assets.mkdir()
                    _extract(bundle, assets, {spec["slug"], "assets"})
                    entry = spec["slug"] + "/index.html"
                    html = assets / entry
                    original = html.read_text(encoding="utf-8")
                    marker = "window.__arcadeMissionSource ="
                    if original.count(marker) != 1:
                        raise ValueError("native hook boundary changed")
                    hook = ("window.__ggaGeneralRead=()=>({state:(" + spec["state"]
                            + "),value:(" + spec["value"] + "),details:(" + spec["details"] + ")});\n")
                    patched = original.replace(marker, hook + marker, 1)
                    patched = re.sub(
                        r'<script src="../assets/(?:aaa-arcade|features|missions)\.js[^"]*" defer></script>',
                        "", patched)
                    if spec.get('offline_only'):
                        patched=re.sub(r'<script\b[^>]*src=[\'"](?:https?:)?//[^>]*>\s*</script>','',patched,flags=re.I)
                        patched=re.sub(r'<link\b[^>]*href=[\'"](?:https?:)?//[^>]*>','',patched,flags=re.I)
                        csp='<meta http-equiv="Content-Security-Policy" content="default-src \'self\' data: blob:; script-src \'self\' \'unsafe-inline\' \'unsafe-eval\'; style-src \'self\' \'unsafe-inline\'; connect-src \'self\'">'
                        patched=patched.replace('<head>','<head>'+csp)
                    html.write_text(patched, encoding="utf-8")
                    (assets / "LICENSE").write_bytes(license_bytes)
                    reader = tmp / "reader.js"
                    reader.write_text(READER, encoding="utf-8")
                    import_game(assets, game_id=game_id, entry=entry, reader_file=reader,
                                description=spec["description"], controls=spec["controls"],
                                license_name="MIT", source_url=f"https://github.com/{cfg['source']}/tree/{cfg['commit']}",
                                viewport=tuple(spec.get("viewport", (800, 900))), reference=spec["reference"], split="train",
                                family="arcade100_" + spec["slug"].split("-", 1)[1].replace("-", "_"), store=store)
                    proof = {"archive_sha256": digest, "commit": cfg["commit"], "spec": spec,
                             "source_entry_sha256": hashlib.sha256(original.encode()).hexdigest(),
                             "changes": ["private reader export", "omit optional portal/hint/mission scripts"],
                             "demonstration_rows": 0, "browser_verified": False}
                    (path / "import-proof.json").write_text(json.dumps(proof, indent=2) + "\n", encoding="utf-8")
            rows.append({"id": game_id, "ability": spec["ability"], "path": path.relative_to(ROOT).as_posix(),
                         "source": cfg["source"], "family": "arcade100_" + spec["slug"].split("-", 1)[1].replace("-", "_")})
    manifest = {"schema": cfg["schema"], "archive_sha256": digest, "games": rows,
                "limitations": cfg["limitations"], "assets_are_demonstrations": False,
                "production_runtime_changed": False}
    (store.parent / "curriculum.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, default=ROOT / ".tools/game-pipeline-v1/arcade.zip")
    p.add_argument("--store", type=Path, default=ROOT / "external_games/diversity-v1/games")
    p.add_argument("--config", type=Path, default=ROOT / "config/diversity_games.json")
    args = p.parse_args()
    result = prepare(args.archive.resolve(), args.store.resolve(), args.config.resolve())
    print(json.dumps({"registered_games": len(result["games"]), "store": str(args.store),
                      "downloaded_bytes": 0, "demonstration_rows": 0}))


if __name__ == "__main__":
    main()
