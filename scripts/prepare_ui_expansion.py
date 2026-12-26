"""Prepare pinned silent Diegeist/Phaser and a fully visible Painter v3.

Only local verified sources are read. Original imports and old coordinate labels
remain intact. Native read-only outcome exports never enter actor observations.
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
STORE = ROOT / "external_games/ui-expansion-v1/games"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_source(name):
    root = ROOT / "external_games/candidate-review-v1" / name
    proof = json.loads((root / "source-manifest.json").read_text(encoding="utf-8"))
    for name, digest in proof["files_sha256"].items():
        if sha(root / "upstream" / name) != digest:
            raise ValueError("candidate source changed: " + name)
    return root / "upstream", proof


def diegeist(source, dest):
    order = re.search(r"const SOURCE_ORDER = \[([\s\S]*?)\];", (source / "build.js").read_text()).group(1)
    names = re.findall(r"'([^']+\.js)'", order)
    calls = set()
    for name in names:
        if name == "audio.js":
            continue
        calls.update(re.findall(r"(?:this|game)\.audio\.([A-Za-z]+)\s*\(", (source / "src" / name).read_text(encoding="utf-8")))
    stub = 'const BIOME_KEYS=["dungeon","forest","cave"];\nclass AudioManager {constructor(){this.muted=true;}\n'
    stub += "\n".join(name + "(){}" for name in sorted(calls)) + "\n}\n"
    combined = []
    for name in names:
        code = stub if name == "audio.js" else (source / "src" / name).read_text(encoding="utf-8")
        code = re.sub(r"^\s*import[\s\S]*?;\s*$", "", code, flags=re.M)
        code = re.sub(r"^export\s+(default\s+)?", "", code, flags=re.M)
        combined.append("// --- " + name + " ---\n" + code)
    text = (source / "template.html").read_text(encoding="utf-8").replace("// {{GAME_CODE}}", "\n".join(combined))
    text = re.sub(r'<script>if \(\x27serviceWorker\x27[\s\S]*?</script>', "", text)
    text = re.sub(r'<link rel="manifest"[^>]+>', "", text)
    anchor = "  game.init();"
    assert text.count(anchor) == 1
    native = """
  window.__ggaCandidateRead=()=>{
    const phase=game.state, s=game.runSummary, p=game.player;
    const terminal=['deathSplash','deathSaveChoice','postDeathMenu','victory'].includes(phase);
    return {state:phase==='init'?'loading':(terminal?'terminal':(phase==='playing'?'playing':'menu')),
      value:Number(s?.enemiesKilled||0),details:{phase,kills:Number(s?.enemiesKilled||0),
      floor:game.floorNumber,hp:p?p.hp:null,max_hp:p?p.maxHp:null,turns:game.turnCount,
      won:phase==='victory',run_started:!!p,alive:!!p&&p.hp>0}};
  };
"""
    text = text.replace(anchor, anchor + native)
    (dest / "index.html").write_text(text, encoding="utf-8")
    # Include full corresponding silent source and license for this GPL build.
    shutil.copytree(source, dest / "source")
    (dest / "source/src/audio.js").write_text(stub, encoding="utf-8")
    for name in ["LICENSE", "README.md"]:
        shutil.copyfile(source / name, dest / name)
    return ["silent stub in place of omitted original audio module", "concatenation equivalent to pinned build.js",
            "service worker and manifest omitted", "read-only outcome export; game rules unchanged"]


def phaser(source, dest):
    shutil.copytree(source / "public", dest, dirs_exist_ok=True)
    text = (dest / "main.js").read_text(encoding="utf-8")
    # Pinned webpack dev bundle stores this entry module as an escaped eval
    # string. Alter that exact source boundary, not an engine-wide substring.
    anchor = 'const config = {\\r\\n  type:'
    assert text.count(anchor) == 1
    text = text.replace(anchor, 'const config = {\\r\\n  seed: [String(window.__ggaSeed || 0)],\\r\\n  type:')
    anchor = 'const game = new (phaser__WEBPACK_IMPORTED_MODULE_0___default().Game)(config);'
    assert text.count(anchor) == 1
    reader = """
window.__ggaCandidateRead=()=>{
 const s=game.scene.getScene('game-scene');
 if(!s||!s.player||!s.scoreLabel)return {state:'loading',value:0};
 const score=Number(s.scoreLabel.score);
 return {state:s.isGameOver?'terminal':'playing',value:score,
 details:{stars_collected:score/50,remaining:s.starsLength,alive:!s.isGameOver,game_over:!!s.isGameOver}};
};
"""
    escaped = json.dumps(reader)[1:-1]
    text = text.replace(anchor, anchor + escaped)
    (dest / "main.js").write_text(text, encoding="utf-8")
    for name in ["LICENSE.txt", "README.md"]:
        shutil.copyfile(source / name, dest / name)
    # Keep corresponding source and explicit attribution declaration.
    shutil.copytree(source / "src", dest / "source")
    (dest / "ATTRIBUTION.txt").write_text(
        "Game source: butadpj/platformer-game-PhaserJS (LICENSE.txt: MIT).\n"
        "Graphical assets: CC-BY-3.0 per pinned upstream README; retain this attribution and README.\n"
        "Phaser engine bundled upstream under MIT; notices preserved in main.js.\n"
        "Upstream package metadata says ISC, whereas LICENSE.txt/README say MIT; discrepancy retained in import proof.\n",
        encoding="utf-8")
    return ["Phaser RNG seed pinned before game boot", "read-only native score/terminal export", "original renderer and physics unchanged"]


def prepare(store=STORE):
    import training  # noqa: F401 -- Registers the official protocol import path.
    from training.registry import get_game, import_game
    from scripts.prepare_diverse_games import prepare as prepare_arcade

    store.mkdir(parents=True, exist_ok=True)
    rows = []
    cases = [
        ("diegeist", "independent_diegeist_v1", diegeist, "GPL-3.0",
         "Explore the dungeon and defeat enemies while staying alive. Kill count measures progress; starting runs or opening menus earns no points.",
         "Choose a class and click Start Run. In town, enter the visible shelter then choose Start Run. Arrows move; WASD attacks in a direction (not movement). Q/E/R/F use skills. I opens inventory, G picks up, Enter confirms, Escape closes. Read visible prompts. Defeat enemies, avoid dying.", 5),
        ("platformer-game-PhaserJS", "independent_phaser_platformer_v1", phaser, "MIT source; CC-BY-3.0 graphical assets",
         "Collect stars while jumping between platforms and avoiding bombs. Each collected star earns 50 points. Survive while collecting; moving or jumping alone does not score.",
         "Hold ArrowLeft/ArrowRight to run. Hold Space while on a platform to jump; release Space for gravity and a controlled landing. The camera follows. Avoid bombs. Space restarts after GAME OVER; do not reset a live run.", 1000),
    ]
    for name, gid, build, license_name, description, controls, reference in cases:
        source, proof = verify_source(name)
        if not (store / gid).exists():
            with tempfile.TemporaryDirectory(dir=ROOT / ".tools") as temp:
                temp = Path(temp); assets = temp / "assets"; assets.mkdir()
                changes = build(source, assets)
                reader = temp / "reader.js"
                reader.write_text("return typeof window.__ggaCandidateRead==='function'?window.__ggaCandidateRead():{state:'loading',value:0};", encoding="utf-8")
                import_game(assets, game_id=gid, entry="index.html", reader_file=reader,
                            description=description, controls=controls, license_name=license_name,
                            source_url="https://github.com/" + proof["repo"] + "/tree/" + proof["commit"],
                            viewport=(960, 720), reference=reference, family=gid.removesuffix("_v1"), store=store)
                (store / gid / "import-proof.json").write_text(json.dumps({"upstream": proof, "changes": changes,
                    "build_source_sha256": sha(Path(__file__)), "native_values_not_in_actor_prompt": True}, indent=2), encoding="utf-8")
        game = get_game(gid, store)
        rows.append({"id": gid, "source": proof["repo"], "commit": proof["commit"], "viewport": list(game.spec.viewport)})

    original = json.loads((ROOT / "config/genre_expansion_games.json").read_text())
    painter = next(g for g in original["games"] if g["slug"] == "68-pixel-painter")
    painter.update(version=3, viewport=[1280, 720])
    cfg = {**original, "games": [painter]}
    config = store.parent / "painter-config.json"
    config.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    result = prepare_arcade(ROOT / ".tools/game-pipeline-v1/arcade.zip", store, config)
    rows.extend(result["games"])
    catalog = {"schema": "gga-ui-expansion-v1", "games": rows,
               "replaces": {"diverse_pixel_painter_v2": "diverse_pixel_painter_v3"},
               "training_started": False}
    (store.parent / "curriculum.json").write_text(json.dumps(catalog, indent=2) + "\n", encoding="utf-8")
    return catalog


if __name__ == "__main__":
    print(json.dumps(prepare(), ensure_ascii=False))
