"""Pinned local imports for the general game curriculum; never downloads assets."""

from __future__ import annotations

import hashlib
import json
import tempfile
import zipfile
from pathlib import Path

from . import ROOT
from .register_graph_games import prepare as prepare_2048
from .registry import DEFAULT_STORE, get_game, import_game

SOURCE = "NnopponS/100-games"
COMMIT = "96857ba2d7d3fde6a3cc51e5e34ec808bb920165"
ARCHIVE_SHA = "7c32a2a5cdf6b958a417d5d286cbf3ad18832ea53f1f210e527c10ad015e1dd4"
# State readers are training-only. Neither details nor rewards enter student observations.
GAMES = {
    "general_pong_v1": {
        "slug": "04-pong",
        "ability": "continuous",
        "reference": 7,
        "description": "Win a Pong match against the right paddle. Track the moving ball and defend the left side.",
        "controls": "Enter starts or restarts after a match. Hold ArrowUp/ArrowDown or W/S to move; release to stop. Moving the pointer over the court also positions your paddle.",
        "state": "running?'playing':(score.you+score.ai>0?'terminal':'menu')",
        "value": "score.you",
        "details": "{opponent:score.ai,won:over&&score.you>score.ai}",
    },
    "general_breakout_v1": {
        "slug": "03-breakout",
        "ability": "continuous",
        "reference": 1000,
        "description": "Break bricks with the ball while keeping it above the bottom paddle.",
        "controls": "Space starts the game; Space again launches each served ball. Hold Left/Right or move the pointer over the court to position the paddle. Release movement keys to stop. Avoid P which pauses.",
        "state": "state==='menu'?'menu':(state==='over'?'terminal':'playing')",
        "value": "score",
        "details": "{lives,level,phase:state}",
    },
    "general_invaders_v1": {
        "slug": "12-space-invaders",
        "ability": "combat",
        "reference": 1000,
        "description": "Destroy invaders while dodging their shots. Clear successive waves.",
        "controls": "Enter starts. Hold Space to fire and ArrowLeft/ArrowRight to move; movement and firing can be held together. Release keys to stop. Enter restarts after game over.",
        "state": "playing?'playing':(lives<=0?'terminal':'menu')",
        "value": "score",
        "details": "{lives,wave}",
    },
    "general_gravity_v1": {
        "slug": "67-gravity-flip",
        "ability": "timing",
        "reference": 500,
        "description": "Run between floor and ceiling, flipping gravity to avoid obstacles. Distance advances automatically while alive.",
        "controls": "Tap Space to start and tap Space again to flip gravity. Release between taps; held-key repeats do not flip. R restarts. Time flips before obstacles.",
        "state": "state==='title'?'menu':(state==='dead'?'terminal':'playing')",
        "value": "Math.floor(distance)",
        "details": "{phase:state}",
    },
    "general_maze_v1": {
        "slug": "25-maze-runner",
        "ability": "planning",
        "reference": 1,
        "description": "Navigate the visible maze from the red player to the green exit. Gold keys, when present, must be collected before the exit opens.",
        "controls": "Tap ArrowUp/Right/Down/Left or WASD for a cell step. Walls block movement. Use the on-screen New Maze button only to begin a new run; resetting does not earn progress.",
        "state": "won?'terminal':'playing'",
        "value": "won?1:0",
        "details": "{moves,key_remaining:!!arcadeKey,won}",
    },
    "general_memory_v1": {
        "slug": "06-memory-match",
        "ability": "memory",
        "reference": 8,
        "description": "Reveal cards and remember their locations. Match all eight pairs.",
        "controls": "Click a face-down card, then another. Remember visible icons and wait for mismatches to flip back before another pair. Matched cards stay visible. Restart is on screen.",
        "state": "matchedPairs===8?'terminal':'playing'",
        "value": "matchedPairs",
        "details": "{pairs:matchedPairs,moves,won:matchedPairs===8}",
    },
    "general_target_v1": {
        "slug": "45-target-shooter",
        "ability": "pointing",
        "reference": 2000,
        "description": "Click moving circular targets before they disappear. Smaller targets are worth more; avoid empty clicks.",
        "controls": "Enter or the Start button begins a 30-second round. Click visible moving targets at their current coordinates. A held button does not repeatedly hit new targets.",
        "state": "running?'playing':(!endOverlay.classList.contains('hidden')?'terminal':'menu')",
        "value": "Number(score||0)",
        "details": "{hits:Number(hits||0),misses:Number(misses||0)}",
    },
    "general_dive_v1": {
        "slug": "92-treasure-dive",
        "ability": "resources",
        "reference": 250,
        "description": "Collect underwater treasure and return to the surface to bank it. Manage oxygen and avoid enemies. Unbanked treasure is not score.",
        "controls": "Enter starts. Hold arrows/WASD to swim, including diagonally, and release to stop. Surface to refill oxygen and bank treasure. Q drops part of the bag for an escape boost.",
        "state": "state==='idle'?'menu':(state==='play'?'playing':'terminal')",
        "value": "score",
        "details": "{bag,oxygen:o2,phase:state}",
    },
    "general_tower_v2": {
        "slug": "71-tower-defense",
        "ability": "resources",
        "reference": 2000,
        "description": "Buy, place and upgrade towers along the enemy route. Defend lives through waves; spending gold or starting a wave is not success.",
        "controls": "Click Start. Press 1/2/3 to select arrow/cannon/frost tower, then click an empty buildable cell. N starts the next wave. Select a tower and U upgrades it. Escape cancels placement. Do not pause or change simulation speed.",
        "state": "!started?'menu':(['over','win'].includes(G.mode)?'terminal':'playing')",
        "value": "G.score",
        "details": "{gold:G.gold,lives:G.lives,wave:G.wave,won:G.mode==='win',towers:G.towers.length,phase:G.mode,kill_points:(()=>{const n=Math.max(0,G.wave-(['wave','over'].includes(G.mode)?1:0));return Math.max(0,G.score-25*n*(n+1));})()}",
    },
    "general_mines_v1": {
        "slug": "08-minesweeper",
        "ability": "strategy",
        "reference": 1,
        "description": "Reveal safe cells using visible adjacent-mine counts. Mark suspected mines and clear the field.",
        "controls": "Left-click reveals a cell; the first reveal is safe. Right-click flags a cell. Read visible numbers to infer safe moves. The face button restarts. Flags alone do not earn progress.",
        "state": "gameOver?'terminal':'playing'",
        "value": "grid.flat().filter(c=>c.open&&!c.mine).length/(R*C-M)",
        "details": "{opened,won:gameOver&&opened===R*C-M}",
    },
    "general_laser_v1": {
        "slug": "95-laser-reflect",
        "ability": "planning",
        "reference": 6,
        "description": "Rotate visible mirrors to route a laser from its emitter to each crystal. Solve six chambers.",
        "controls": "Click Start, then click mirror cells to toggle slash direction. Wait for the next chamber after charging its crystal. Reset undoes progress; do not use Optical hint.",
        "state": "!playing?'menu':(solved===6?'terminal':'playing')",
        "value": "solved",
        "details": "{moves,level:lvlIdx+1,won:solved===6}",
    },
}
READER = "return typeof window.__ggaGeneralRead==='function'?window.__ggaGeneralRead():{state:'loading',value:0};"


def _extract(bundle, source, prefixes):
    for item in bundle.infolist():
        parts = Path(item.filename).parts[1:]
        if not parts or parts[0] not in prefixes:
            continue
        dest = (source / Path(*parts)).resolve()
        if (
            not dest.is_relative_to(source.resolve())
            or (item.external_attr >> 16) & 0o170000 == 0o120000
        ):
            raise ValueError("unsafe local archive member")
        if item.file_size > 16 * 1024**2:
            raise ValueError("unexpected large member")
        if not item.is_dir():
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(bundle.read(item))


def prepare(store=DEFAULT_STORE):
    store = Path(store)
    archive = ROOT / "data/raw/github/NnopponS__100-games" / (COMMIT + ".zip")
    with archive.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != ARCHIVE_SHA:
            raise ValueError("collected archive changed")
    result = {}
    with zipfile.ZipFile(archive) as bundle:
        for game_id, spec in GAMES.items():
            entry = spec["slug"] + "/index.html"
            if (store / game_id / "game.json").exists():
                game = get_game(game_id, store)
                proof = json.loads((store / game_id / "import-proof.json").read_text())
                if (
                    proof["archive_sha256"] != ARCHIVE_SHA
                    or game.split != "train"
                    or proof["adapter_schema"] != 1
                ):
                    raise ValueError("existing general game import differs")
                result[game_id] = str(store / game_id)
                continue
            with tempfile.TemporaryDirectory(dir=ROOT / ".tools") as td:
                tmp = Path(td)
                assets = tmp / "assets"
                assets.mkdir()
                _extract(bundle, assets, {spec["slug"], "assets"})
                html = assets / entry
                original = html.read_text()
                marker = "window.__arcadeMissionSource ="
                if original.count(marker) != 1:
                    raise ValueError("pinned reader hook boundary differs")
                hook = (
                    "window.__ggaGeneralRead=()=>({state:("
                    + spec["state"]
                    + "),value:("
                    + spec["value"]
                    + "),details:("
                    + spec["details"]
                    + ")});\n  "
                )
                html.write_text(original.replace(marker, hook + marker, 1))
                # Disable optional hint/mission/portal UI in these training-only copies.
                # Keep native game input, physics and reward unchanged.
                copied = html.read_text()
                copied = __import__("re").sub(
                    r'<script src="../assets/(?:aaa-arcade|features|missions)\.js[^"]*" defer></script>',
                    "",
                    copied,
                )
                html.write_text(copied)
                reader = tmp / "reader.js"
                reader.write_text(READER)
                path = import_game(
                    assets,
                    game_id=game_id,
                    entry=entry,
                    reader_file=reader,
                    description=spec["description"],
                    controls=spec["controls"],
                    license_name="MIT",
                    source_url=f"https://github.com/{SOURCE}/tree/{COMMIT}",
                    viewport=(800, 900),
                    reference=spec["reference"],
                    split="train",
                    family="arcade100_"
                    + spec["slug"].split("-", 1)[1].replace("-", "_"),
                    store=store,
                )
                proof = {
                    "adapter_schema": 1,
                    "archive": str(archive.relative_to(ROOT)),
                    "archive_sha256": ARCHIVE_SHA,
                    "commit": COMMIT,
                    "source_entry_sha256": hashlib.sha256(
                        original.encode()
                    ).hexdigest(),
                    "ability": spec["ability"],
                    "reader": "private native-state export; never in policy observation",
                    "copy_changes": [
                        "training-only reader export",
                        "omit optional portal/hint/mission scripts",
                    ],
                }
                (path / "import-proof.json").write_text(json.dumps(proof, indent=2))
                result[game_id] = str(path)
    result["external_2048_v2"] = str(prepare_2048(store))
    return result
