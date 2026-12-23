"""Serve-time private hooks; disk assets and actor observations stay unchanged."""

import asyncio
from dataclasses import replace

from gga.browser import READ_TIMEOUT_S
from gga.state import Hook
from gga.state import validate as validate_reading

from training.env import TrainingBrowser

INPUT_GUARD = """
;(()=>{
 const state={reading:null,accepted:0,blocked:0};
 globalThis.__ggaDeltaInputGuard=state;
 const guard=e=>{
   let r=state.reading;
   if(!r){try{r=globalThis.__ggaGroundTruthRead?.();}catch{}}
   if(r?.state==='terminal'){
     state.reading ||= r;state.blocked++;
     e.preventDefault();e.stopImmediatePropagation();
   }else{state.accepted++;}
 };
 for(const type of ['keydown','pointerdown','mousedown','click','touchstart'])
   window.addEventListener(type,guard,{capture:true,passive:false});
})();
"""

GUARDED_READ = """()=>{
 const s=globalThis.__ggaDeltaInputGuard;
 const raw=globalThis.__ggaGroundTruthRead?.();
 if(s&&raw?.state==='terminal')s.reading ||= raw;
 const r=s?.reading||raw;
 return r?{...r,details:{...r.details,
   __delta_input_accepted:s?.accepted||0,
   __delta_input_blocked:s?.blocked||0}}:r;
}"""


class DeltaTrainingBrowser(TrainingBrowser):
    """Latch native terminal at observation/input, without wrapping the observer."""

    async def read(self):
        try:
            raw = await asyncio.wait_for(
                self._page.evaluate(GUARDED_READ), READ_TIMEOUT_S
            )
        except Exception as exc:  # noqa: BLE001 -- same fail-closed contract as the harness
            raw = {"state": "unavailable", "reason": f"delta reader failed: {exc!r}"}
        return validate_reading(raw)


def instrument_delta(game):
    game_id = game.spec.id
    if game_id not in {"general_maze_v1", "general_tower_v2"}:
        return replace(game, init_script=game.init_script + INPUT_GUARD)
    entry = game.spec.entry
    digest = game.provenance["assets_sha256"][entry]
    body = (
        "({grid:grid.map(r=>r.slice()),player:[player.x,player.y],exit:exit.slice(),key:arcadeKey?arcadeKey.slice():null,wall_collisions:globalThis.__ggaMazeWallCollisions||0})"
        if game_id == "general_maze_v1"
        else "({paused:!!G.paused})"
    )
    # Wrap the native source, NOT __ggaGroundTruthRead: its getter is the
    # observer, so wrapping that accessor recursively calls the observer itself.
    anchor = "window.__arcadeMissionSource ="
    wrapper = (
        "const __ggaDeltaBase=window.__ggaGeneralRead;"
        "window.__ggaGeneralRead=()=>{const r=__ggaDeltaBase();"
        "return {...r,details:{...r.details,private_delta:" + body + "}};};\n"
    )
    replacements = [(anchor, wrapper + anchor)]
    if game_id == "general_maze_v1":
        collision = "if (grid[player.y][player.x] & wallBit) {"
        replacements.append(
            (
                collision,
                collision
                + "globalThis.__ggaMazeWallCollisions=(globalThis.__ggaMazeWallCollisions||0)+1;",
            )
        )
    hook = Hook(
        entry,
        digest,
        replace=tuple(replacements),
    )
    return replace(
        game,
        reader=replace(game.reader, hooks=(*game.reader.hooks, hook)),
        init_script=game.init_script + INPUT_GUARD,
    )
