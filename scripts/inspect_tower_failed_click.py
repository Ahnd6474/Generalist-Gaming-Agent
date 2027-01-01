"""Read-only geometry diagnostic for a recorded failed Tower coordinate."""
import json
from dataclasses import replace
from human_play.paths import ROOT,RUNTIME,configure_runtime
configure_runtime()
import sys
sys.path.insert(0,str(RUNTIME))


def main():
    from training.registry import get_game
    from training.env import BrowserEnv
    from gga.protocol import Action
    from tower_environment import constrain
    game=constrain(get_game('general_tower_v2',store=RUNTIME/'data/games'))
    extra="""globalThis.__ggaDiagnosticCell=(x,y)=>{
        const c=cellOf(toGame({clientX:x,clientY:y}));const r=cv.getBoundingClientRect();
        return {...c,blocked:!!blocked[c.cy*COLS+c.cx],canvas_rect:{x:r.x,y:r.y,width:r.width,height:r.height},
            build_type:buildType,gold:G.gold,towers:G.towers.length};
    };\nfunction tryPlace(cx, cy) {"""
    hooks=[replace(h,replace=(*h.replace,('function tryPlace(cx, cy) {',extra))) if h.path==game.spec.entry else h for h in game.reader.hooks]
    game=replace(game,reader=replace(game.reader,hooks=tuple(hooks)))
    with BrowserEnv(game,seed=9935002,max_seconds=30) as env:
        env.reset();env.step(Action('click',{'x':400,'y':530}));env.step(Action('press_key',{'key':'1','hold_ms':50}))
        before=env._runner.run(env.browser.page.evaluate('()=>__ggaDiagnosticCell(626,444)'))
        for i in range(3):env.step(Action('click',{'x':626,'y':444}))
        after=env._runner.run(env.browser.page.evaluate('()=>__ggaDiagnosticCell(626,444)'))
    result=dict(before=before,after=after,scope='scripted same pinned-layout diagnostic only; no model performance claim, no training label')
    p=ROOT/'.tools/outcome-ppo-failure-audit/tower-coordinate-check.json';p.write_text(json.dumps(result,indent=2))
    print(json.dumps(result),flush=True)


if __name__=='__main__':main()
