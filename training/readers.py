"""Independent local score readers; these do not reproduce private Kaggle readers."""

from gga.state import Hook, Reader, reader_js

from .wasm import cavebots_telemetry

OFF_LINE = reader_js("""
if(typeof g==='undefined'||!player)return {state:'loading',value:0};
const state=g.state===end?'terminal':(g.state===play||g.state===reset?'playing':'menu');
return {state,value:Math.floor(score/10),details:{health:player.inner.height}};
""")

BLARGLIKE = reader_js("""
if(typeof global==='undefined'||!Number.isFinite(global.gmlplayer_score))return {state:'loading',value:0};
const phase=globalThis.__trainingBlargPhase||'menu';
return {state:phase==='playing'&&global.gmlplayer_health<=0?'terminal':phase,
 value:global.gmlplayer_score,details:{battery:global.gmlplayer_health,
 nutrients:global.gmlplayer_nutrients,floor:global.gmlplayer_floor}};
""")

CAVEBOTS = reader_js("""
const inst=globalThis.__trainingWasm;
if(!inst)return {state:'loading',value:0};
const scene=Number(inst.exports.__trainingScene.value);
if(scene!==5)return {state:scene===4?'terminal':scene===0?'loading':'menu',value:0,details:{scene}};
const runner=Number(inst.exports.__trainingRunner.value);
if(!runner)return {state:'loading',value:0,details:{scene}};
const d=new DataView(inst.exports.mem.buffer);
const ptr=a=>Number(d.getBigUint64(a,true));
const w=ptr(runner+16);
if(!Number.isSafeInteger(w)||!w||w+432>d.byteLength)return {state:'unavailable',value:null,reason:'invalid world pointer',details:{scene,runner,world_pointer:w}};
const width=d.getFloat64(w,true),level=d.getFloat64(w+360,true),rate=d.getFloat64(w+376,true);
if(width!==1920||![0.8,1,1.25].includes(rate)||!Number.isFinite(level)||level<0)
 return {state:'unavailable',value:null,reason:'unsupported world layout',details:{scene,runner,world_pointer:w,width,level,rate}};
const core=ptr(w+248),results=ptr(w+240);
const victory=results&&d.getUint8(results)!==0;
const finished=victory||!core;
return {state:finished?'terminal':'playing',value:victory?600:Math.floor(level/rate),
 details:{scene,victory,evolution_rate:rate,energy:d.getFloat64(w+192,true),world_pointer:w}};
""")


READERS = {
    "off_line": Reader(
        "off_line",
        (
            Hook(
                "Racing/off-line/web_build/src/js/script.js",
                "9a5bdb2ef5087c8f4d6561299d996147952642ac4634053018e41733282cce30",
                append=OFF_LINE,
            ),
        ),
        note="Actual floor(score/10), never localStorage high score",
    ),
    "blarglike": Reader(
        "blarglike",
        (
            Hook(
                "Adventure/blarglike/web_build/html5game/Blarglike.js",
                "99b7a2a6ed3fca7d63fd2b5b0fc235f1ffc8fa9362e118f80bc230706bd15a17",
                replace=(
                    (
                        "function gml_Room_title_Create(_inst,_other){",
                        "function gml_Room_title_Create(_inst,_other){globalThis.__trainingBlargPhase='menu';",
                    ),
                    (
                        "function gml_Room_maingame_Create(_inst,_other){",
                        "function gml_Room_maingame_Create(_inst,_other){globalThis.__trainingBlargPhase='playing';",
                    ),
                ),
                append=BLARGLIKE,
            ),
        ),
    ),
    "asteroid_capitalist": Reader(
        "asteroid_capitalist",
        (
            Hook(
                "Action/asteroid-capitalist/web_build/dist/app.js",
                "9e2953a511d63e12c5d0171b58750d8dce6f6f8660d184d558fbcfb80057fefb",
                replace=(
                    (
                        "var x={score:0};",
                        "var x={score:0};"
                        + reader_js("""
if(!x.app)return {state:'loading',value:0};
const active=Boolean(x.world);
if(!active&&!x.app.scene.isActive('main_menu'))return {state:'loading',value:0};
if(active)globalThis.__trainingAsteroidStarted=true;
return {state:active?'playing':(globalThis.__trainingAsteroidStarted?'terminal':'menu'),value:x.score,
 details:{lives:x.player&&x.player.getLives?x.player.getLives():null}};
""")
                        + "globalThis.__trainingFixViewport=()=>{a();x.app.scale.refresh();};",
                    ),
                ),
            ),
        ),
    ),
    "cavebots": Reader(
        "cavebots",
        (
            Hook(
                "Strategy/cavebots/web_build/main.wasm",
                "f4b41f48dbe8b2b278db62e3baf2ef9cf39cf01282b35d2fddf9c1037243d21c",
                transform=cavebots_telemetry,
            ),
            Hook(
                "Strategy/cavebots/web_build/wasm_exec.js",
                "7efa2b8fb845dd968de426f85e618fb498cadf9ed81a362bc9fefb1663ddf0d2",
                replace=(
                    (
                        "this._inst = instance;",
                        "this._inst = instance; globalThis.__trainingWasm=instance;",
                    ),
                ),
                append=CAVEBOTS,
            ),
        ),
        note="Pinned Go ABI0 receiver telemetry; survival from simulation evolution, victory=600",
    ),
}
