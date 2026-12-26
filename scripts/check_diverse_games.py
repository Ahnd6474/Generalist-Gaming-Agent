"""CPU browser checks for the expanded curriculum, separate from policy scores."""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def main():
    import training  # noqa: F401 -- Registers the official protocol import path.
    from training.registry import get_game
    from training.env import BrowserEnv
    from gga.protocol import Action
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--store",type=Path,default=ROOT/"external_games/diversity-v1/games")
    p.add_argument("--out",type=Path,default=ROOT/".tools/diverse-games-check-v1")
    args=p.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    catalogs=[args.store.parent/"curriculum.json", args.store.parent/"independent-curriculum.json"]
    ids=[r["id"] for path in catalogs if path.exists() for r in json.loads(path.read_text(encoding="utf-8"))["games"]]
    rows=[]
    for game_id in ids:
        try:
            game=get_game(game_id,args.store)
            with BrowserEnv(game,seed=2061001,max_seconds=3) as env:
                result=env.reset();initial=result.info["reading"]
                (args.out/(game_id+"-initial.jpg")).write_bytes(result.observation.image)
                if initial["state"]=="menu":
                    if "piano_tiles" in game_id: action=Action("click",{"x":400,"y":450},{})
                    else: action=Action("press_key",{"key":"Space" if "flappy" in game_id or "jg_tetris" in game_id else "Enter","hold_ms":100},{})
                    result=env.step(action)
                else: result=env.step(Action("skip",{},{}))
                after=result.info["reading"]
                (args.out/(game_id+"-playing.jpg")).write_bytes(result.observation.image)
                row={"game":game_id,"passed":after.get("metric_valid") is True and after["state"]=="playing",
                     "initial":initial,"after":after,"asset_sha_checked":True,
                     "startup_check_only":True,"expert_demonstration":False,"policy_score":None}
        except Exception as error:
            row={"game":game_id,"passed":False,"error":repr(error)}
        rows.append(row)
        report={"games":rows,"passed":sum(r["passed"] for r in rows),"total":len(ids),
                "complete":len(rows)==len(ids),"neural_policy_evaluated":False}
        temp=args.out/"report.json.partial";temp.write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8");temp.replace(args.out/"report.json")
        print("DIVERSITY_BROWSER",json.dumps(row),flush=True)
    if not all(r["passed"] for r in rows):raise SystemExit(1)


if __name__=="__main__":main()
