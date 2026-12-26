"""Validate and package new labels plus existing retention without starting SFT."""
from __future__ import annotations
import argparse
import hashlib
import json
import shutil
import sys
import zipfile
from collections import Counter
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"kaggle"),str(ROOT)]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")


def package(args):
    from train_multigame import load_data
    from interaction_supervision import prepare_rows
    from pipeline_common import preflight
    from training.registry import get_game
    if args.out.exists():raise FileExistsError("use a fresh output directory")
    check=json.loads((args.browser_check/"report.json").read_text())
    if not check["complete"] or check["passed"] != check["total"]:
        raise ValueError("expanded browser checks are incomplete")
    out=args.out.resolve();data=out/"data";data.mkdir(parents=True);(data/"images").mkdir()
    rows=[];sources=[];rejected=[]
    for root in [args.retention.resolve(),args.demonstrations.resolve()]:
        original,cert=load_data(root)
        converted=prepare_rows(original,root=root,rejected=rejected)
        sources.append({"path":str(root.relative_to(ROOT)),"manifest_sha256":cert,
                        "original_rows":len(original),"retained_rows":len(converted)})
        for row in converted:
            if row["game"]=="cavebots":raise ValueError("held-out game in training rows")
            for m in row["messages"]:
                if isinstance(m["content"],list):
                    for part in m["content"]:
                        if part.get("type")=="image":
                            src=(root/part["path"]).resolve()
                            if not src.is_relative_to(root):raise ValueError("image traversal")
                            name="images/"+sha(src)+".jpg"
                            if not (data/name).exists():shutil.copyfile(src,data/name)
                            part["path"]=name
            rows.append(row)
    if rejected:raise ValueError("schema/harness rejected rows; inspect before publishing: "+str(rejected[:3]))
    counts=Counter(r["game"] for r in rows)
    (data/"train.jsonl").write_text("".join(json.dumps(r,ensure_ascii=False,separators=(",",":"))+"\n" for r in rows),encoding="utf-8")
    # Validation belongs only to the newly collected episodes, never retention.
    validation=[]
    for line in (args.demonstrations/"validation.jsonl").read_text(encoding="utf-8").splitlines():
        row=json.loads(line)
        if row["split"]!="validation":raise ValueError("invalid validation split")
        for m in row["messages"]:
            if isinstance(m["content"],list):
                for part in m["content"]:
                    if part.get("type")=="image":
                        src=(args.demonstrations/part["path"]).resolve()
                        if not src.is_relative_to(args.demonstrations.resolve()):raise ValueError("validation traversal")
                        name="images/"+sha(src)+".jpg"
                        if not (data/name).exists():shutil.copyfile(src,data/name)
                        part["path"]=name
        validation.append(row)
    train_contexts={(r["game"],r["id"]) for r in rows}
    if any((r["game"],r["id"]) in train_contexts for r in validation):raise ValueError("validation context leakage")
    train_seeds={r.get("seed") for r in rows}
    if any(r.get("seed") in train_seeds for r in validation):raise ValueError("validation seed leakage")
    (data/"validation.jsonl").write_text("".join(json.dumps(r,ensure_ascii=False,separators=(",",":"))+"\n" for r in validation),encoding="utf-8")
    demo=json.loads((args.demonstrations/"manifest.json").read_text())
    dump(data/"manifest.json",{"schema":"gga-rendered-sft-v2","rows":len(rows),"games":dict(counts),
        "validation_rows":len(validation),"sources":sources,
        "new_native_verified_rows":demo["rows"],"retention_is_not_all_expert_success":True,
        "files_sha256":{p.relative_to(data).as_posix():sha(p) for p in sorted(data.rglob("*")) if p.is_file()}})
    load_data(data)
    print("DIVERSITY_SFT_VERIFIED",json.dumps({"rows":len(rows),"games":len(counts),"validation_rows":len(validation)}),flush=True)
    # Copy the established runtime to a new output; its pinned original stays intact.
    runtime=out/"game-runtime"
    cert=json.loads((args.runtime/"runtime-manifest.json").read_text())
    for name,expected in cert["files_sha256"].items():
        src=(args.runtime/name).resolve()
        if not src.is_relative_to(args.runtime.resolve()) or sha(src)!=expected:raise ValueError("base runtime changed")
        dst=runtime/name;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(src,dst)
    # Include current Python repairs while leaving existing assets unchanged.
    for folder in ["training","submission","generalist-gaming-agent/gga"]:
        for src in (ROOT/folder).rglob("*.py"):
            dst=runtime/src.relative_to(ROOT);dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(src,dst)
    catalogs=[json.loads((args.store.parent/n).read_text()) for n in ["curriculum.json","independent-curriculum.json"]]
    additions=[r for c in catalogs for r in c["games"]]
    if {x["game"] for x in check["games"]}!={x["id"] for x in additions}:raise ValueError("browser-check catalog differs")
    for item in additions:
        get_game(item["id"],args.store)
        shutil.copytree(args.store/item["id"],runtime/"data/games"/item["id"])
    cfg=json.loads((ROOT/"config/game_pipeline.json").read_text())
    cfg.update(training_stage="sft_eval",agent_harness="tool_contract_v4",interaction_tools=True,
        preserve_automatic_controllers=True,structured_decoding=True,
        sft_data="/kaggle/working/gga-diversity-data",model="/kaggle/input/your-qwen3-vl-4b-thinking-base",
        model_revision=None,initialization="checkpoint",initial_checkpoint="/kaggle/input/your-policy1110-checkpoint",
        reference_kind="base",reference_checkpoint=None,
        sft_replay_targets={g:min(128,2*n) for g,n in counts.items()})
    cfg["train_games"]+= [r["id"] for r in additions]
    cfg["eval_games"]+= [r["id"] for r in additions]
    # The legacy switch means exactly15 IDs, not 'at least all original games'.
    # Explicitly preserve that original set while declaring the expanded one.
    original_games=json.loads((ROOT/"config/game_pipeline.json").read_text())["train_games"]
    if not set(original_games)<=set(cfg["train_games"]):raise ValueError("original game omitted")
    cfg["require_all_games"]=False
    cert.update(available_games=cfg["eval_games"],train_games=cfg["train_games"],heldout_games=["cavebots"])
    cert["sources"]+= [{"source":r["source"],"game":r["id"]} for r in additions]
    cert["files_sha256"]={p.relative_to(runtime).as_posix():sha(p) for p in sorted(runtime.rglob("*"))
        if p.is_file() and p.name!="runtime-manifest.json" and "__pycache__" not in p.parts}
    dump(runtime/"runtime-manifest.json",cert)
    proof=preflight(runtime,cfg)
    print("DIVERSITY_RUNTIME_VERIFIED",json.dumps({"games":len(cfg["eval_games"])}),flush=True)
    dump(out/"config/sft-diversity.template.json",cfg)
    coverage={"executable_games":len(cfg["eval_games"]),"trainable_games":len(cfg["train_games"]),
        "heldout_games":["cavebots"],"new_executable_games":len(additions),"training_rows":len(rows),
        "training_games":len(counts),"per_game_rows":dict(counts),"new_native_verified_rows":demo["rows"],
        "new_validation_rows":len(validation),"new_validation_games":demo["validation_games"],
        "new_tool_counts":demo["tools"],"new_episodes":len(demo["episodes"]),
        "accepted_new_episodes":sum(e["accepted"] for e in demo["episodes"]),
        "missing_sft_games":sorted(set(cfg["train_games"])-counts.keys()),
        "sparse_sft_games":{g:n for g,n in counts.items() if n<16},
        "training_started":False,"gpu_used":False,"browser_check":check,"runtime_preflight":proof,
        "scope":"Existing retention plus new scripted public-pixel successes; not neural-policy improvement or an official score."}
    dump(out/"coverage.json",coverage)
    shutil.copytree(args.demonstrations/"provenance",out/"sources/collector")
    for name in ["collection-lock.json","manifest.json"]:
        shutil.copyfile(args.demonstrations/name,out/"sources"/name)
    for name in ["diversity_games.json","diversity_sources.lock.json"]:
        shutil.copyfile(ROOT/"config"/name,out/"config"/name)
    text="""# Diversity training bundle

data/ contains a manifest-verified SFT dataset and a separate validation.jsonl.
game-runtime/ contains original16 + new14 runnable assets, no model/browser.
config/sft-diversity.template.json declares the expanded games and preserves tool
chains. Fill the actual matching Qwen3-VL-4B-Thinking model and policy1110 paths;
do not run with placeholders or silently initialize a fresh base model.
In the existing game notebook, merge data/ with add_replays=False, select this
runtime, then apply this config before its final GPU launch. Existing notebook
embedded config has only15 training games and MUST be replaced for these labels.
The template requests SFT then evaluation, no PPO. No training was launched.
Per-game replay is capped at2x available examples (maximum128 replay target),
so one-row old games cannot dominate by being repeated to the largest game.
See coverage.json for games with assets but no SFT labels and sparse old games.
The held-out Cavebots assets remain evaluation-only. New validation has no usable
math episode; unreadable arithmetic caused abstention, not invented labels.
"""
    (out/"README.md").write_text(text,encoding="utf-8")
    archive=out.parent/(out.name+".zip")
    if archive.exists():raise FileExistsError(archive)
    with zipfile.ZipFile(archive.with_suffix(".zip.partial"),"w",compression=zipfile.ZIP_DEFLATED) as z:
        for path in sorted(out.rglob("*")):
            if path.is_file():z.write(path,path.relative_to(out).as_posix())
    archive.with_suffix(".zip.partial").replace(archive)
    dump(out.parent/(out.name+"-package.json"),{"archive":str(archive.relative_to(ROOT)),"bytes":archive.stat().st_size,"sha256":sha(archive),
        "training_rows":len(rows),"training_games":len(counts),"executable_games":len(cfg["eval_games"])})
    print(json.dumps({"archive":str(archive),"bytes":archive.stat().st_size,"training_rows":len(rows),
                      "training_games":len(counts),"new_native_verified_rows":demo["rows"]}))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=ROOT/".tools/diversity-training-v2")
    p.add_argument("--retention",type=Path,default=ROOT/".tools/interaction-teachers-curated-v1")
    p.add_argument("--demonstrations",type=Path,default=ROOT/".tools/diverse-demonstrations-v1")
    p.add_argument("--runtime",type=Path,default=ROOT/".tools/game-pipeline-v1/runtime")
    p.add_argument("--store",type=Path,default=ROOT/"external_games/diversity-v1/games")
    p.add_argument("--browser-check",type=Path,default=ROOT/".tools/diverse-games-check-v2")
    package(p.parse_args())


if __name__=="__main__":main()
