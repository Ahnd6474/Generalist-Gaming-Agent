"""Preserve a complete remote checkpoint, export adapter-only eval input privately.

This prepares reviewable files only. Authentication and external upload are CLI
operations; credentials never enter the notebook, bundle or metadata.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import zipfile
from pathlib import Path

from scripts.build_game_pipeline import ROOT, notebook


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare(root=None):
    root = Path(root or ROOT / ".tools/kaggle-gga-v1")
    original = json.loads((root / "original/kernel-metadata.json").read_text())
    original_state = json.loads((root / "original-state.json").read_text())
    checkpoint = root / "preserved/gga-sft-results/checkpoints/sft-final"
    cert = json.loads((checkpoint / "checkpoint.json").read_text())
    for name, digest in cert["files_sha256"].items():
        path = (checkpoint / name).resolve()
        if not path.is_relative_to(checkpoint.resolve()) or sha(path) != digest:
            raise ValueError("source checkpoint certificate differs: " + name)
    progress = json.loads((checkpoint / "progress.json").read_text())
    policy = json.loads((checkpoint / "policy.json").read_text())
    if policy["policy_version"] != 258 or progress["sft_steps"] != 258:
        raise ValueError("expected the user's actual completed policy258 SFT")
    stage = root / "eval-input"
    stage.mkdir(exist_ok=False)
    for name in cert["files_sha256"]:
        if name.startswith(("adapter/", "processor/")) or name == "policy.json":
            dest = stage / "policy258" / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(checkpoint / name, dest)
    shutil.copyfile(checkpoint / "checkpoint.json", stage / "policy258/source-checkpoint.json")
    baseline = stage / "baseline"
    for name in ["config.json", "evaluation.json", "status.json", "analysis.md"]:
        src = root / "original-output/gga-sft-results" / name
        if src.is_file():
            baseline.mkdir(exist_ok=True)
            shutil.copyfile(src, baseline / name)
    source_episodes = root / "preserved/gga-sft-results"
    for src in source_episodes.rglob("*"):
        if src.is_file() and src.name in {"episode.json", "transitions.jsonl"}:
            dest = baseline / src.relative_to(source_episodes)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dest)
    files = {p.relative_to(stage).as_posix():sha(p) for p in sorted(stage.rglob("*")) if p.is_file()}
    manifest = {"schema":"gga-policy-evaluation-input-v1", "source_kernel":original["id"],
                "source_kernel_version":original_state["current_version_number"], "policy_version":258,
                "purpose":"adapter initialization for evaluation; optimizer/RNG resume is not provided",
                "base_model_source":original["model_sources"][0], "base_model_path":policy["model"],
                "base_config_sha256":progress["identity"]["model_config_sha256"],
                "base_weights_sha256":progress["identity"]["model_weights_sha256"],
                "source_certificate_sha256":sha(checkpoint / "checkpoint.json"), "files_sha256":files,
                "source_episode_count":len(list(baseline.rglob("transitions.jsonl")))}
    (stage / "evaluation-bundle-manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    upload = root / "dataset-upload"
    upload.mkdir(exist_ok=False)
    archive = upload / "policy258-evaluation.zip"
    with zipfile.ZipFile(archive,"x",compression=zipfile.ZIP_DEFLATED) as z:
        for src in sorted(stage.rglob("*")):
            if src.is_file():
                z.write(src,src.relative_to(stage).as_posix())
    ref = "dannyahn/gga-policy258-harness-eval"
    (upload / "dataset-metadata.json").write_text(json.dumps({"id":ref,"title":"GGA policy258 harness evaluation input",
          "licenses":[{"name":"other"}],"description":"Private adapter-only export of GGA V1 version1 policy258 and its baseline traces. Original full checkpoint remains preserved. No base model or API credentials included."},indent=2)+"\n")
    deploy = root / "deploy-v2"
    deploy.mkdir(exist_ok=False)
    nb = json.loads(notebook().read_text(encoding="utf-8"))
    nb["cells"][0]["source"] = ["# GGA V1 · policy258 하네스 v2 실제 게임 재평가\n",
        "\n기존 Qwen3-VL-4B-Thinking + policy258 가중치를 유지합니다. 재학습 없이 Mines/Pong/Tower 각2시드를 기존 실시간 예산과 샘플링 시드로 평가합니다. Internet OFF / RTX Pro6000.\n",
        "기존 전체 체크포인트와 버전1 출력은 보존하며, 이 입력은 adapter 초기화용입니다. 토큰·비밀값은 이 노트북에 포함하지 않습니다.\n"]
    setup = nb["cells"][1]
    code = "".join(setup["source"])
    code = code.replace("/kaggle/working/gga-cycle","/kaggle/working/gga-v2-evaluation")
    code = code.replace("/kaggle/working/gga-sft-results","/kaggle/working/gga-harness-v2-eval")
    code = code.replace("MODEL_DIR = None", "MODEL_DIR = " + repr(policy["model"]))
    code = code.replace("TRAINING_STAGE = 'sft_eval'", "TRAINING_STAGE = 'evaluate'")
    code = code.replace("SFT_EPOCHS = 2", "SFT_EPOCHS = 0")
    code = code.replace("MAX_SECONDS = 5*3600", "MAX_SECONDS = 1800")
    code = code.replace("RUN_ENVIRONMENT_SMOKE = True", "RUN_ENVIRONMENT_SMOKE = False")
    code += "\nEVALUATION_SUBSET=['general_mines_v1','general_pong_v1','general_tower_v2']\n"
    setup["source"] = code.splitlines(keepends=True)
    archive_hash = sha(archive)
    bundle_code = """from multigame_data import unpack
from pipeline_common import sha as file_sha
manifests=list(INPUT_ROOT.rglob('evaluation-bundle-manifest.json'))
if not manifests:
    archives=list(INPUT_ROOT.rglob('policy258-evaluation.zip'))
    assert len(archives)==1,f'policy258 Input archive candidates: {archives}'
    assert file_sha(archives[0])==EXPECTED_EVAL_ARCHIVE_SHA,'policy258 archive differs'
    BUNDLE_ROOT=unpack(archives[0],WORK/'policy258-cache')
else:
    assert len(manifests)==1,f'policy258 Input manifests: {manifests}'
    BUNDLE_ROOT=manifests[0].parent
BUNDLE=json.loads((BUNDLE_ROOT/'evaluation-bundle-manifest.json').read_text())
assert BUNDLE['schema']=='gga-policy-evaluation-input-v1' and BUNDLE['policy_version']==258
for name,digest in BUNDLE['files_sha256'].items():
    path=(BUNDLE_ROOT/name).resolve()
    assert path.is_relative_to(BUNDLE_ROOT.resolve()) and path.is_file(),name
    assert file_sha(path)==digest,'policy258 Input file differs: '+name
INITIAL_CHECKPOINT=BUNDLE_ROOT/'policy258'
AUDIT_SOURCE=BUNDLE_ROOT/'baseline'
print('Verified policy258 adapter and',BUNDLE['source_episode_count'],'baseline episodes')
"""
    insert = next(i for i,c in enumerate(nb["cells"]) if c["cell_type"]=="code" and "".join(c["source"]).startswith("AUDIT_SOURCE ="))
    nb["cells"].insert(insert,{"cell_type":"code","execution_count":None,"outputs":[],"metadata":{},"id":"verify-policy258-input",
         "source":("EXPECTED_EVAL_ARCHIVE_SHA="+repr(archive_hash)+"\n"+bundle_code).splitlines(keepends=True)})
    for cell in nb["cells"]:
        text="".join(cell["source"])
        if text.startswith("AUDIT_SOURCE ="):
            cell["source"] = text.replace("AUDIT_SOURCE = Path('/kaggle/working/gga-sft-results')","# AUDIT_SOURCE was set to the preserved baseline above").splitlines(keepends=True)
        elif text.startswith("CFG ="):
            position=text.index("CONFIG=CONTROL/")
            extra="""CFG.update(evaluation_subset=EVALUATION_SUBSET,
           model_revision='kaggle:'+BUNDLE['base_model_source'],
           evaluation_reserve_seconds=0)
assert file_sha(Path(MODEL_DIR)/'config.json')==BUNDLE['base_config_sha256'],'base model differs from policy258'
print('ACTUAL_BASE_MODEL',BUNDLE['base_model_source'])
"""
            cell["source"]=(text[:position]+extra+text[position:]).splitlines(keepends=True)
    for i,cell in enumerate(nb["cells"]):
        cell["id"]="gga-v2-evaluation-"+str(i)
        if cell["cell_type"]=="code":
            compile("".join(cell["source"]),"deployment cell","exec")
    (deploy / "gga-v1.ipynb").write_text(json.dumps(nb,ensure_ascii=False,indent=1)+"\n",encoding="utf-8")
    metadata={**original,"dataset_sources":[*original["dataset_sources"],ref+"/1"],
              "enable_internet":False,"is_private":True,"enable_gpu":True,"machine_shape":"NvidiaRtxPro6000"}
    (deploy / "kernel-metadata.json").write_text(json.dumps(metadata,indent=2)+"\n")
    proof={"source_kernel_version":original_state["current_version_number"],"source_checkpoint_verified":True,
           "policy_version":258,"optimizer_exported":False,"episodes_preserved":manifest["source_episode_count"],
           "dataset_ref":ref,"archive_bytes":archive.stat().st_size,"archive_sha256":archive_hash,
           "notebook_sha256":sha(deploy/"gga-v1.ipynb"),"evaluation_only":True,"internet":False,
           "accelerator":"NvidiaRtxPro6000","original_model_retained":original["model_sources"][0]}
    (root / "deployment-preparation.json").write_text(json.dumps(proof,indent=2)+"\n")
    return proof


if __name__ == "__main__":
    print(json.dumps(prepare(),indent=2))
