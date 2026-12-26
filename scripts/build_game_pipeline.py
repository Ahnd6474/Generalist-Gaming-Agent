"""Package all native games and code for Internet-OFF Kaggle, never download models."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / ".tools/game-pipeline-v1"
CONTROLLERS = [
    "offline_dependencies.py",
    "playwright_offline.py",
    "chromium_native.py",
    "pipeline_common.py",
    "paired_evaluation.py",
    "pipeline_policy.py",
    "sft_stage.py",
    "sft_loss.py",
    "agent_runtime.py",
    "skill_runtime.py",
    "interaction_supervision.py",
    "interaction_metrics.py",
    "eval_inference.py",
    "scene_tools.py",
    "goal_skills.py",
    "offline_ocr.py",
    "context_feedback.py",
    "context_budget.py",
    "decision_guard.py",
    "context_interventions.py",
    "structured_actions.py",
    "masked_policy.py",
    "training_retention.py",
    "ppo_preflight.py",
    "ui_grounding.py",
    "action_audit.py",
    "harness_prompts.py",
    "model_harness.py",
    "game_pipeline.py",
    "multigame_data.py",
    "train_multigame.py",
]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def package(out):
    runtime = out / "runtime"
    runtime.mkdir(parents=True, exist_ok=True)
    for directory in ["training", "submission"]:
        for src in (ROOT / directory).rglob("*.py"):
            if "__pycache__" in src.parts:
                continue
            dst = runtime / src.relative_to(ROOT)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
    for p in (ROOT / "generalist-gaming-agent/gga").rglob("*"):
        if p.is_file() and "__pycache__" not in p.parts:
            dst = runtime / p.relative_to(ROOT)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(p, dst)
    for name in ["games.json", "assets.sha256"]:
        dst = runtime / "generalist-gaming-agent" / name
        shutil.copyfile(ROOT / "generalist-gaming-agent" / name, dst)
    shutil.copytree(
        ROOT / "generalist-gaming-agent/assets",
        runtime / "generalist-gaming-agent/assets",
        dirs_exist_ok=True,
    )
    stage = out / "games"
    if len(list(stage.glob("*/game.json"))) != 12:
        raise FileNotFoundError(
            "prepare the12 fixed-revision registered game assets first"
        )
    shutil.copytree(stage, runtime / "data/games", dirs_exist_ok=True)
    (runtime / "submission/__init__.py").write_text("", encoding="utf-8")
    shutil.copyfile(ROOT / "LICENSE", runtime / "LICENSE")
    license_dir = runtime / "licenses"
    license_dir.mkdir(exist_ok=True)
    for archive_name, prefix in [("arcade.zip", "100-games"), ("2048.zip", "2048")]:
        with zipfile.ZipFile(out / archive_name) as z:
            names = [
                n
                for n in z.namelist()
                if len(Path(n).parts) == 2
                and Path(n).name.lower() in {"license", "license.txt", "license.md"}
            ]
            if not names:
                raise ValueError("source license missing: " + archive_name)
            (license_dir / (prefix + "-LICENSE.txt")).write_bytes(z.read(names[0]))
    cfg = json.loads((ROOT / "config/game_pipeline.json").read_text(encoding="utf-8"))
    files = {
        p.relative_to(runtime).as_posix(): sha(p)
        for p in sorted(runtime.rglob("*"))
        if p.is_file()
        and p.name != "runtime-manifest.json"
        and "__pycache__" not in p.parts
        and p.suffix != ".pyc"
    }
    manifest = {
        "schema": "gga-game-runtime-v1",
        "available_games": cfg["eval_games"],
        "train_games": cfg["train_games"],
        "heldout_games": ["cavebots"],
        "files_sha256": files,
        "sources": [
            {
                "source": "NnopponS/100-games",
                "commit": "96857ba2d7d3fde6a3cc51e5e34ec808bb920165",
                "archive_sha256": "7c32a2a5cdf6b958a417d5d286cbf3ad18832ea53f1f210e527c10ad015e1dd4",
            },
            {
                "source": "gabrielecirulli/2048",
                "commit": "478b6ec346e3787f589e4af751378d06ded4cbbc",
                "archive_sha256": "aba89e4aa20419312f712d7f6d4d038f0e25096591120e2f483f7364108ced29",
            },
            {"source": "provided official sample assets"},
        ],
        "models_included": False,
        "linux_browser_included": False,
    }
    (runtime / "runtime-manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    archive = out / "game-runtime.zip"
    with zipfile.ZipFile(
        archive.with_suffix(".zip.partial"), "w", compression=zipfile.ZIP_DEFLATED
    ) as z:
        for name in [*sorted(files), "runtime-manifest.json"]:
            z.write(runtime / name, name)
    archive.with_suffix(".zip.partial").replace(archive)
    return archive, manifest


def notebook():
    cells = []

    def md(text):
        cells.append(
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": text.splitlines(keepends=True),
            }
        )

    def code(text):
        compile(text, "game-cycle cell", "exec")
        cells.append(
            {
                "cell_type": "code",
                "execution_count": None,
                "outputs": [],
                "metadata": {},
                "source": text.splitlines(keepends=True),
            }
        )

    md("""# 전체 게임: 지도학습 → 저장 → 실제 플레이 평가

**기본 실행은 기존 시연을 섞은 공용 SFT부터 시작합니다.** main/sub-agent·도구 호출·반환 후 행동의 정답 JSON을 지도합니다. 한 게임씩 별도 모델을 학습하지 않습니다. Cavebots는 평가 전용입니다.

**모델용 게임 에이전트 하네스:** 시스템 프롬프트에 역할·응답 형식·현재 사용 가능한 도구의 설명/인자 타입을 제공합니다. 게임 입력과 보조 도구 모두 `{"op":"tool","name":...,"args":...}`를 사용하며, 별도 call/return으로 하위 에이전트를 호출하고 복귀받습니다. vision/crop/effect/notes, 입력·지속 입력, 조건부 tracking/maze 도구와 help를 제공합니다. 기존 정답도 같은 프롬프트·호출 문법으로 변환해 SFT합니다. crop은 실제 확대 이미지와 원래 화면 좌표로의 변환을 반환합니다.

1. 연결한 모든 시연 자료를 합쳐 게임 균형 표집으로 SFT 2epoch. 정답 응답에 CE loss만 적용하며 PPO KL 조기종료는 적용하지 않습니다.
2. 10optimizer step마다, 각 epoch 끝과 SFT 종료 시 adapter·optimizer·진행 위치를 저장합니다.
3. 저장한 모델로 16게임을 실제 플레이해 점수·시작·유효 행동·skip·fallback 원인·도구·지연·화면을 분석합니다. 학습 전 긴 모델 평가를 먼저 돌리지 않습니다.

현재 기본 bundle의 지도 정답은 7게임이며 나머지 8게임의 실행 자산은 시연 정답이 아닙니다. SFT에 없는 게임도 평가합니다. 추가 정답 자료를 DATA_INPUTS에 연결하면 함께 지도학습합니다. SFT 평가 후 TRAINING_STAGE='ppo'와 INITIAL_CHECKPOINT를 새 출력 경로에 지정하면 15게임×4후보 생성 및 공동 PPO를 실행합니다. 'sft_ppo'는 SFT 후 PPO까지 연속 실행하는 선택입니다.

Internet **OFF / Python3.13 Linux**. Input의 bitsandbytes wheel 및 Playwright/greenlet·Linux Chromium bundle을 설치합니다. CUDA PyTorch·Transformers·PEFT는 변경하지 않으며 인터넷 다운로드 없음. `game-runtime.zip`, bitsandbytes wheel, `playwright-offline-flat.zip`(기존 playwright-offline.zip도 지원)과 로컬 Qwen3.5-4B 모델을 Input에 연결하세요. 기존 GGA data bundle은 초기 SFT에 그대로 사용합니다.

기본 fresh/base는 이전1474 재개나 정책71 reference가 아닙니다. 실제 가중치가 복구되면 아래 checkpoint/reference 설정을 변경합니다. 실제 GPU 학습/점수 개선은 로컬에서 검증하지 않았습니다.

Chromium의 ATK·AT-SPI·XComposite 라이브러리가 없으면 추가 Input인 `chromium-system-libs.zip`에서 누락된 것만 working의 전용 경로로 복사합니다. 관리자 권한·apt·시스템 파일 교체를 사용하지 않습니다. 실제 Linux ABI와 브라우저 실행을 검사한 뒤 모델을 로드합니다.
""")
    code("""from pathlib import Path
import os, sys, json, subprocess
INPUT_ROOT = Path('/kaggle/input')
WORK = Path('/kaggle/working/gga-cycle')
CONTROL = WORK/'controller'
OUTPUT = Path('/kaggle/working/gga-sft-results') # 기존 평가/학습 출력 보존
RUNTIME_INPUT = None    # game-runtime.zip 파일 또는 풀린 runtime-manifest.json의 부모 폴더
DATA_INPUTS = []        # 비우면 기존 bundle/data 자동 탐색
MODEL_DIR = None        # 비우면 연결한 로컬 Qwen3.5-4B 폴더 탐색
BROWSER_DIR = None      # 이미 Chromium을 설치했으면 None. 별도 연결했으면 PLAYWRIGHT_BROWSERS_PATH
PREPARE_PLAYWRIGHT_FROM_INPUT = True # Python3.13 Linux용 wheel+브라우저 묶음 자동 준비
PLAYWRIGHT_INPUT = None # 비우면 playwright-offline*.zip 또는 풀린 bundle 폴더 자동 탐색
CHROMIUM_LIBS_INPUT = None # 누락된 Linux 라이브러리용 chromium-system-libs.zip 또는 폴더
INSTALL_BNB_WHEEL_FROM_INPUT = True # 직접 연결한 검증된 bitsandbytes wheel만 설치
INSTALL_MISSING_DEPENDENCIES = False # 다른 누락 패키지를 위한 선택적 설치
WHEEL_DIRS = []         # 비우면 /kaggle/input 아래 .whl 폴더를 자동 탐색
RESUME_CHECKPOINT = None
INITIAL_CHECKPOINT = None
REFERENCE71 = None
REFERENCE_KIND = 'base' # 이전 정책71은 실제 adapter가 있어야 선택 가능
USE_GPUS = 2            # 실제 RTX Pro6000이1장이면1장
CYCLES = 1
MAX_SECONDS = 5*3600
TRAINING_STAGE = 'sft_eval' # 기본 SFT→평가. 선택: 'sft_ppo', 'ppo'
SFT_EPOCHS = 2
RUN_ENVIRONMENT_SMOKE = True
os.environ.update(HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PIP_NO_INDEX='1',
                  USE_TF='0',USE_FLAX='0',USE_HUB_KERNELS='0',WANDB_MODE='disabled',HF_HUB_DISABLE_TELEMETRY='1',
                  TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='2')
if BROWSER_DIR: os.environ['PLAYWRIGHT_BROWSERS_PATH']=str(BROWSER_DIR)
CONTROL.mkdir(parents=True,exist_ok=True)
""")
    sources = {
        name: (ROOT / "kaggle" / name).read_text(encoding="utf-8")
        for name in CONTROLLERS
    }
    code(
        "SOURCES = "
        + repr(sources)
        + "\nfor name, content in SOURCES.items():\n    (CONTROL/name).write_text(content,encoding='utf-8')\nsys.path.insert(0,str(CONTROL))\n"
    )
    md(
        "## 기존 평가의 skip 원인 분석 (CPU 전용)\n\n기존 평가 trace가 남아 있으면 이 셀까지 실행해 원인을 먼저 확인합니다. 모델 로드·학습 없이 source tag, tool event, 원문 응답으로 분류하며 unknown을 모델 선택으로 추정하지 않습니다. 기존 결과가 Input Dataset에 있다면 AUDIT_SOURCE를 그 폴더로 바꾸세요.\n"
    )
    code("""AUDIT_SOURCE = Path('/kaggle/working/gga-sft-results')
if AUDIT_SOURCE.exists() and any(AUDIT_SOURCE.rglob('transitions.jsonl')):
    from action_audit import analyze,write_report
    audit=analyze(AUDIT_SOURCE)
    audit_file=write_report(WORK/'previous-action-audit',audit)
    print(audit_file.read_text())
    print('원본:',audit['source'],'episodes:',audit['episodes_count'])
else:
    print('기존 평가 원본 trace가 없습니다. AUDIT_SOURCE를 실제 결과 폴더로 지정하세요.')
""")
    md(
        "## 준비: 실행 자산과 의존성 검증\n\nInput의 bitsandbytes wheel과 Playwright bundle을 확인한 뒤 --no-index --no-deps로 설치합니다. 브라우저 ZIP이 없으면 Kaggle이 풀어 둔 폴더를 찾아 실행 파일·리소스 전체의 SHA256을 검사하고 /kaggle/working의 정규 브라우저 경로로 복사합니다. 내부 ZIP, 추가 폴더, 최상위 폴더 제거 형태를 지원하며 Input은 수정하지 않습니다. 손상이나 리소스 누락은 건너뛰지 않습니다. Playwright1.65.3과 greenlet만 필요에 따라 추가하고 Torch·Transformers·PEFT는 유지합니다. 실행 권한·시스템 공유 라이브러리·실제 Chromium 화면 캡처를 GPU 모델 로드 전에 검사합니다. apt나 인터넷 다운로드는 실행하지 않습니다.\n"
    )
    specs = {}
    import re

    for line in (ROOT / "kaggle/requirements.txt").read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            specs[re.split(r"[<>=!~\[]", line, maxsplit=1)[0]] = line
    bnb_wheel = json.loads((ROOT / "config/kaggle_bitsandbytes_wheel.json").read_text())
    playwright_bundle = json.loads(
        (ROOT / "config/kaggle_playwright_offline.json").read_text()
    )
    chromium_libs = json.loads(
        (ROOT / "config/kaggle_chromium_system_libs.json").read_text()
    )
    code(
        "CHROMIUM_SYSTEM_LIBS = "
        + repr(chromium_libs)
        + "\nPLAYWRIGHT_BUNDLE = "
        + repr(playwright_bundle)
        + "\nBNB_WHEEL = "
        + repr(bnb_wheel)
        + "\nDEPENDENCY_SPECS = "
        + repr(specs)
        + """
import zipfile
from offline_dependencies import check_dependencies, install_bitsandbytes_from_input
if INSTALL_BNB_WHEEL_FROM_INPUT:
    install_bitsandbytes_from_input(INPUT_ROOT,BNB_WHEEL)
if PREPARE_PLAYWRIGHT_FROM_INPUT:
    from playwright_offline import prepare_playwright
    BROWSER_DIR=prepare_playwright(INPUT_ROOT,WORK/'playwright-offline',PLAYWRIGHT_BUNDLE,
                                  source=PLAYWRIGHT_INPUT,browser_dir=BROWSER_DIR,
                                  system_libs=CHROMIUM_SYSTEM_LIBS,system_libs_source=CHROMIUM_LIBS_INPUT)
check_dependencies(DEPENDENCY_SPECS,INPUT_ROOT,WORK,
                   install=INSTALL_MISSING_DEPENDENCIES,wheel_dirs=WHEEL_DIRS)
from multigame_data import unpack,find_data,prepare
if RUNTIME_INPUT is None:
    folders=[p.parent for p in INPUT_ROOT.rglob('runtime-manifest.json')]
    archives=[]
    if not folders:
        for p in INPUT_ROOT.rglob('*.zip'):
            if 'runtime' not in p.name.lower(): continue
            with zipfile.ZipFile(p) as z:
                if 'runtime-manifest.json' in z.namelist(): archives.append(p)
    candidates=folders or archives
    assert len(candidates)==1,f'game-runtime 후보: {candidates}. RUNTIME_INPUT을 지정하세요.'
    RUNTIME_INPUT=candidates[0]
RUNTIME_INPUT=Path(RUNTIME_INPUT)
RUNTIME=unpack(RUNTIME_INPUT,WORK/'runtime-cache') if RUNTIME_INPUT.is_file() else RUNTIME_INPUT.resolve()
os.environ['GGA_HARNESS_ROOT']=str(RUNTIME/'generalist-gaming-agent')
sys.path[:0]=[str(RUNTIME),str(RUNTIME/'generalist-gaming-agent')]
if MODEL_DIR is None:
    models=[]
    for f in INPUT_ROOT.rglob('config.json'):
        try: v=json.loads(f.read_text())
        except (ValueError,OSError): continue
        if v.get('model_type')=='qwen3_5' and v.get('text_config',{}).get('hidden_size')==2560 and (any(f.parent.glob('*.safetensors')) or (f.parent/'model.safetensors.index.json').exists()): models.append(f.parent)
    assert len(models)==1,f'로컬 Qwen 모델 후보: {models}. MODEL_DIR를 지정하세요.'
    MODEL_DIR=models[0]
assert Path(MODEL_DIR).joinpath('config.json').exists()
print('runtime:',RUNTIME,'model:',MODEL_DIR)
"""
    )
    md(
        "## 지도 데이터: 연결한 모든 게임·역할·도구 자료\n\n기존 bundle의7게임을 함께 SFT합니다. 추가 bundle도 합칩니다. 누락 게임과 역할별 정답 수는 sft-data.json에 표시합니다. 실행 자산만 있는 게임을 지도학습했다고 표시하지 않습니다.\n"
    )
    code("""SFT_DATA=WORK/'bootstrap-data'
if TRAINING_STAGE in {'sft_eval','sft_ppo'}:
    assert SFT_EPOCHS>0,'SFT_EPOCHS는 양수여야 합니다.'
    if not DATA_INPUTS: DATA_INPUTS=find_data(INPUT_ROOT)
    assert DATA_INPUTS,'GGA data bundle을 연결하세요. 정답 없는 직접 플레이는 PPO 모드입니다.'
    if not (SFT_DATA/'manifest.json').exists():
        coverage=prepare(DATA_INPUTS,SFT_DATA,cache=WORK/'data-cache',add_replays=True,per_game=6)
        print(json.dumps(coverage,ensure_ascii=False,indent=2))
    else:
        from train_multigame import load_data
        load_data(SFT_DATA)
""")
    cfg = json.loads((ROOT / "config/game_pipeline.json").read_text(encoding="utf-8"))
    code(
        "CFG = "
        + repr(cfg)
        + """
import torch
assert torch.cuda.is_available()
NPROC=min(USE_GPUS,torch.cuda.device_count())
assert NPROC in {1,2}
for i in range(NPROC):
    name=torch.cuda.get_device_name(i);print(i,name)
    assert 'RTX PRO 6000' in name.upper(),name
    print(torch.ones(1,device=f'cuda:{i}').item())
CFG.update(model=str(Path(MODEL_DIR).resolve()),world_size=NPROC,cycles=CYCLES,max_seconds=MAX_SECONDS,
           training_stage=TRAINING_STAGE,sft_data=str(SFT_DATA),
           warmup_epochs=SFT_EPOCHS if TRAINING_STAGE!='ppo' else 0,reference_kind=REFERENCE_KIND,
           reference_checkpoint=str(REFERENCE71) if REFERENCE71 else None,
           initial_checkpoint=str(INITIAL_CHECKPOINT) if INITIAL_CHECKPOINT else None,
           initialization='checkpoint' if INITIAL_CHECKPOINT else 'fresh')
CONFIG=CONTROL/'game_pipeline.json';CONFIG.write_text(json.dumps(CFG,indent=2))
from pipeline_common import preflight
print(json.dumps(preflight(RUNTIME,CFG),ensure_ascii=False,indent=2))
SCRIPT=CONTROL/'game_pipeline.py'
ARGS=['--config',str(CONFIG),'--runtime',str(RUNTIME),'--out',str(OUTPUT)]
if RESUME_CHECKPOINT: ARGS+=['--resume',str(RESUME_CHECKPOINT)]
"""
    )
    md(
        "## 0. 모델 없이 환경 검사\n\n16게임의 초기 화면과 native 점수 판독기를 확인합니다. 모델 능력 평가는 아닙니다. Chromium이나 게임이 없으면 학습 전에 중단합니다.\n"
    )
    code("""if RESUME_CHECKPOINT and not OUTPUT.exists():
    import shutil
    origin=Path(RESUME_CHECKPOINT).resolve().parent.parent
    if (origin/'rank-0').is_dir() and (origin/'latest.json').exists():
        assert origin.resolve()!=OUTPUT.resolve()
        print('이전 전체 출력 복사: SFT 진행 위치와 완료된 플레이를 재사용합니다.')
        shutil.copytree(origin,OUTPUT,ignore=shutil.ignore_patterns('pipeline.lock'))
if RUN_ENVIRONMENT_SMOKE:
    subprocess.run([sys.executable,str(SCRIPT),*ARGS,'--smoke'],check=True)
""")
    md(
        "## 1 → 2 → 3. SFT·저장·실플레이 분석\n\n기본은 SFT부터 실행합니다. 콘솔의 SFT_DATA_READY에서 정답 분포를, SFT_PROGRESS에서 누적 optimizer step과 CE loss를 확인하세요. 10step마다 체크포인트를 저장하고, 중단 시 현재 미완료 step만 되돌립니다. 완료 후 16게임×2시드를 평가하며 EVAL_RESULT에 유효 행동·비-skip·fallback 원인도 표시합니다. PPO는 기본 실행하지 않습니다.\n\n선택한 sft_ppo/ppo 모드에서는 PPO 직전 평가→15게임×4후보 생성→공동 PPO→동일 시드 재평가를 실행합니다. 이 전후 차이는 PPO 효과이며 SFT 전후 차이가 아닙니다.\n"
    )
    code("""import shlex
cmd=[sys.executable,'-m','torch.distributed.run','--standalone',f'--nproc_per_node={NPROC}',str(SCRIPT),*ARGS]
print(shlex.join(cmd))
with Path('/kaggle/working/game-pipeline-console.log').open('a') as log:
    p=subprocess.Popen(cmd,cwd=CONTROL,env=os.environ.copy(),stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
    try:
        for line in p.stdout: print(line,end='');log.write(line);log.flush()
        code=p.wait()
    except KeyboardInterrupt:
        p.terminate();raise
if code: raise RuntimeError(f'pipeline failed: {code}; see logs and retained checkpoints')
""")
    md(
        "## 결과와 다음 세션\n\n기본 결과는 evaluation.json, analysis.md, analysis.html입니다. 학습 후 실제 점수와 원본 화면·행동·도구·지연을 보여주며, 비교 기준 없이 개선량을 만들지 않습니다. PPO 선택 시 comparison.json과 cycle-N.json도 생성됩니다. 공식 Kaggle 점수가 아닙니다. Save Version으로 gga-sft-results 전체를 보존하고 latest.json의 체크포인트를 RESUME_CHECKPOINT에 지정하세요. 같은 설정·코드의 중간 재개용입니다. SFT→PPO 등 모드 변경은 INITIAL_CHECKPOINT로 adapter를 초기화하고 새 OUTPUT을 사용하세요.\n"
    )
    code("""from IPython.display import display,HTML,FileLink
for name in ['status.json','latest.json']:
    f=OUTPUT/name
    if f.exists(): print(name,f.read_text())
if (OUTPUT/'analysis.md').exists(): print((OUTPUT/'analysis.md').read_text())
if (OUTPUT/'analysis.html').exists(): display(FileLink(str(OUTPUT/'analysis.html')))
if (OUTPUT/'action-audit'/'skip-audit.md').exists(): print((OUTPUT/'action-audit'/'skip-audit.md').read_text())
""")
    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "version": "3.13"},
            "accelerator": "gpu",
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    for i, cell in enumerate(cells):
        cell["id"] = "game-cycle-" + str(i)
    dest = ROOT / "kaggle/game_learning_pipeline.ipynb"
    dest.write_text(
        json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    return dest


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    out = args.out.resolve()
    if not out.is_relative_to(ROOT):
        raise ValueError("build under project root")
    archive, manifest = package(out)
    dest = notebook()
    print(
        json.dumps(
            {
                "notebook": str(dest),
                "runtime_zip": str(archive),
                "bytes": archive.stat().st_size,
                "files": len(manifest["files_sha256"]),
                "train_games": len(manifest["train_games"]),
                "eval_games": len(manifest["available_games"]),
                "gpu_run": False,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
