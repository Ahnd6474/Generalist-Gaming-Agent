"""Create an offline, code-contained RTX Pro6000 notebook. No downloads."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNTIME_FILES = [
    "generalist-gaming-agent/gga/__init__.py",
    "generalist-gaming-agent/gga/protocol.py",
    "generalist-gaming-agent/gga/lockstep.py",
    "generalist-gaming-agent/gga/inputs.py",
    "submission/grounded_tools.py",
    "submission/public_tools.py",
    "submission/visual_motor.py",
    "submission/maze_pixels.py",
    "submission/held_pointer.py",
]


def build():
    cells = []

    def markdown(text):
        cells.append(
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": text.splitlines(keepends=True),
            }
        )

    def code(text):
        cells.append(
            {
                "cell_type": "code",
                "execution_count": None,
                "outputs": [],
                "metadata": {},
                "source": text.splitlines(keepends=True),
            }
        )

    markdown("""# Generalist multi-game / tool-use SFT — RTX Pro6000, Internet OFF

업로드한 **bundle 폴더 또는 ZIP**을 직접 읽습니다. 스크린샷의 `GGA data/data/manifest.json` 구조를 자동 탐색합니다. 기존 입력 Dataset을 다시 올릴 필요가 없습니다.

- 사용자가 설치한 환경을 기본으로 사용. pip/Hugging Face 다운로드 없음.
- Qwen3.5-4B는 연결한 **로컬 모델 디렉터리**에서만 로드.
- 모든 연결된 학습 게임을 균형 표집. 직접 행동·main/sub-agent 호출·반환을 함께 지도.
- 실제 공개 도구를 저장된 스크린샷에 재실행해 도구 선택·결과 활용·오류 복구 자료 추가.
- 기존 bundle은7게임640행입니다. 나머지8개 학습 게임의 정답은 여기에 없습니다. coverage에서 누락을 표시하며, 게임 코드만으로 성공 정답을 만들어내지 않습니다. 추가 정답 Dataset을 연결하면 합쳐 학습합니다.
- 도구 리플레이는 **인터페이스 검증**이지 새로운 게임 성공 시연이 아닙니다. 실제 게임 점수는 별도 평가가 필요합니다.
- 기존1474/정책71 가중치가 없어 기본은 명시적인 fresh/base 새 학습. 복구 시 checkpoint 모드 사용.
""")
    markdown(
        "## 1. 입력 설정\n\nDATA_INPUTS를 비워두면 `/kaggle/input`의 호환 manifest를 모두 찾습니다. bundle ZIP이 남아 있으면 그 파일 경로를 직접 넣어도 됩니다. MODEL_DIR가 비어 있으면 연결된 Qwen3.5-4B 모델 폴더를 찾습니다. 모호하면 정확한 경로를 지정하세요.\n"
    )
    code("""from pathlib import Path
import os, sys, json, subprocess

INPUT_ROOT = Path('/kaggle/input')
DATA_INPUTS = []  # 예: [Path('/kaggle/input/gga-data')] 또는 [Path('/kaggle/input/gga-data/bundle.zip')]
MODEL_DIR = None  # 예: Path('/kaggle/input/models/your-qwen-model/transformers/default/1')
WORK = Path('/kaggle/working/gga-multigame-code')
PREPARED = Path('/kaggle/working/gga-multigame-data')
OUTPUT = Path('/kaggle/working/gga-multigame-sft')
MODE = 'fresh'             # fresh / checkpoint / resume
REFERENCE_KIND = 'base'     # base는 정책71이 아닙니다.
INITIAL_CHECKPOINT = None
RESUME_CHECKPOINT = None
REFERENCE71 = None
USE_GPUS = 2               # RTX Pro6000이1장이면1장 사용
MAX_SECONDS = 5 * 3600
ADD_TOOL_REPLAYS = True
REPLAYS_PER_GAME = 6
REQUIRE_ALL_15_TRAIN_GAMES = False  # True: 정답이 없는 게임이 하나라도 있으면 학습 중단
INSTALL_LOCAL_WHEELS = False      # 이미 사용자가 설치했으면 False 그대로
WHEEL_DIR = None                  # 필요할 때만 연결한 wheel 폴더를 지정

os.environ.update(HF_HUB_OFFLINE='1', HF_DATASETS_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                  HF_HUB_DISABLE_TELEMETRY='1', PIP_NO_INDEX='1', PIP_DISABLE_PIP_VERSION_CHECK='1',
                  WANDB_MODE='disabled', USE_TF='0', USE_FLAX='0', USE_HUB_KERNELS='0',
                  TOKENIZERS_PARALLELISM='false', OMP_NUM_THREADS='2')
WORK.joinpath('kaggle').mkdir(parents=True, exist_ok=True)
WORK.joinpath('config').mkdir(exist_ok=True)
""")
    markdown(
        "## 2. 코드 내장 / 오프라인 환경 확인\n\n아래 코드는 노트북에 포함되어 있습니다. git clone·브라우저·학교 서버가 필요 없습니다. 도구 구현은 기존 실행기의 공개 픽셀 도구와 공식 입력 검증기입니다.\n"
    )
    files = {"runtime/submission/__init__.py": ""}
    for name in RUNTIME_FILES:
        files["runtime/" + name.replace("generalist-gaming-agent/", "")] = (
            ROOT / name
        ).read_text(encoding="utf-8")
    for name in [
        "kaggle/train_multigame.py",
        "kaggle/multigame_data.py",
        "kaggle/requirements.txt",
    ]:
        files[name] = (ROOT / name).read_text(encoding="utf-8")
    code(
        "SOURCES = "
        + repr(files)
        + "\nfor rel, content in SOURCES.items():\n    p = WORK / rel\n    p.parent.mkdir(parents=True, exist_ok=True)\n    p.write_text(content, encoding='utf-8')\nsys.path[:0] = [str(WORK/'runtime'), str(WORK/'kaggle')]\n"
    )
    code("""import importlib.metadata as metadata
if INSTALL_LOCAL_WHEELS:
    assert WHEEL_DIR and Path(WHEEL_DIR).is_dir(), '연결한 오프라인 wheel 폴더를 지정하세요.'
    subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-index', '--find-links', str(WHEEL_DIR),
                    '-r', str(WORK/'kaggle/requirements.txt')], check=True)
required = ['torch', 'transformers', 'peft', 'accelerate', 'bitsandbytes', 'safetensors', 'Pillow', 'numpy']
missing = []
for name in required:
    try: print(name, metadata.version(name))
    except metadata.PackageNotFoundError: missing.append(name)
assert not missing, f'오프라인 설치가 필요한 패키지: {missing}. 인터넷으로 설치하지 않습니다.'
print('HF offline:', os.environ['HF_HUB_OFFLINE'], '| pip no-index:', os.environ['PIP_NO_INDEX'])
""")
    markdown(
        "## 3. 폴더 / ZIP 자동 탐색 및 로컬 모델 확인\n\nZIP은 경로 탈출·심볼릭 링크·중복 항목·압축 해제 크기를 검사합니다. 폴더로 올라온 기존 bundle은 그대로 읽습니다. 모델은 네트워크 ID가 아닌 로컬 경로여야 합니다.\n"
    )
    code("""from multigame_data import find_data, input_roots, prepare, trainer
if not DATA_INPUTS:
    DATA_INPUTS = find_data(INPUT_ROOT)
    if not DATA_INPUTS:
        DATA_INPUTS = [p for p in INPUT_ROOT.rglob('*.zip') if 'bundle' in p.name.lower() or 'gga' in p.name.lower()]
assert DATA_INPUTS, 'bundle 폴더 또는 데이터 ZIP 경로를 DATA_INPUTS에 지정하세요.'
print('Data inputs:', *DATA_INPUTS, sep='\\n')
if MODEL_DIR is None:
    models = []
    for p in INPUT_ROOT.rglob('config.json'):
        try: v = json.loads(p.read_text())
        except (ValueError, OSError): continue
        if v.get('model_type') == 'qwen3_5' and v.get('text_config', {}).get('hidden_size') == 2560:
            if any(p.parent.glob('*.safetensors')) or (p.parent/'model.safetensors.index.json').exists(): models.append(p.parent)
    assert len(models) == 1, f'로컬 Qwen3.5-4B 후보: {models}. MODEL_DIR를 정확히 지정하세요.'
    MODEL_DIR = models[0]
MODEL_DIR = Path(MODEL_DIR).resolve()
assert MODEL_DIR.joinpath('config.json').is_file(), f'모델 config.json 누락: {MODEL_DIR}'
print('Offline model:', MODEL_DIR)
""")
    markdown(
        "## 4. 전 게임 자료 통합 + 도구 학습 자료\n\n현재 bundle의7게임을 모두 사용합니다. 자료를 더 연결하면 자동 병합·이미지/정답 중복 제거합니다. 공개 도구 호출은 실제 구현으로 검증하며, 리플레이를 native 성공으로 표시하지 않습니다. 이전 준비 폴더가 있으면 SHA를 검증해 재사용합니다. 입력·리플레이 설정을 바꿨으면 PREPARED를 새 경로로 바꾸세요.\n"
    )
    code("""recipe = {'inputs': [str(Path(p).resolve()) for p in DATA_INPUTS], 'add_tool_replays': ADD_TOOL_REPLAYS,
          'per_game': REPLAYS_PER_GAME, 'require_all': REQUIRE_ALL_15_TRAIN_GAMES,
          'sources_sha256': {k: __import__('hashlib').sha256(v.encode()).hexdigest() for k,v in SOURCES.items()}}
recipe_path = PREPARED/'preparation-recipe.json'
if PREPARED.joinpath('manifest.json').exists():
    trainer().load_data(PREPARED)
    assert recipe_path.exists() and json.loads(recipe_path.read_text()) == recipe, '준비 조건 변경: PREPARED를 새 폴더로 바꾸세요.'
    coverage = json.loads((PREPARED/'coverage.json').read_text())
else:
    coverage = prepare(DATA_INPUTS, PREPARED, cache=WORK/'zip-cache', add_replays=ADD_TOOL_REPLAYS,
                       per_game=REPLAYS_PER_GAME, require_all=REQUIRE_ALL_15_TRAIN_GAMES)
    recipe_path.write_text(json.dumps(recipe, indent=2))
print(json.dumps(coverage, ensure_ascii=False, indent=2))
if coverage['missing_games']: print('주의: 정답 자료가 없어 학습되지 않는 게임:', coverage['missing_games'])
if coverage['missing_host_tools']: print('도구 정답 누락:', coverage['missing_host_tools'])
""")
    markdown(
        "## 5. RTX Pro6000 / 학습 조건\n\n게임별 노출량을 같게 맞추며 각 게임의 모든 정답을 먼저 사용한 뒤 부족한 게임을 반복 표집합니다. response-token CE + KL이며 실제 게임 보상 PPO가 아닙니다. main/sub-agent는 같은 언어 LoRA를 사용합니다. GPU1/2장·BF16·NF4·8192 token 상한, 5업데이트마다 재개 가능한 저장을 사용합니다.\n"
    )
    cfg = json.loads(
        (ROOT / "config/kaggle_multigame_sft.json").read_text(encoding="utf-8")
    )
    code(
        "CFG = "
        + repr(cfg)
        + """
import torch
assert torch.cuda.is_available(), 'GPU를 활성화하세요.'
NPROC = min(USE_GPUS, torch.cuda.device_count())
assert NPROC in {1,2}
for i in range(NPROC):
    name = torch.cuda.get_device_name(i)
    print(i, name, torch.cuda.get_device_properties(i).total_memory/2**30, 'GiB')
    assert 'RTX PRO 6000' in name.upper(), f'다른 GPU가 할당됐습니다: {name}'
    print('CUDA smoke:', torch.ones(1, device=f'cuda:{i}').sum().item())
CFG.update(data_dir=str(PREPARED), model=str(MODEL_DIR), output_dir=str(OUTPUT))
CONFIG = WORK/'config/kaggle_multigame_sft.json'
CONFIG.write_text(json.dumps(CFG, indent=2))
SCRIPT = WORK/'kaggle/train_multigame.py'
ARGS = ['--config', str(CONFIG), '--model', str(MODEL_DIR), '--output-dir', str(OUTPUT), '--max-seconds', str(MAX_SECONDS)]
if MODE == 'fresh': ARGS += ['--fresh']
elif MODE == 'checkpoint':
    assert INITIAL_CHECKPOINT and REFERENCE_KIND == 'policy71', '학교 가중치와 정책71 경로가 필요합니다.'
    ARGS += ['--initial-checkpoint', str(INITIAL_CHECKPOINT)]
elif MODE == 'resume':
    assert RESUME_CHECKPOINT, '새 실행기가 저장한 전체 checkpoint 경로를 지정하세요.'
    ARGS += ['--resume', str(RESUME_CHECKPOINT)]
else: raise ValueError(MODE)
if REFERENCE_KIND == 'base': ARGS += ['--base-reference']
elif REFERENCE71: ARGS += ['--reference-checkpoint', str(REFERENCE71)]
elif MODE != 'resume': raise ValueError('정책71 실제 adapter를 연결하세요.')
subprocess.run([sys.executable, str(SCRIPT), *ARGS, '--check'], check=True)
values, _ = trainer().load_data(PREPARED)
schedule = trainer().curriculum_batches(values, CFG, 0)
print('Balanced samples per round:', sum(map(len,schedule)), '| optimizer batches:', len(schedule))
"""
    )
    markdown(
        "## 6. 오프라인 SFT 실행\n\n인터넷 OFF 유지. 예산/정상 신호 경계에서 저장하고, 강제 종료 시 마지막 주기 저장까지만 남을 수 있습니다. 실제 게임 점수 향상은 이 학습 loss로 판정하지 않습니다.\n"
    )
    code("""import shlex
cmd = ([sys.executable, '-m', 'torch.distributed.run', '--standalone', f'--nproc_per_node={NPROC}'] if NPROC > 1 else [sys.executable]) + [str(SCRIPT), *ARGS]
print(shlex.join(cmd))
with Path('/kaggle/working/gga-multigame-console.log').open('a') as log:
    process = subprocess.Popen(cmd, cwd=WORK, env=os.environ.copy(), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    try:
        for line in process.stdout:
            print(line, end=''); log.write(line); log.flush()
        code = process.wait()
    except KeyboardInterrupt:
        process.terminate(); raise
if code: raise RuntimeError(f'SFT 실패(exit={code}). 마지막 완전한 checkpoint와 로그를 확인하세요.')
""")
    markdown(
        "## 7. 저장 확인\n\nSave Version으로 `/kaggle/working/gga-multigame-sft` 출력을 보존하세요. 다음 세션에 이 출력과 같은 데이터·로컬 모델을 연결하고 MODE=`resume`으로 재개합니다. 원격1474의 optimizer 복구와는 다릅니다. coverage.json의 누락 게임은 정답 Dataset을 추가해야 학습할 수 있습니다.\n"
    )
    code("""for p in [OUTPUT/'status.json', OUTPUT/'latest.json']:
    if p.exists(): print(p.name, p.read_text())
print('Native successes / public tool rehearsals:', coverage['native_rows'], coverage['public_tool_replay_rows'])
print('학습 게임:', list(coverage['games']))
print('누락 게임:', coverage['missing_games'])
""")
    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "version": "3.11"},
            "accelerator": "gpu",
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    for i, cell in enumerate(cells):
        cell["id"] = "gga-offline-" + str(i)
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), "offline notebook cell", "exec")
    dest = (
        ROOT
        / "archive/2026-12-22/kaggle/multigame_tools_offline_rtx_pro_6000.ipynb"
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(
        json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "notebook": str(dest),
                "cells": len(cells),
                "bytes": dest.stat().st_size,
                "internet": "off",
                "default_install": False,
            }
        )
    )


if __name__ == "__main__":
    build()
