"""Build a self-contained offline diagnostic notebook from shared setup cells."""

import copy
import json

from scripts.build_game_pipeline import ROOT, notebook


def build():
    source = json.loads(notebook().read_text(encoding="utf-8"))

    def select(prefix):
        return copy.deepcopy(
            next(c for c in source["cells"] if "".join(c["source"]).startswith(prefix))
        )

    def cell(kind, text):
        value = {
            "cell_type": kind,
            "metadata": {},
            "source": text.splitlines(keepends=True),
        }
        if kind == "code":
            compile(text, "harness notebook cell", "exec")
            value.update(execution_count=None, outputs=[])
        return value

    cells = [
        cell(
            "markdown",
            """# 모델 실행 하네스: 화면 → 모델 → main/sub-agent·도구 → 게임 입력

학습 전에 모델과 실행기의 연결을 검사합니다. **이 노트북은 학습하지 않습니다.**

- 기본은 기존 체크포인트로 Mines/Pong/Tower의 조회→입력 경로를 짧게 확인합니다. 필요하면 같은 화면·시드·예산으로 프롬프트 A/B도 선택할 수 있습니다.
- 원문 응답, 실제 프롬프트, 종료 이유, JSON 파싱 오류, 역할/도구 실행 trace, fallback 원인을 저장합니다.
- 짧은 실제 게임 입력으로 입력 수락·화면 변화·시작 여부를 따로 검사합니다. 가중치와 optimizer가 변하지 않았는지 확인합니다.
- fixed-step 진단이므로 공식 Kaggle 실시간 점수나 모델 능력 개선의 증거가 아닙니다. 생성된 답을 자동으로 SFT 정답으로 취급하지 않습니다.

Internet OFF, 기존 game-runtime·bitsandbytes·Playwright·시스템 라이브러리·로컬 Qwen Input을 그대로 사용합니다. SFT 데이터 Input은 필수가 아닙니다.
기존 학습 프로세스를 먼저 종료해 GPU를 비우세요. INITIAL_CHECKPOINT=None이면 fresh adapter 검사이며, 기존 학습 모델을 검사하려면 실제 checkpoints/bootstrap 또는 sft-final 경로를 지정하세요.
""",
        )
    ]
    setup = select("from pathlib import Path")
    text = "".join(setup["source"])
    text = text.replace(
        "/kaggle/working/gga-cycle", "/kaggle/working/gga-model-harness"
    )
    text = text.replace(
        "/kaggle/working/gga-sft-results", "/kaggle/working/gga-harness-results"
    )
    text = text.replace("TRAINING_STAGE = 'sft_eval'", "TRAINING_STAGE = 'ppo'")
    text = text.replace("SFT_EPOCHS = 2", "SFT_EPOCHS = 0")
    text += """
# Fixed observation A/B and short actual input checks; no training.
HARNESS_GAMES = ['general_mines_v1','general_pong_v1','general_tower_v2']
HARNESS_SEEDS = [1786001]
PROMPT_VARIANTS = ['baseline'] # current agent harness; add action_first_v1 for optional prompt A/B
HARNESS_MODE = 'play' # current checkpoint, actual inputs; snapshot/both also supported
HARNESS_DECISIONS = 12
HARNESS_TOKENS = 256 # identical for both prompt variants
HARNESS_MAX_CALLS = 3
HARNESS_MAX_SECONDS = 600
SFT_DATA = WORK/'unused-data'
"""
    setup["source"] = text.splitlines(keepends=True)
    cells += [
        setup,
        select("SOURCES ="),
        select("## 준비:"),
        select("CHROMIUM_SYSTEM_LIBS ="),
        select("CFG ="),
    ]
    cells.append(
        cell(
            "markdown",
            """## 실행

기존 report 폴더는 덮어쓰지 않습니다. 재실행하려면 OUTPUT을 새 경로로 지정하세요. 두 프롬프트의 tokens·temperature·내부 호출 수·시드는 동일합니다. snapshot은 같은 Observation을 재사용하며 게임 입력을 보내지 않습니다. play는 게임을 같은 seed로 초기화하고 실제 입력을 실행합니다. 시작 화면 SHA가 달라진 비교는 report.json에 표시됩니다.

`HARNESS_STEP ... fallback ...`이면 calls.jsonl에서 finish_reason·parse_error·raw response를 확인하세요. main은 return할 수 없으며, 미완성 JSON이나 잘못된 좌표/도구를 정답으로 보정하지 않습니다.
""",
        )
    )
    cells.append(
        cell(
            "code",
            """import shlex
cmd=[sys.executable,str(CONTROL/'model_harness.py'),'--config',str(CONFIG),'--runtime',str(RUNTIME),
     '--out',str(OUTPUT),'--games',*HARNESS_GAMES,'--seeds',*map(str,HARNESS_SEEDS),
     '--variants',*PROMPT_VARIANTS,'--mode',HARNESS_MODE,'--decisions',str(HARNESS_DECISIONS),
     '--tokens',str(HARNESS_TOKENS),'--max-calls',str(HARNESS_MAX_CALLS),'--max-seconds',str(HARNESS_MAX_SECONDS)]
print(shlex.join(cmd))
with (WORK/'model-harness-console.log').open('a') as log:
    p=subprocess.Popen(cmd,cwd=CONTROL,env=os.environ.copy(),stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
    try:
        for line in p.stdout: print(line,end='');log.write(line);log.flush()
        code=p.wait()
    except KeyboardInterrupt:
        p.terminate();raise
if code: raise RuntimeError(f'harness failed: {code}; inspect retained logs/report')
""",
        )
    )
    cells.append(
        cell(
            "code",
            """from IPython.display import display,FileLink
if (OUTPUT/'report.md').exists(): print((OUTPUT/'report.md').read_text())
if (OUTPUT/'report.html').exists(): display(FileLink(str(OUTPUT/'report.html')))
if (OUTPUT/'report.json').exists():
    result=json.loads((OUTPUT/'report.json').read_text())
    print('status:',result.get('status'),'weights_unchanged:',result.get('weights_unchanged'))
    print('pairs:',result['pairs'])
""",
        )
    )
    cells.append(
        cell(
            "markdown",
            """## 결과를 읽는 순서

1. JSON 실패/length/열린 thinking block: 모델 원문과 prompt_suffix 확인. 토큰 예산과 template부터 점검.
2. JSON은 정상인데 fallback: main의 return, 존재하지 않는 도구, 좌표·파라미터, 호출 한도 확인.
3. 실행은 수락됐지만 시작 실패/화면 변화 없음: 공개 조작법과 시작 버튼·입력 지속시간 확인.
4. 짧은 진단을 통과한 뒤 game_learning_pipeline.ipynb로 SFT와 긴 실제 게임 평가 진행.

프롬프트 후보가 좋아졌다는 판단은 실제 모델 결과를 보고 내립니다. CPU fixture 검증은 모델 성능 검증이 아닙니다. Save Version으로 gga-harness-results 전체와 콘솔 로그를 보존하세요.
""",
        )
    )
    for i, value in enumerate(cells):
        value["id"] = "model-harness-" + str(i)
    source["cells"] = cells
    dest = ROOT / "kaggle/model_execution_harness.ipynb"
    dest.write_text(
        json.dumps(source, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    return dest


if __name__ == "__main__":
    print(build())
