# 점수 판독과 외부 게임 학습 기반

공식 대회 파일을 수정하지 않고 `training/`에서 로컬 학습 환경을 제공합니다.
현재 대상은 로컬에서 실행 가능한 HTML5/JavaScript/WebAssembly 게임입니다.
네이티브 실행 파일·ROM·Unity 프로젝트의 빌드 자동화는 포함하지 않습니다.

## 준비

저장소 루트에서 실행합니다. Python 3.11 이상이 필요하며 현재 Windows/Python 3.13에서
실제 Chromium으로 검증했습니다. `uv.lock`으로 Python 의존성을 고정합니다.

```powershell
uv sync --locked
uv run python -m playwright install chromium
uv run python -m training list
```

대회 데이터 폴더가 다른 위치라면 `GGA_HARNESS_ROOT`를 지정하세요.
브라우저 설치는 각 실행 머신에서 한 번 필요합니다. Linux에서 시스템 라이브러리가
필요하면 Playwright의 `install --with-deps chromium`을 사용합니다.

## 로컬 점수 판독기

| 게임 | 판독 대상 | 종료 신호 |
|---|---|---|
| Off Line | 실제 `floor(score / 10)` | `g.state === end` |
| Blarglike | `global.gmlplayer_score` | 메인 게임에서 배터리 0 |
| Asteroid Capitalist | 실제 `x.score` | 플레이 시작 후 월드가 종료됨 |
| Cavebots | 시뮬레이션의 진화량 / 난이도별 진화율 | 코어 소멸 또는 승리 |

Cavebots 승리는 600점으로 기록합니다. 판독기는 메뉴·로딩·플레이·종료·판독 불가를
구분합니다. Cavebots는 고정된 Go/WASM 빌드의 `Runner.Update` 수신자 포인터를
새로운 읽기용 전역으로 노출하고 실제 월드 메모리를 판독합니다. 기존 함수·전역의
인덱스와 게임 값은 유지합니다. 레이아웃 검증에 실패하면 점수를 추측하지 않습니다.
레이아웃 해석 근거는 upstream의
[Runner](https://github.com/quasilyte/cavebots-game/blob/master/battle/runner.go)와
[worldState](https://github.com/quasilyte/cavebots-game/blob/master/battle/world_state.go)이며,
실제 지원 범위는 코드에 고정된 SHA-256 빌드뿐입니다.

모든 공개 게임 자산은 제공된 해시와 대조한 뒤 메모리에서만 계측합니다.
원본 게임 파일과 `assets.sha256`은 변경하지 않습니다. 공개 Asteroid 빌드에는 CSS
확대율과 Phaser 입력 좌표가 어긋나는 문제가 있어, 로딩 후 입력 배율을 한 번 갱신합니다.

이 구현은 **독립적인 로컬 학습용 판독기**입니다. 비공개 공식 판독기와의 일치나
동일한 공식 점수를 보장하지 않습니다. 기존 `gga.runner`에 전역으로 주입하지 않으며,
로컬 점수는 아래 `training` 환경에서 사용할 수 있습니다.

## 공개 게임에서 데이터 수집

```powershell
uv run python -m training collect --games off_line --agent random --episodes 2 --seconds 30 --seed 42
uv run python -m training collect --games sample --agent random --episodes 1 --seconds 30
uv run python -m training check-dataset data/trajectories
```

`--agent llm`이면 기존 LLM 인터페이스를 사용합니다. 로컬 비전 모델 서버를 준비하고
README의 `GGA_LLM_MODEL`, `GGA_LLM_BASE_URL`을 설정하세요. `--agent path/to/agent.py`로
사용자 정책도 연결합니다. 기본 랜덤 정책에는 공개 샘플의 메뉴를 여는 조작이 들어 있습니다.
정책 성능을 위한 기준이 아니라 데이터 수집 연결 확인용입니다.

한 에피소드의 출력은 다음과 같습니다.

```text
data/trajectories/<game>_<seed>_<episode>/
  episode.json          # 출처, 빌드 해시, split, seed, 정책, 완료 상태
  transitions.jsonl     # 관측 → 요청 행동 → 실제 입력 결과 → 다음 관측
  frames/000000.jpg     # 원본 화면
  frames/000001.jpg
```

각 전이에는 원본 화면 해시, 이전/다음 프레임 번호, 입력이 적용된 프레임,
실제 키·버튼 유지 상태, 현재 원시 점수, 에피소드 최고 점수의 정규화 값,
보상·유효성 마스크, `terminated`·`truncated`가 기록됩니다.
`accepted_frame`은 요청을 받은 프레임, `applied_frame`은 첫 입력이 예약된 프레임입니다.
같은 프레임의 재누름·해제 충돌로 입력이 늦어지면 차이가 나며, `action_schedule`에
전체 입력 상태와 시작·종료 프레임이 보존됩니다. 입력을 바꾸지 않는 `skip`은
`applied_frame=null`입니다.
점수·내부 상태는 학습 결과의 `info`에만 있으며, 정책의 `Observation`에는 넣지 않습니다.

보상은 **현재 원시 점수의 차이**입니다. 감소도 음수 보상으로 보존하며 최소화 지표는
부호를 바꿉니다. 첫 유효 판독, 메뉴, 판독 실패 또는 판독이 끊긴 직후에는
`reward=None`, `reward_valid=false`로 표시합니다. 판독 실패를 0점으로 바꾸지 않습니다.

환경은 호출 사이에 정지하는 **fixed-step 학습 모드**입니다. 기본적으로 행동을 현재
프레임에 적용하고 4프레임(0.2 게임초)을 진행해 다음 관측을 반환합니다.
모델 추론 시간 동안 게임이 진행되는 대회 실행 모드와 구분해야 합니다.
정책의 실시간 성능 검증에는 공식 대회 하네스를 사용하세요. 저장된 `mode`로 두 종류를 구분합니다.
현재 수집은 단일 프로세스이며 여러 수집 명령에 서로 다른 출력 경로·시드를 주어 분산할 수 있습니다.

## 외부 게임 등록

먼저 자체 포함된 웹 빌드 디렉터리와 점수 판독 JavaScript를 준비합니다.
다음 예제는 저장소에 포함된 작은 검증용 게임을 외부 게임과 동일한 절차로 등록합니다.

```powershell
uv run python -m training import --source examples/tiny_runner/game --id tiny_runner_v1 --entry index.html --reader examples/tiny_runner/reader.js --description "Collect 20 points" --controls "Hold ArrowRight" --license MIT --width 320 --height 240 --reference 20 --family tiny_runner --split train
uv run python -m training collect --games tiny_runner_v1 --seconds 10 --episodes 2
uv run python -m training collect --games train --seconds 30
```

실제 외부 게임도 `--source`에 압축 해제한 웹 빌드를 지정하면 됩니다.
파일은 `data/games/<id>/assets/`로 복사됩니다. 각 파일과 판독기의 SHA-256,
원본 URL(`--source-url`), 라이선스, 게임 설명·조작법·화면 크기를 저장합니다.
실행 시 파일 무결성을 다시 검사하며, 변경한 버전은 새 ID로 등록합니다.
인터넷에 의존하는 빌드는 필요한 자원을 로컬에 포함시켜야 합니다.

게임 URL이 ZIP 파일이면 다음 명령으로 먼저 가져올 수 있습니다.

```powershell
uv run python -m training fetch --url https://example.org/game.zip --sha256 <archive-sha256> --output data/downloads/my_game
```

다운로드는 명시된 HTTPS URL과 SHA-256을 사용하며 크기·압축 해제 경로를 검사합니다.
사이트 페이지에서 게임 파일을 자동 추출하거나 로그인하는 기능은 포함하지 않습니다.

`--split train|validation|test`로 게임 단위 분할을 지정합니다. 동일한 자산이나 동일한
`--family`의 버전을 여러 split에 넣는 것은 거부합니다. 관련 게임·리메이크·다른 빌드도
같은 family로 등록하세요. 공개 대회 샘플은 별도의 `sample` split로 표시합니다.

## 외부 점수 판독기 작성

`--reader` 파일은 함수 **본문**입니다. 매번 게임 페이지 안에서 호출되므로 전역 게임 상태나
DOM에서 현재 점수와 종료 여부를 읽어 반환합니다. 다음 코드는 형식 예시입니다.

```javascript
const game = globalThis.myGame;
if (!game) return {state: "loading", value: 0};
if (game.inMenu) return {state: "menu", value: 0};
return {
  state: game.finished ? "terminal" : "playing",
  value: game.score,
  details: {health: game.health}
};
```

`value`는 유한한 숫자여야 합니다. 읽을 수 없으면
`{state: "unavailable", value: null, reason: "..."}`을 반환합니다.
최고 기록·브라우저 저장소의 과거 점수 대신 현재 실행의 점수를 읽으세요.
게임 상태를 변경하는 코드는 판독기에 넣지 않습니다. 판독기는 프레임마다 관측되어
짧게 나타나는 점수 최고치도 보관하며, 보상은 현재 점수로 계산합니다.
리더를 페이지에 주입하는 것은 신뢰된 로컬 학습 측에서만 수행합니다.

## Python 환경과 학습 시퀀스

```python
from pathlib import Path

from training.env import BrowserEnv
from training.dataset import iter_sequences
from gga.protocol import Action

with BrowserEnv("off_line", max_seconds=30, seed=42) as env:
    result = env.reset()
    result = env.step(Action("press_key", {"key": "Space"}))
    # result.observation / reward / terminated / truncated / info

for sequence in iter_sequences(
    root=Path("data/trajectories"),
    length=16, stride=8, split="train", load_images=True,
):
    images = sequence["images"]           # 17개 JPEG bytes
    transitions = sequence["transitions"] # 16개 행동·보상 전이
    reward_mask = sequence["reward_valid"]
    accepted_mask = sequence["action_accepted"]
```

로더는 에피소드 경계를 넘지 않는 연속 창을 스트리밍합니다. 미완료·실패 에피소드는
제외하고, 프레임 해시와 관측 연결·전이 개수를 검증합니다. `load_images=False`가
기본이며 이 경우 검증한 절대 이미지 경로를 반환합니다. 종료 후에는 환경을 `reset()`해야 합니다.
이 로더에 연결된 offline/online 최적화 루프와 체크포인트 사용법은
[학습기 사용법](learning.md)을 참고하세요.

## 검증

```powershell
uv run python -m unittest discover -s tests -v
$env:GGA_RUN_BROWSER_TESTS = "1"
uv run python -m unittest discover -s tests -v
```

브라우저 테스트는 공개 게임 4개의 실제 메뉴→플레이와 점수 판독,
실제 사망에 따른 종료, 외부 게임 가져오기→보상→종료→데이터 로딩을 확인합니다.
일반 테스트는 잘못된 자산·판독기, split 중복, 잘못된 압축 경로, 보상 결측과 감소,
손상된 이미지 및 에피소드 경계 처리를 검증합니다.
