# Generalist-Gaming-Agent

Kaggle Generalist Gaming Agent 대회를 위한 게임 에이전트와 학습 기반 코드입니다.
LLM/VLM 행동 인터페이스, 공개 게임 4개의 로컬 점수 판독기, 외부 웹 게임 등록,
화면·행동·보상 수집 및 월드 모델용 시퀀스 로더를 제공합니다.
저장 데이터로 학습하는 offline 학습기와 경험을 모으며 갱신하는 online 학습기도 포함합니다.

## 폴더 구성

```text
external_games/             # 외부에서 모은 게임 원본·웹 빌드·출처·판독기
generalist-gaming-agent/    # 공식 대회 데이터와 실행 코드
submission/                # LLM/VLM 행동 인터페이스와 제출 에이전트
training/                  # 점수 판독기·게임 등록·학습 환경·데이터 수집
data/games/                # 등록 후 해시를 고정한 외부 게임 복사본 (자동 생성)
data/trajectories/          # 수집한 화면·행동·보상 데이터 (자동 생성)
examples/tiny_runner/      # 외부 게임 등록을 검증하는 작은 예제
docs/training.md           # 학습 기반 상세 사용법
tests/                     # 인터페이스·수집·브라우저 통합 테스트
```

공식 대회 파일은 그대로 두고 `submission/`, `training/`에서 구현합니다.

## 준비

Python 3.11 이상에서 저장소 루트 기준으로 실행합니다.

```powershell
uv sync --locked
uv run python -m playwright install chromium
uv run python -m training list
```

## 외부 게임 모으기

가져온 게임은 **`external_games/<게임명>/`** 아래에 모으면 됩니다.
웹 빌드와 점수 판독기를 다음처럼 두세요.

```text
external_games/my_game/
  web_build/       # index.html과 실행에 필요한 JS/WASM/이미지 등
  reader.js        # 현재 점수·게임 상태를 반환하는 판독기
  SOURCE.md        # 원본 URL, 버전/커밋, 라이선스, 조작법
  LICENSE          # 원본 라이선스 파일
```

게임 원본과 생성 데이터는 기본적으로 Git에서 제외하고 폴더 안내만 추적합니다.
등록할 때 빌드를 `data/games/`로 복사하고 출처·파일 해시·분할을 저장합니다.

```powershell
uv run python -m training import --source external_games/my_game/web_build --id my_game_v1 --reader external_games/my_game/reader.js --description "Game objective" --controls "Arrow keys" --license MIT --source-url "https://example.org/my-game" --reference 100 --family my_game --split train
```

`--license`, `--reference`, 설명·조작법은 실제 게임에 맞게 지정합니다.
관련 버전은 같은 `--family`로 묶어 학습/검증 분할에 섞이지 않게 합니다.
판독기 형식과 ZIP 다운로드 방법은 [상세 사용법](docs/training.md)을 참고하세요.

## 학습 데이터 수집

```powershell
uv run python -m training collect --games off_line --agent random --seconds 30
uv run python -m training collect --games train --agent random --episodes 2 --seconds 30
uv run python -m training check-dataset data/trajectories
```

`--games train`은 외부 게임을 등록한 뒤 사용할 수 있습니다. 화면·행동·입력 스케줄·
점수 변화량·종료 신호가 저장됩니다. 학습 환경은 호출 사이에 정지하는 fixed-step
방식이며, 대회 실시간 성능은 공식 하네스로 별도 평가합니다.
로컬 점수 판독기는 비공개 공식 판독기와 별도로 구현했습니다.

자세한 API와 시퀀스 로더 사용법: [학습 기반 사용법](docs/training.md).

## Offline / online 학습

학습 의존성을 추가로 설치합니다. 기본 PyTorch 빌드는 CPU용입니다.

```powershell
uv sync --extra learn --locked
```

offline 학습은 저장한 `train` split의 경험으로 가중치를 갱신합니다.
online 학습은 같은 모델을 브라우저 환경·replay buffer에 연결합니다.

```powershell
# 저장 데이터로 학습
uv run --extra learn python -m training train-offline --data data/trajectories --updates 1000 --output runs/offline

# 외부 게임을 플레이하며 이어 학습 (등록된 train 게임 필요)
uv run --extra learn python -m training train-online --games train --resume runs/offline/latest.pt --steps 10000 --output runs/online

# 저장한 정책을 갱신 없이 평가 (등록된 validation 게임 필요)
uv run --extra learn python -m training evaluate --checkpoint runs/online/latest.pt --games validation --output runs/evaluation
```

공개 게임 데이터로 시험하려면 수집 시 `--games off_line`, offline 학습 시
`--split sample`, online 학습·평가 시 `--games off_line`을 사용합니다.
학습 결과에는 `latest.pt`, `actions.json`, `metrics.jsonl`, `summary.json`이 생성됩니다.

현재 학습기는 **이산 행동 기반 IQL 정책·가치망 + 잠재 상태 예측 보조 학습**입니다.
2개 관측의 화면과 조작 상태를 입력으로 작은 CNN을 학습하며, 정책 갱신에는 실제 경험을
사용합니다. 월드 모델은 다음 잠재 상태·화면·보상·종료를 예측합니다.
학습 명령·설정·재개와 행동 어휘의 범위는 [학습기 사용법](docs/learning.md)에 정리했습니다.

## LLM 에이전트 실행

이미지를 받을 수 있는 로컬 Chat Completions 호환 모델 서버를 먼저 실행합니다.
서버 모델 이름과 주소를 설정한 뒤, 저장소 루트에서 아래 명령을 실행하세요.
별도 Python 클라이언트 패키지는 필요하지 않으며 게임 실행 의존성은 공식 하네스가 요구합니다.

```powershell
$env:GGA_LLM_MODEL = "your-served-vision-model"
$env:GGA_LLM_BASE_URL = "http://127.0.0.1:8000/v1"
Set-Location generalist-gaming-agent
python -m gga.runner --game off_line --agent ../submission/agent.py --minutes 1
```

로컬 학습 환경에 연결할 때는 저장소 루트에서 다음과 같이 실행합니다.

```powershell
uv run python -m training collect --games off_line --agent llm --seconds 30
```

번들 Chromium은 Linux용입니다. Windows에서 게임을 실행하려면 공식 하네스에
필요한 Playwright 및 Windows용 Chromium을 별도로 준비하거나, Linux 환경을 사용하세요.
모델 이름을 지정하지 않으면 초기화 시 오류를 표시합니다.
서버 실행과 모델 다운로드는 이 인터페이스가 수행하지 않습니다.

## 동작

- 게임 설명·조작법, 화면, 실제 입력 상태, 직전 입력 결과를 모델에 전달합니다.
- 최근 프레임은 기본 2장으로 제한하고 원본 크기를 유지합니다. 좌표는 원본 화면 픽셀입니다.
- 모델 응답은 다음 JSON 한 개입니다. 선택 가능한 도구와 인자 스키마도 프롬프트에 포함됩니다.

```json
{
  "tool": "sequence",
  "params": {
    "steps": [
      {"keys": ["ArrowRight"], "duration_ms": 200},
      {"keys": [], "buttons": [], "duration_ms": 0}
    ]
  },
  "memory": "오른쪽으로 이동 중. 다음 관측에서 장애물 확인.",
  "lesson": "생각하는 동안에도 게임이 진행되므로 짧은 행동 후 재관측한다."
}
```

`memory`는 최대 2,000자로 현재 게임 안에서 유지합니다. 생략하면 기존 내용을
유지하고 새 게임에서는 초기화합니다. 선택적 `lesson`은 최대 500자씩 4개를 게임 간
유지합니다. 최근 행동 요청은 6개까지만 보관하며, 실행 성공 여부는 항상
하네스의 `last_action`, `held`, `program`을 기준으로 판단합니다.

응답은 공식 `gga.protocol.validate`로 좌표·키·시퀀스·지속 시간을 검증합니다.
실제 적용 시점의 키 상태에 따른 거부는 다음 관측에서 확인합니다.
잘못된 응답이나 서버 오류에는 `skip`을 반환하고 메타데이터에 오류와 지연 시간을
기록합니다. `skip`은 현재 실행 중인 입력을 유지합니다.

현재는 동기식 기준 구현으로, 매 관측마다 모델을 한 번 호출합니다.
백그라운드 전략 모듈과 빠른 제어기는 아직 포함하지 않습니다.

## 설정

| 환경 변수 | 기본값 | 설명 |
|---|---|---|
| `GGA_LLM_MODEL` | 필수 | 서버가 제공하는 비전 모델 이름 |
| `GGA_LLM_BASE_URL` | `http://127.0.0.1:8000/v1` | API 기본 주소 |
| `GGA_LLM_API_KEY` | 없음 | 서버가 인증을 요구할 때 사용 |
| `GGA_LLM_TIMEOUT_S` | `3` | 소켓 연결·읽기 타임아웃, 최대 30초 |
| `GGA_LLM_MAX_TOKENS` | `512` | 출력 토큰 상한 |
| `GGA_LLM_MAX_IMAGES` | `2` | 요청당 화면 수, 1~4장 |
| `GGA_LLM_RESPONSE_MODE` | `json` | `json` 또는 네이티브 함수 호출 `tools` |

재시도는 하지 않습니다. 소켓 타임아웃은 요청 전체의 엄격한 시간 제한이 아니므로,
서버도 출력·처리 시간을 제한하고 대회 하네스의 90초 제한보다 일찍 반환하도록 구성하세요.
`tools` 모드는 서버/모델의 도구 호출 지원 및 파서 설정이 필요합니다.
이미지 수 제한 역시 서버에서 설정한 멀티모달 한도와 맞춰야 합니다.
참고: [vLLM 멀티모달 입력](https://docs.vllm.ai/en/latest/features/multimodal_inputs/).

Kaggle 제출 시 `submission/agent.py`, `submission/llm_interface.py` 두 파일을
`/kaggle/working/`에 함께 복사하고, 오프라인에서 로컬 모델 서버를 먼저 준비하세요.
실제 대회 실행은 제공된 추론 서버와 제출 노트북 절차를 사용합니다.

## 검증

저장소 루트에서 모델이나 GPU 없이 인터페이스 테스트를 실행할 수 있습니다.

```powershell
uv run python -m unittest discover -s tests -v
```

실제 Chromium 통합 테스트는 `GGA_RUN_BROWSER_TESTS=1`로 활성화합니다.

다른 추론 엔진을 연결하려면 `complete(request) -> Chat Completions 응답 dict`를
구현하고 `Agent(backend=..., config=LLMConfig(model="..."))`로 주입하면 됩니다.
