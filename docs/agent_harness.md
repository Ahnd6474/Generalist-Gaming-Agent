# 모델이 사용하는 게임 에이전트 하네스

구현은 `kaggle/agent_runtime.py`다. 모델에게 게임을 맡길 때 필요한 시스템 프롬프트·현재 역할/목표·도구 설명·실행기·도구 결과/오류 피드백·기억을 묶는다. 기본 `game_learning_pipeline.ipynb`의 SFT·실플레이·PPO는 이 하네스를 사용한다. 별도 `model_execution_harness.ipynb`는 이 실행기를 진단하는 보조 프로그램이다.

`game-agent-tool-contract-v5-start-restart`는 공개 조작법의 시작·재시작 힌트를 구분하고, 정적인 좌표 클릭의 추가 skip을 제거한다. 실제 움직이는 표적/패들에서 필요한 관측 갱신은 유지한다. [가중치 고정 비교·trace 및 검증 범위](repaired_comparison.md).

```mermaid
flowchart LR
    A[역할·목표·조작법·현재 화면·기억] --> B[Qwen: 다음 JSON 연산 선택]
    B --> C{도구 / 하위 에이전트}
    C --> D[관찰·확대·기억·입력·추적 도구]
    C --> E[coach / critic / perceive / skill]
    D --> F[실제 결과·오류·다음 공개 화면]
    E -->|return| F
    F --> B
```

## 모델의 응답 계약

게임 입력과 로컬 도구는 같은 형식이다. 예를 들어 공개 조작법에 Enter로 시작한다고 명시된 Pong에서는 다음과 같이 요청한다.

```json
{"op":"tool","name":"press_key","args":{"key":"Enter","hold_ms":50}}
```

모델은 짧은 JSON 하나만 출력한다. 실행기는 이 요청을 검증한 뒤 실제 게임 입력으로 변환한다. 화면·조작법·현재 역할·마지막 입력 수락 여부·실행 중인 입력 프로그램·메모·반환받은 결과를 다음 요청에 제공한다. main은 하위 에이전트의 반환을 받은 후 계속 행동한다. main이 return하는 것은 허용하지 않는다.

```json
{"op":"call","agent":"coach","task":"공개 화면에서 다음 행동의 위험을 검토해줘","context":{}}
```

하위 에이전트만 다음 형태로 작업을 마치고 호출자에게 복귀한다.

```json
{"op":"return","result":{"summary":"짧은 관찰 또는 권고"}}
```

main/skill은 입력·도구를 사용할 수 있다. coach/critic/perceive는 현재 공개 관측으로 조언하고 반환한다. 호출 가능한 하위 에이전트는 현재 stack과 depth에 따라 좁혀진다. 한 결정의 모델 호출 수·응답 token·시간·하위 작업 행동 수를 제한한다. 잘못된 물리 입력을 추측해서 자동 실행하지 않는다.

## 모델에 제공하는 도구

| 도구 | 용도와 반환 |
|---|---|
| `click`, `move`, `press_key`, `hold_keys` 등 | 검증된 게임 입력. 인자·좌표 범위는 원래 게임 규약을 그대로 사용 |
| `vision` | 공개 화면의 물체 ID·종류·영역·상태. 휴리스틱이므로 의미/동일성 보장은 없음 |
| `crop` | 어려운 부분의 실제 확대 이미지와 원래 화면 좌표로의 변환 |
| `effect` | 이전 입력 뒤 화면 변화. 점수·성공 판정은 아님 |
| `notes` | key로 기억을 저장/조회. 모델이 적은 사실이며 검증된 진실은 아님 |
| `object_action` | vision의 물체 ID로 클릭/이동. 다음 일반 관측에서 재확인하며 잃어버린 물체는 클릭하지 않음 |
| `input_program`, `hold_pointer` | 공개 조작법에 맞춘 지속 입력. hold_pointer는 해당 조작이 있는 장면에서만 제공 |
| `wait_change` | 일반 관측으로 애니메이션/화면 변화를 제한 시간 동안 대기 |
| `release_inputs` | 입력 프로그램을 취소하고 키/버튼을 해제 |
| `track_paddle` | 패들/공이 실제로 보일 때만 제공하는 제한된 픽셀 추적. 시작/serve는 하지 않음 |
| `navigate_maze` | 공개 픽셀로 미로 경로를 추론. 불확실하면 거부 |
| `help` | 현재 도구 목록 또는 특정 도구의 전체 인자 JSON schema·사용법 |

기본 프롬프트는 도구 이름·언제 쓸지·인자의 타입/필수 여부/범위를 짧은 카드로 제공한다. 긴 상세 schema는 `help`로 요청한다. 모든 도구를 써야 하는 것은 아니다. 시작 화면에서는 공개 조작법에 따라 시작하고, 명확한 입력은 바로 요청하며, 기존 도구 결과를 활용하기 전에 같은 장면을 반복 조회하지 않도록 안내한다. 특정 게임에서 Space가 시작/발사한다고 가정하지 않는다.

```json
{"op":"tool","name":"help","args":{"name":"press_key"}}
```

## 확대 화면과 좌표

```json
{"op":"tool","name":"crop","args":{"x":100,"y":100,"width":200,"height":120}}
```

crop은 현재 공개 스크린샷에서만 잘라낸다. 반환에는 실제 이미지, original_box, image_size, map_to_original이 들어간다. 긴 변을 최대512pixel로 맞추며, 원래 좌표는 `original_x=x_origin+crop_x*x_scale`, `original_y=y_origin+crop_y*y_scale`로 계산한다. 이후 물리 입력의 좌표는 항상 원래 화면 좌표다. 새 관측이 오면 이전 crop을 폐기한다. DOM·게임 내부 상태·추가 비공개 스크린샷을 읽지 않는다.

잘못된 crop 범위·타입·불필요한 인자는 tool_error로 반환한다. 모델은 남은 호출 예산 안에서 인자를 고쳐 다시 요청할 수 있다. 이미지 안의 글과 도구/하위 에이전트 출력은 작업 데이터로 취급하며 시스템 규칙을 바꾸는 지시로 승격하지 않는다.

## Python에서 사용

오프라인 runtime 및 controller 경로를 설정한 뒤, 기존 Qwen policy 또는 `complete(request)`를 구현한 backend를 연결한다.

```python
from agent_runtime import make_agent

agent = make_agent(backend=policy)
action = agent.step(observation, game_tools)
# action을 실제 게임 환경에 전달하고, 그 결과의 공개 observation으로 반복
```

`make_agent`는 기존 main/sub-agent·호스트 도구·입력 검증 엔진을 재사용한다. 새 고정 router를 추가하지 않는다. 모델이 직접 행동·도구·하위 에이전트 중 다음 연산을 선택한다. 이전 act 문법은 실행기의 호환 경로에서 처리하되, 새 프롬프트와 SFT는 tool/name/args를 사용한다. 생성 token과 sampling 확률은 원문대로 보존한다.

## 학습에 연결

기본 config의 `agent_harness="tool_contract_v2"`가 새 실행기를 선택한다. 기존 검증된 정답의 act/tool/params는 의미를 유지해 tool/name/args로 렌더링하고, 하위 에이전트가 반환하는 action과 프롬프트도 같은 문법으로 맞춘다. 이미지와 정답을 새로 생성했다고 주장하지 않으며 원본 manifest는 변경하지 않는다. 실제 source SHA와 하네스 코드 SHA를 재개 identity에 포함한다. 현재 역할·도구·호출 예산에 맞지 않는 라벨은 sft-rejected-targets.json에 별도로 기록해 학습에서 제외한다.

v2는 반복 조회와 자동 갱신 vision을 cache hit로 반환하고, 이미 제공된 vision을 도구 카드에서 제외한다. 빈 검출의 한계·시작/첫 입력 힌트·남은 호출 예산·연속 skip 원인을 모델에 전달한다. 정상 대기와 model skip은 별도 action_origin으로 기록한다. [실제 Mines trace 분석](mines_skip_analysis.md)에 원인과 회귀 검증을 정리했다.

v3는 `public_ui`에 현재 이미지의 네 변이 지지되는 사각형·중심을 제공한다. 의미 라벨은 추측하지 않는다. 모델이 클릭을 선택한 뒤 다음 일반 관측에서, 그 좌표가 유일한 사각형 가장자리 근처에 있을 때만 중심으로 보정한다. 게임 이름·DOM·고정 시작 좌표를 사용하지 않으며 멀리 떨어진 클릭은 이동시키지 않는다. 요청 좌표·실행 좌표·테두리·관측 frame을 `action.meta.ui_grounding`에 기록한다. `public_effect`로 직전 입력 뒤의 공개 화면 변화도 매 요청에 전달한다.

v3의 평가 전용 `structured_decoding=True`는 `lm-format-enforcer==0.11.3`의 핵심 API로 현재 역할·도구 schema에 허용되는 token만 생성했다. 실제 응답을 문자열로 사후 수리하지 않는다. Qwen3-VL-Thinking처럼 `enable_thinking=False`를 무시하는 템플릿은 열려 있는 assistant의 `<think>` 접두부를 입력 단계에서 닫는다. 원문 응답·생성 token·제약된 sampling log-probability·접두부 처리 여부를 trace에 남긴다. 호출 예산이 끝나 JSON이 미완성이면 성공으로 간주하지 않는다. v3 당시에는 마스크를 적용하지 않는 PPO 확률과 달라 학습 모드에서 이 옵션을 거부했다.

위 제한은 v3의 평가 경로다. **v4는 같은 JSON 마스크를 old/current/reference에서 재현해 PPO 학습에 연결했다.** support 불일치나 behavior 확률 재계산 실패는 갱신을 거부한다. 하위 반환의 구체적 action·memory도 schema에 포함하고, 기존 정답의 옛 반환 문법을 의미를 유지해 변환한다. SFT에도 같은 입력 접두부·좌표 안내를 사용한다. [11시간 학습 구성과 검증](long_training.md).

오프라인 평가 의존성은 `kaggle/requirements-evaluate.txt`다. Kaggle 배포 노트북에는 검증된 두 pure-Python wheel을 포함하고 `--no-index --no-deps`로만 설치한다. 기존 Torch·Transformers·PEFT를 교체하지 않는다. 소형 실제 Transformers 생성, 실제 Qwen BPE tokenizer, 위치를 옮긴 합성 사각형·빈 이미지·Kaggle 원본 화면, 실제 Tower 브라우저의 시작 실패/보정 후 진입을 검사했다. 브라우저 검증의 모델 응답은 fixture이며 Qwen 모델 성능 평가는 별도로 실행한다.

프롬프트·실행기·라벨 문법이 바뀌므로 이전 실행의 정확한 optimizer 재개는 하지 않는다. 기존 학습 모델을 가져오려면 `INITIAL_CHECKPOINT`로 가중치를 불러와 새 출력 경로에서 SFT한다. 같은 버전의 중간 재개는 `RESUME_CHECKPOINT`를 사용한다. 새 controller는 노트북에 포함되므로 기존 runtime ZIP을 다시 업로드할 필요는 없다.

CPU 테스트는 통일된 도구 호출, help, crop 이미지·좌표 변환·수명, 잘못된 인자의 교정, main/sub-agent 호출·반환, 학습/추론 프롬프트 일치를 검사한다. 실제 Chromium 검증에는 scripted fixture를 사용한다. 이 검증으로 Qwen의 도구 활용 능력이나 게임 점수가 개선됐다고 주장하지 않는다.
