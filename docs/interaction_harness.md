# 모르는 게임에서 행동을 시험하는 하네스

게임별 우수법·난사 정책을 추가하는 대신, 모델이 공개 화면과 조작 설명으로 가설을 세우고 짧은 입력을 시험한 뒤 관측한 효과를 활용하도록 구성했다. 기반 모델의 사전 지식과 실제 상호작용을 연결하는 실행 환경이며, 이 코드만으로 새로운 게임에 대한 일반화 능력이 학습됐다고 주장하지 않는다.

```mermaid
flowchart LR
    O[공개 화면·조작 설명] --> M[main: 가설과 다음 입력 선택]
    M --> C[선택적 sub-agent 호출]
    C --> M
    M --> T[직접 입력 또는 짧은 probe/plan]
    T --> A[실제 입력 접수 기록]
    A --> N[다음 공개 관측]
    N --> E[전후 변화·대상 이동·제한된 조건 검사]
    E --> M
    E --> L[관측한 옵션을 현재 에피소드에 저장]
    L --> M
```

기존 main/sub-agent 호출·복귀 구조와 호출 예산을 사용한다. 게임별 에이전트·메모리·옵션 라이브러리는 독립적이다. 이번 비교는 공유 모델 배치 대기열 없이 한 게임씩 순차 실행한다. 여러 GPU에 모델 복제본을 배치하는 실행기는 이번 변경에 포함하지 않는다.

## 추가한 도구

| 도구 | 역할 |
|---|---|
| `find_ui` | 요청한 문구를 오프라인 OCR로 읽고 현재 사각형 경계와 결합한다. 모호한 후보를 임의 선택하지 않는다. OCR이 설정됐을 때만 제공한다. |
| `track_objects` | 공개 프레임에서 근사한 객체 ID·속도·짧은 예측 좌표를 제공한다. ID는 의미/정체성을 보증하지 않으며 교차·가림·긴 공백에서 소실될 수 있다. |
| `scene_snapshot` | 입력 전 화면·객체를 최대8개 저장한다. 텍스트 판독은 명시적으로 요청할 때만 수행한다. |
| `verify_transition` | 저장한 장면과 새 관측을 비교한다. 단순 픽셀 변화는 목표 성공으로 처리하지 않는다. |
| `run_skill` | 모델이 작성한 primitive 입력을 `probe`·`plan`·`replay`로 실행하고 관측 결과를 반환한다. 게임별 내장 공략은 없다. |
| `remember_skill` | 관측 완료한 실행을 현재 에피소드의 옵션 후보로 저장한다. 가중치 학습·영구 기억은 아니다. |
| `skill_library` | 저장된 옵션의 목표와 관측 상태를 조회한다. |
| `cancel_skill` | 진행 중인 실행을 취소하고 입력을 해제한다. |

`probe`는 입력1개, `plan`은 최대4개다. 전체 예산은300..5000ms이며 key hold와 sequence는 각1000ms 이내다. Sequence 뒤에는 해제를 붙인다. 실행 요청 후 다음 정상 관측에서 시작하며 별도 화면 캡처·DOM·native score를 사용하지 않는다. 포인터 옵션을 재생하려면 `target_slot`에 현재 `track_id`를 다시 바인딩해야 한다. 예전 절대 좌표의 클릭·이동·sequence 재생은 거부한다.

```json
{"op":"tool","name":"run_skill","args":{"mode":"probe","prediction":"a short right input moves the associated object right","actions":[{"tool":"press_key","params":{"key":"ArrowRight","hold_ms":150}}],"bindings":[{"slot":"controlled","track_id":"CURRENT_TRACK_ID"}],"goal":{"kind":"object_displaced","target_slot":"controlled","axis":"x","minimum":3},"duration_ms":2500}}
```

예시는 해당 키가 공개 조작 설명에 있고 현재 대상 ID를 확보했을 때만 실행 가능하다. `prediction`은 모델의 미검증 가설이다. 움직인 영역만 보고 플레이어·적을 단정하지 않는다.

결과 상태는 `completed`(실험 관측 완료), `predicate_observed`(접수된 입력 뒤 서로 다른 두 프레임에서 좁은 조건 관측), `uncertain`, `failed`, `cancelled`다. 텍스트 소실·객체 이동은 게임 승리·점수·입력의 인과 효과를 보장하지 않는다. 자율 애니메이션도 화면을 바꿀 수 있다. 모델의 skip과 실행 후 관측을 위한 `experiment_wait`도 구분한다.

기존64판 후보는 `VisualMotor`·`track_paddle`·`navigate_maze`를 제거한 조건이었다. 현재 기본 `interaction=True`는 이 제어기들을 보존하는 v5 hybrid 구성이다. 이전 후보 재현에서만 `preserve_controllers=False`를 명시한다. [도구 시연 SFT/PPO](tool_learning.md)는 hybrid 구성을 모든 비교 조건에 동일하게 적용한다.

## 사용과 오프라인 의존성

```python
from agent_runtime import make_agent
agent = make_agent(backend, interaction=True)  # OCR 없이 추적·실험 도구 사용

from offline_ocr import OCRProcess
with OCRProcess(ocr_python, ocr_bundle) as ocr:
    agent = make_agent(backend, interaction=True, ocr=ocr)
    action = agent.step(observation, physical_tools)
```

OCR은 [RapidOCR](https://github.com/RapidAI/RapidOCR)의 로컬 ONNX 모델을 CPU worker에서 사용한다. 모델·사전·라이선스·wheel의 SHA를 검사하고 암묵적 다운로드를 차단한다. [모델 라이선스](https://github.com/RapidAI/RapidOCR/blob/main/python/MODEL_LICENSES.md)를 함께 보존한다. 의존성은 `requirements-perception.txt`이며 학습 환경과 분리한다. 로컬 Tower 전체 화면 판독은 약2.8초여서 매 프레임 실행하지 않는다.

```text
<OCR 환경 Python> -m pip install -r requirements-perception.txt
<OCR 환경 Python> -m scripts.prepare_perception_models
<OCR 환경 Python> -m scripts.prepare_perception_input
```

생성 파일은 `.tools/perception/perception-offline-linux-py313.zip`(174,022,872bytes)이다. Linux CPython3.13용21개 wheel과 모델을 포함한다. Kaggle에서는 전용 `--target`에 설치하고 별도 worker의 검색 경로로만 연결한다. 부모의 Torch·Transformers·PEFT를 교체하지 않는다. 비공개 [오프라인 입력 Dataset](https://www.kaggle.com/datasets/dannyahn/gga-perception-offline-v1) 버전1로 게시했으며, Linux 설치와 worker 초기화가 실제 평가 실행에서 통과했다.

[Norfair](https://github.com/tryolabs/norfair)는 detector와 분리된 추적 backend 후보, [OmniParser](https://github.com/microsoft/OmniParser)는 UI/icon 구조화 후보로 조사했다. 둘은 이번에 설치/통합하지 않았다. 현재 추적은 공개 픽셀과 기하 연결을 사용하는 자체 구현이다.

## 검증과 실제 모델 평가

새 장면·옵션·하네스 테스트17개가 통과했다. JSON 제약 parser의 중첩 schema, 대상 소실/교차, 시간 제한, 접수 누락, 같은 프레임 중복 확인, 빈 OCR, 저장/재생, 에피소드 초기화, 역할별 권한과 오류 시 해제를 검사했다. 기존 하네스17개·schema/실제 Transformers 생성 및 PPO 확률 회귀5개·skip 분석5개를 포함해 최종44개 검사가 통과했다.

`python -m scripts.smoke_interaction_harness`는 실제 Chromium Tower에서 OCR로 `Start Game` 중심을 찾아 클릭하고 evaluator의 menu→playing을 확인했다. 최근 재실행은 입력 접수와 두 프레임의 텍스트 소실 확인까지 통과했다. 4개 환경 입력·2개 scripted backend 응답이었다. `.tools/interaction-harness-v1/browser-smoke.json`에 저장했다. OCR 지연에 따라 예산을 넘긴 실행은 `uncertain`을 반환할 수 있으며 기능 검사에서 게임 승리로 바꾸지 않는다. 고정 시간 환경과 정해진 응답을 사용한 검사이며 모델 성능·실시간 점수·학습 정답으로 사용하지 않는다.

[실제 모델 A/B 노트북](https://www.kaggle.com/code/dannyahn/gga-interaction-harness-policy712) 버전3은 정책712·RTX Pro6000·Internet OFF의64판을 완료했다. [전체 결과](interaction_harness_results.md): run_skill48호출 중43회가 실제 입력으로 접수됐지만 시작28/32→24/32, fallback0→8로 전체 퇴행했다. 기존 compact baseline과 새 하네스를16게임×2새 시드×2조건으로 게임을 정지하지 않고 비교했고 조건 순서를 게임/시드별로 뒤집었다. optimizer를 생성하지 않았고 adapter digest 불변을 확인했다. 공식 Kaggle 점수가 아니다.

버전1은 첫 Pong 후보에서 행동 목록 없는 `run_skill`을20회 선택하는 문제를 발견했고 사용자가 중단했다. API 상태는 `CANCEL_ACKNOWLEDGED`였다. 중간7판 기록은 `.tools/interaction-harness-v1/v1-live-partial.json`에 보존하며 전체 비교로 사용하지 않는다. 버전2는 오류 격리 보강안을 실행 없이 저장한 기록이다.

버전3은 `probe/plan`의 행동 목록, 직접 포인터 좌표 또는 명시적인 대상 슬롯, sequence의 시간, goal의 조회 대상을 JSON 생성 단계에서 요구한다. 저장된 옵션/장면이 없으면 replay/검증을 광고하지 않으며 실험용 키는 공개 조작 설명에 있는 값으로 제한한다. 불완전한 호출이 실제 decoder에서 닫힐 수 없음을 검사했다. 64판 전에는 실제 모델의 강제 도구 호출2개로 schema/runtime 접수를 검사한다. 강제로 선택한 preflight는 자연스러운 도구 선택률·실제 플레이 성공으로 집계하지 않는다.

평가 버전3 소스는 `.tools/interaction-harness-v1/deploy-v3/`에 고정했고 다시 내려받은 소스·비공개·GPU·Internet OFF 설정 일치를 확인했다. 로컬 후속안은 과거 프레임의 객체 검출이 현재 paddle cache를 재사용하지 않도록 보강했으며 실제 픽셀 이동의 속도를 별도 검사했다. 이 추적 보강은 버전3 게시본에 포함되지 않는다. 실제64판은 게시한 버전3 소스를 기준으로 해석하며, 추적 성능을 로컬 후속안의 검증 결과로 대신하지 않는다.

로컬 최신 노트북은 `kaggle/interaction_evaluation.ipynb`이며 `.tools/interaction-harness-v1/deploy-v4/`와 일치한다. 로컬 버전4는 아직 Kaggle에 게시/실행하지 않았다. 평가를 완료한 버전3과 로컬 후속안을 혼동하지 않는다.

완료 결과 분석은 `python -m scripts.analyze_interaction_evaluation <결과폴더> --out <분석폴더>`다. `live-results.json`의 계획된 모든 판과 가중치 불변을 검사한 뒤 게임별 원점수·시작·도구 선택·실험 결과를 비교한다.

## 버전3 첫 실제 입력 확인

2026-12-23 09:41 UTC 확인: 가중치713/713 로드가16분22초에 끝났고 강제 도구 호출 사전검사2건을 통과했다. 사전검사는 게임에 실행하지 않았다. 이후 첫 Pong 시드1935001의 새 하네스는 모델 호출56회 중 `run_skill`을 자연스럽게1회 선택했다. `host_tool_experiment_primitive`1회, `completed`1회, 도구 오류0건이었다. 로그의 step26 입력 해제→27 실제 `press_key`→28 관측 대기→29 해제 및 결과 반환을 확인했다. `completed` 경로는 성공한 입력 접수를 확인한 뒤 관측을 끝내며, 시각 목표나 득점 성공을 뜻하지 않는다. 실행 중에는 전체 transitions 파일이 공개되지 않아 라이브 집계와 게시 소스의 완료 조건을 대조한 확인이다.

같은 시드 원점수는 compact baseline2, 새 하네스0이었다. baseline은 `track_paddle`44호출과 전용 제어기를 사용했고 후보에서는 해당 자동 제어기를 껐으므로, 차이를 새 도구 하나의 효과로 단정하지 않는다. 호출→실행→반환 연결은 확인했으나 성능 개선은 확인하지 못했다. 당시 전체64판 중2판만 완료됐다. 근거는 `.tools/interaction-harness-v1/v3-first-action-evidence.json`에 보존했다.

현재16게임의 새 시드는 미지의 게임 종류를 검증하는 분할이 아니다. 완료한 버전3에서는 UI 판독·객체 추적·옵션 재사용이 선택되지 않았고 전체 성능도 하락했다. 기존 자동 제어기를 후보에서 함께 제거했으므로 범용 도구 추가만의 효과로 단정하지 않는다. 범용 능력 학습에는 다양한 게임의 가설/실험/교정 시연과 게임 family 자체를 분리한 평가가 필요하다. 이번 기록을 자동 성공 정답으로 SFT에 넣거나 새 option 구간의 PPO 보상 귀속이 검증됐다고 주장하지 않는다.
