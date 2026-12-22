# 학습 전 모델 실행 하네스

이 문서는 실행 진단 도구에 관한 것이다. 모델에게 역할·응답 형식·도구 사용법을 제공하는 실제 작업 환경은 [게임 에이전트 하네스](agent_harness.md)다. 현재 진단도 이 실행기를 사용한다.

`kaggle/model_execution_harness.ipynb`는 Qwen 출력이 게임 입력으로 연결되는지 짧게 검사한다. 기존 로그의 `skip`만으로 모델의 의도적 대기와 JSON/역할/도구 오류에 따른 fallback을 구분할 수 없어 추가했다. 이 노트북은 optimizer를 업데이트하지 않는다. 전체 학습은 `game_learning_pipeline.ipynb`가 담당한다.

```mermaid
flowchart LR
    A[공개 화면·조작법] --> B[프롬프트 변형]
    B --> C[모델 backend]
    C --> D[원문·종료 이유·파싱 진단]
    D --> E[동일 main/sub-agent·호스트 도구 실행기]
    E --> F[규약 검증·실제 게임 입력]
    F --> G[입력 수락·화면·native 결과 기록]
```

기존 runtime의 `GroundedToolAgent`, 역할별 호출/복귀, 공개 화면 도구, 입력 검증과 `BrowserEnv`를 재사용한다. backend는 `complete(request)`를 제공하면 교체할 수 있다. CLI는 기존 오프라인 NF4 Qwen 로더를 사용하며 새로운 서비스나 인터넷 모델을 요구하지 않는다. 모델의 잘못된 출력을 추측해서 행동으로 고치거나 자동 클릭하지 않는다.

## Kaggle 실행

1. 기존 학습 프로세스를 종료해 GPU를 비우고 커널을 재시작한다.
2. 새 하네스 노트북을 업로드한다. game-runtime, Qwen, bitsandbytes, Playwright와 Chromium 라이브러리 Input은 기존 것을 사용한다. SFT 데이터 Input은 필수가 아니다.
3. 학습된 모델을 검사하려면 `INITIAL_CHECKPOINT`에 실제 `checkpoints/bootstrap` 또는 `sft-final` 디렉터리를 지정한다. None은 fresh adapter 검사이며, 기존 학습 모델 평가가 아니다. 이 하네스는 optimizer/RNG 중간 재개를 하지 않는다.
4. 기본은 기존 체크포인트로 Mines·Pong·Tower 각1시드, 현재 하네스의 baseline 프롬프트, 실제 입력 play 진단이다. 응답256token·내부3호출·최대12결정·전체600초로 제한한다. 선택적으로 action_first_v1과 snapshot/both를 추가해 A/B할 수 있다. 후보를 비교할 때 token 예산·temperature·시드는 동일하다. snapshot은 같은 Observation을 재사용하며 입력을 전송하지 않고, play는 같은 게임 시드로 환경을 다시 초기화한다.
5. 결과는 `/kaggle/working/gga-harness-results`에 저장한다. 재실행 시 기존 결과를 보존하고 새 OUTPUT 경로를 지정한다.

컨트롤러는 노트북에 포함돼 있어 runtime ZIP 재업로드가 필요 없다. 작업 코드는 `/kaggle/working/gga-model-harness`에 풀어 기존 학습의 controller 경로와 구분한다. 가중치와 정책 버전이 변하지 않았으며 optimizer 업데이트가 없었는지 종료 시 검사한다. 생성은 기존 policy의 샘플링을 그대로 사용한다. 전후 가중치 SHA는 학습 가능한 LoRA 텐서의 SHA다.

## 결과를 확인하는 순서

| 지표 | 확인할 내용 |
|---|---|
| `json_valid_calls`, `finish_reason`, `parse_errors` | JSON 파싱 성공, 토큰 한도 도달, 열린 thinking block |
| `valid_decisions`, `fallback_errors` | main의 잘못된 return, 존재하지 않는 도구, 잘못된 파라미터, 호출 예산 초과 |
| `action_counts`, `valid_skip_steps`, `fallback_steps` | 정상 대기와 오류 대체 skip 구분 |
| `accepted_non_skip_inputs`, `execution` | 실제 native 입력 수락 여부 |
| `started`, `visible_change`, `reading_after` | 시작 여부, 화면 변화, 실제 native 결과. 입력 수락만으로 성공을 주장하지 않음 |
| `roles`, `host_tools`, `latency_*` | 하위 에이전트·도구 사용과 지연 |
| `pairs.same_initial_image` | A/B 초기 화면 동일 여부. 다르면 공정한 같은 화면 비교로 취급하지 않음 |

`calls.jsonl`은 실제 프롬프트·원문 응답·parser 진단·원문 token 해석을 보존한다. 로컬 Qwen에서는 `prompt_suffix`와 `response_with_special_tokens`도 저장해 chat template의 assistant/thinking 시작 위치를 확인할 수 있다. 이미지 base64는 SHA로 이름 붙인 공개 이미지 파일로 분리한다. `steps.jsonl`은 graph trace·선택된 행동·입력 수락·입력 전후 frame·화면 변화·native 결과를 기록한다. native 판독값은 모델 요청에 넣지 않는다.

`report.json`, `report.md`, `report.html`에서 요약·원문·화면을 확인한다. JSON 파싱 성공은 역할/도구 검증 성공과 다르며, 유효한 입력도 게임 성과와 다르다. backend 오류는 별도로 남긴다. 오류가 발생하면 완료된 로그와 보고서를 보존한다. 시간 제한은 결정 경계에서 검사하므로 진행 중인 모델 호출과 브라우저 종료 시간만큼 초과할 수 있다.

`action_first_v1`은 공개 조작법으로 시작/serve하기, main 복귀 후 실행하기, 목적 없는 반복 조회 피하기와 짧은 JSON을 강조하는 후보 프롬프트다. 기존 도구 스키마·역할·관측·안전 규약은 유지한다. Space를 모든 게임의 시작/발사 키로 지정하거나 skip을 금지하지 않는다. 실제 Qwen A/B 결과를 얻기 전에는 개선됐다고 주장하지 않는다.

## 검증 범위와 후속 학습

CPU 테스트는 실제 main→도구→하위 에이전트→복귀→입력 경로, 잘못된 main return의 fallback, 잘린 JSON과 thinking block 검출, 원문 보존과 HTML escaping을 검사한다. Windows Chromium의 실제 Pong으로 같은 초기 화면과 입력 수락·시작을 확인하되, scripted fixture backend를 사용한다. Qwen4B NF4 GPU 모델 실행·프롬프트 성능 개선은 로컬 검증에 포함하지 않는다.

하네스가 생성한 진단 응답을 자동으로 지도 정답이나 PPO on-policy 데이터에 넣지 않는다. 대량 지도 데이터는 별도의 teacher/성공 시연 생성기로 실제 게임 사건을 검증한 뒤 합친다. 기존 `training/success_demonstrations.py`에는12게임 scripted teacher가 있지만, 현재 업로드된 지도 자료의7게임 coverage와 같다는 뜻은 아니다. 대량 생성·검증·정제는 실행 이력과 실패율을 별도로 남겨야 한다.

재생성: `python -m scripts.build_model_harness`. 새 노트북의 controller 소스는 테스트에서 원본 파일과 일치하는지 검사한다.
