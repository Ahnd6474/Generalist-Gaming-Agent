# 문맥 초과 대응 방침

문맥 복구 구현과 정책1194의 읽기 전용 Kaggle 평가 v3·11판을 완료했다. [원본 검증과 실제 게임 결과](context_recovery_results.md): 자연 초과1건을 새 관측에서 복구하고 main→coach→main→click으로 이어가 이후3회 명중·177점을 얻었다. 같은 정책의 기존 대조와 비교한 Target 평균은 높았지만 Memory·Asteroid는 낮아 전체 성능 개선은 확정하지 않는다. 외부 게임으로 공개되지 않은 대회 게임에 대한 전이를 준비하는 방향은 유지한다. 공개4종에만 과적합하도록 학습 범위를 줄이지 않는다.

## 구현 상태와 실행

`kaggle/context_recovery.py`는 일반 모델 skip과 별개인 `awaiting_fresh_observation → resuming → running/blocked` 상태를 관리한다. 초과 시 main/child 스택 전체의 역할·목표·context·memory·inbox·작업 횟수, lessons, 원본 요청과 공개 입력 acknowledgement를 체크포인트로 보존한다. child를 강제로 pop하는 기존 일반 예외 경로로 보내지 않는다.

다음 **정상 공개 관측**에서 같은 작업을 재개한다. 호스트가 갱신한 vision은 새 증거로 허용하되 목표·기억·child 반환이 달라지면 복구를 차단한다. 이전 자동 제어 lease/pending pointer는 새 판단을 우회하지 못하게 하고 실제 held input/program은 관측값 그대로 사용한다. 이미 승인된 입력을 복구 과정에서 재전송하지 않는다.

재개 문맥은 알려진 공통 system 설명을 짧은 역할 계약으로 다시 표현하고 기존 구조 압축을 적용한다. 도구 설명·허용 JSON schema·현재 이미지·memory와 미완료 작업은 유지한다. 이는 별도 LLM의 추측 요약이 아니다. 원본 checkpoint는 `GGA_CONTEXT_RECOVERY_DIR` 아래에 보관하며 부모 작업은 살아 있는 스택에 유지한다. 요약 자체가 너무 커 다시 초과하면 child는 `task_incomplete/context_unrecoverable`을 부모에 반환하고 main은 blocked 상태가 된다. 로컬 평가 runner는 그 episode를 중단하고 정상 완료로 집계하지 않는다.

실패한 prefill은 샘플링 횟수를 소비하지 않는다. 복구 대기는 학습 행동 샘플을 만들지 않으며, 성공한 실제 호출에는 **재구성 후 유효 요청**과 복구 audit를 기록한다. 기능은 backend의 `context_recovery_enabled=True`로 활성화한다. 비교 실험은 정책1194의 adapter·두 좌표 head를 검증해 그대로 사용하고 학습·PPO를 실행하지 않는다.

41개 단위/하네스/동결 가중치 검사가 통과했다. 저장된 Target 요청6개를 CPU tokenizer·이미지 grid로 검사했고, 그중 기존 실패 시드3425204의 요청에 합성 문맥 압력을 더해 실제 초과를 유발한 뒤7,410 prompt token으로 재구성했다(8192 한도·출력 예약520). 실제 GPU에서는 자연 초과의 최소7791 prompt token을7327 token의 재개 입력으로 바꿔 모델 실행·실제 클릭·추가 명중을 확인했다. 이는 기록되지 않은 과거18개 실패 요청을 그대로 재현한 결과가 아니다. 실제 초과 시점의 memory는 비어 있었으며 미완료 child도 없었다. 비어 있지 않은 memory와 pending child 보존은 별도의 단위 검사로 검증했다.

평가: [flowkite/gga-context-recovery-policy1194 v3](https://www.kaggle.com/code/flowkite/gga-context-recovery-policy1194). RTX Pro6000·Internet OFF·최대2700초. Target 실패3425204/3425205를 우선 실행하고 Target 나머지4시드·Memory·공개 공식4종까지11판을 같은 정책1194의 저장된 사후 평가와 비교한다. 게임 시드·샘플러 시드·관측/실행 시간 예산을 유지한다. 실시간 지연과 비결정성 때문에 단일 시드 비교를 통계적 개선으로 단정하지 않는다.

v1은 좌표 head를 붙이기 전 trunk 검증에서 중단됐고 실제 게임은0판이다. 기존 검증 함수는 `requires_grad=True`만 해시에 포함하므로 모두 동결한 모델에서는 빈 해시가 됐다. v2는 `frozen_checkpoint_audit.py`로 원래 학습 때의504개 언어 LoRA 이름·등록 순서·FP32 바이트를 재현해 `1bfb0e5925dc34d3d4d39ca89393034a93a826c6d862ea2afe77d10d4bad3f3e`와 대조한다. 동결을 해제하거나 검증을 생략하지 않는다. 저장된 adapter에서도 같은 해시를 CPU로 확인했다. 입력 ZIP은 v1과 동일하며 재업로드하지 않았다.

v2는 실제 Qwen3-VL에 불필요한 Qwen3.5 선택 가속기 호출이 `fla`를 요구해 backbone 로딩 전 중단됐다. 이 호출은 v3에서 제거했다. 다시 제출하기 전에 실제 저장된 LoRA504개와 두 head를 CPU에서 복원하고 해시·활성 플래그까지 검사했다. 이 검사는 backbone을 구성하지 않고 processor 생성만 대체하며 GPU 검증을 대신했다고 주장하지 않는다. 두 실패 실행은 게임0판이며 실제 성능 표본에서 제외한다.

준비/검증/실행/조회 도구는 `scripts/prepare_context_recovery_eval.py`, `scripts/preflight_context_recovery.py`, `scripts/run_context_recovery_eval.py`, `scripts/watch_context_recovery_eval.py`다. 고정 source·입력 SHA·업로드 영수증·API 상태·결과는 `.tools/context-recovery-v1/`부터 `.tools/context-recovery-v3/`까지 구분해 보존한다. 현재 조회는 `--root .tools/context-recovery-v3`를 사용한다. 제출한 소스는 수정하지 않는다.

## 수정 전 실패

정책1194의 기존 Target6판에서 도구 조회 뒤 문맥 초과가18회 발생했다. 당시 `context_budget.py`는 중복 제거·숫자 정밀도 정리·표 형태 변환을 시도했지만 목표·진행 상태를 보존한 새 문맥으로 재개하는 경로가 없었다. 실패하면 일반 `skip` fallback으로 빠지고, 다음 관측에서도 같은 작업 상태를 넣어 재발했다. 전체 오류 문자열이 다시 피드백에 들어가 문맥 부담을 더할 수도 있었다.

핵심 요구는 일괄 크기 제한이 아니라 **진행 상태를 보존한 복구·재개와 유한한 실패 처리**다. 입력8192token은 현재 하네스의 설정이다. 출력 예약까지 포함한 실제 토큰 검사는 필요하지만, 이를 복구 방침 자체와 혼동하지 않는다.

## 공개된 다른 실행기의 방식

2026-12-28 공식 문서를 확인했다. 상용 API 기능은 지원 모델·플랫폼에 따라 다르며, 아래를 모든 모델의 내부 구현이라고 단정하지 않는다.

| 실행기/API | 공개된 문맥 관리 방식 |
|---|---|
| [OpenAI Responses API](https://developers.openai.com/api/docs/guides/compaction) | 임계치 기반 server-side compaction과 별도 compact endpoint. 압축된 상태 item을 다음 요청에 넘겨 재개한다. item은 opaque하므로 일반 텍스트 요약과 동일한 형식이 아니다. |
| [Claude API compaction](https://platform.claude.com/docs/en/build-with-claude/compaction) | on-demand 또는 임계치 기반으로 이전 대화를 요약하고 그 summary에서 계속한다. [Context editing](https://platform.claude.com/docs/en/build-with-claude/context-editing)으로 오래된 도구 결과를 명시적으로 지울 수도 있다. |
| [Letta Memory](https://docs.letta.com/agent-sdk/memory/index) | 지속 메모리를 파일로 보존한다. 핵심 system 메모리는 매번 넣고, 나머지는 파일 목록에서 필요한 것을 읽는다. 배경 정리 작업으로 경험을 통합할 수 있다. |
| [LangChain/LangGraph](https://docs.langchain.com/oss/python/langchain/short-term-memory) | 체크포인트로 실행 상태를 보존하고, 이전 메시지를 요약·삭제·필터링한다. 도구 호출과 해당 결과의 짝이 깨지지 않도록 관리한다. |

[Claude on-demand 문서](https://platform.claude.com/docs/en/build-with-claude/compaction-on-demand)는 요약 요청도 문맥 창 안에 들어와야 한다고 설명한다. 이미 초과한 전체 기록을 그대로 다시 보내 요약시키는 방식으로는 복구를 보장할 수 없다. 먼저 외부 원본에서 읽을 부분을 구성하거나 기존 체크포인트부터 재개해야 한다.

[Gemini context caching](https://aistudio.google.com/docs/caching)은 별도의 최적화다. 반복 prefix의 처리 비용을 줄여도 cached token은 문맥 창에1:1로 계산된다. 캐시를 켜는 것만으로 문맥 초과가 해결되지는 않는다.

## 제안하는 상태 전환

```mermaid
stateDiagram-v2
    [*] --> Running
    Running --> Recovering: 사전 압박 감지 또는 context overflow
    Recovering --> Verifying: 원본 보존·재개용 문맥 구성
    Verifying --> Running: 상태 검증·새 관측 후 재개
    Verifying --> Blocked: 복구 예산 소진 또는 필수 상태 수용 불가
    Blocked --> [*]: 실패를 상위 실행기에 보고
```

### 1. 작업 상태를 기록과 분리한다

각 main/sub-agent에 독립적인 작업 체크포인트를 둔다. 전체 transcript를 모든 노드에 복사하지 않는다. 원본 도구 결과와 관측·입력 journal은 현재 episode의 외부 저장소에 보존한다.

재개용 상태는 다음을 구분해 담는다.

- 목표와 작업 ID, 실행 중인 노드와 부모·자식 관계.
- 확인된 사실, 미검증 가설, 출처와 관측 frame.
- 미완료 도구/하위 작업, 아직 소비하지 않은 반환 결과.
- 실제 입력 acknowledgement, 현재 held input·진행 중인 입력 프로그램.
- 장기 기억·원본 도구 결과의 참조와, 바로 다음 판단에 필요한 최신 결과.

요약 과정이 작업 성공 여부를 새로 만들어서는 안 된다. 가설을 확정 사실로 바꾸거나 child의 미완료 상태를 완료로 바꾸는 것도 금지한다.

### 2. 초과는 별도의 복구 사건으로 처리한다

`ContextOverflow`는 일반적인 모델 skip과 분리한다. 오류에는 역할·작업·context epoch·입력/출력 예약·주요 구성요소 사용량을 구조화해 남긴다. 큰 오류 문자열을 다시 prompt에 붙이지 않는다.

같은 원인에는 같은 전체 prompt를 다시 보내지 않는다. 새로운 스크린샷이 왔다는 이유만으로 복구 횟수를0으로 초기화하지 않는다. 성공한 문맥 재구성이나 새 작업으로의 전환만 context epoch를 바꾼다.

### 3. 재개용 문맥을 만든다

먼저 의미를 보존하는 중복 제거와 표현 압축을 사용한다. 그래도 부족하면 원본 저장소와 작업 체크포인트에서 필요한 정보를 골라 요약 문맥을 새로 구성한다. 필요하면 작은 입력을 받는 별도 요약 호출을 사용하며, 초과한 전체 prompt를 그대로 요약 호출에 넣지 않는다.

오래된 사건·완료된 실험은 결과와 출처 참조로 정리한다. 미완료 child의 작업과 최신 반환은 보존한다. 복구 요약에는 역할 계약·허용 연산·현재 목표를 명시해 main이 return하거나 child의 권한을 확대하는 변화가 없도록 한다. 누락한 기록은 없는 척하지 않고 외부 참조로 표시한다.

### 4. 게임 상태를 다시 관측하고 이어간다

게임은 요약하는 동안에도 진행된다. 좌표·속도·표적 생존 여부는 과거 frame의 관측이며 장기 기억과 다르게 취급한다. 복구 후 새 관측과 실제 입력 acknowledgement를 받아, 오래된 좌표를 그대로 실행하지 않는다.

이미 실행한 입력을 요약 뒤에 다시 실행하지 않도록 입력 ID·완료 상태를 journal로 대조한다. main은 중단됐던 판단에서 이어가고, 전체 목표나 시작 버튼부터 무조건 재시작하지 않는다.

### 5. 실패 처리는 유한해야 한다

한 context epoch에서 문맥 재구성 후 실제 판단 재시도는1회로 시작한다. 재구성에 실패하면 구조화된 실패로 상위 노드/runner에 반환한다.

로컬 학습·평가에서는 현재 episode를 `context_unrecoverable`로 기록하고 다음 episode로 넘어간다. 이를 정상 플레이로 집계하지 않는다. 공식 RPC에는 임의의 종료 tool이 없으므로 서버를 강제 종료하지 않는다. 응답 경로는 유지하되 내부 모델 호출을 계속 재시도하지 않는 blocked 상태를 명시하고, runner가 허용하는 episode 경계를 따른다. 무한히 같은 오류를 발생시키는 정상 decision loop로 되돌아가지 않는다.

## PPO와의 관계

학습과 평가가 같은 복구 경로를 사용해야 한다. PPO 경험에는 모델이 실제로 본 최종 유효 prompt와 당시의 schema·샘플링 확률을 보존한다. 압축 전 prompt로 확률을 재계산하지 않는다. 요약/기억 정리 호출은 게임 행동으로 취급하지 않고 문맥 유지 작업으로 구분하며, 실제 소요 시간은 episode 비용에 반영한다. PPO는 이 동작을 검증할 때까지 보류한다.

## 검증 기준

- 기존 실제 요청·실패 시드3425204/3425205와 main/child 합성 요청으로 복구가 목표·미완료 작업·반환 결과를 보존하는지 확인한다.
- 초과 전후 토큰·복구 단계·외부 참조·요약 검증 결과를 남긴다.
- 같은 실패가 새 frame마다 반복되지 않고, 복구 실패도 정해진 경로로 끝나는지 확인한다.
- 메모리·좌표의 출처와 유효 frame을 유지하고, 새 관측 없이 과거 입력을 재실행하지 않는다.
- 문맥 여유가 있는 정상 요청의 동작은 불필요하게 바꾸지 않는다.
- GPU에서 같은 정책1194로 오류 시드를 재평가한다. 새 SFT나 PPO와 동시에 바꿔 원인을 섞지 않는다.

공식 문서 원본과 조회 정보는 `.tools/context-recovery-research/`에 보존한다.
