# 정책712 실제 실행 문맥과 반복 skip 진단

버전1·2 모두 완료됐다. [실제32판·256회 재생성 결과](context_skip_diagnosis_results.md)에서 피드백 채널 제거 시 반복 skip 감소를 확인했다. memory/결과만 제거하는 것으로는 반복이 해소되지 않았다. [수정 하네스의 전체64판](context_feedback_comparison_results.md)도 완료됐으며 개선과 남은 퇴행을 함께 기록했다. 아래는 원본 분석과 제출 구성의 재현 기록이다.

## 원본 trace에서 확인한 사실

이전 Kaggle 버전4의 Tower·Memory 두 시드1775001·1775002의 원본 transitions.jsonl을 복구했다.

- Memory1775001: main18회 중16회 skip. 첫 perceiver의 대기 권고가 후속 프레임에서도 계속 전달됐고, “남은 시간59.6초”라는 자기 메모가 수십 초 뒤에도 반복됐다.
- Memory1775002: main44회 모두 skip. 첫 관측에는 memory·반환 결과가 모두 비어 있었다. 따라서 두 채널이 첫 잘못된 선택의 필수 원인이라고 단정할 수 없다.
- Tower1775001은 반환 결과 없이 시작 화면에서 계속 skip했고,1775002는 실패한 초기 클릭 권고와 “Start 버튼” 자기 메모를 후속 관측에 계속 포함했다.
- 이전 고정 검증과 실제 실행의 system prompt는 같았다. 차이는 실제 실행의 추가 execution_flow 카운터, public_tool_state, public_effect 상태, 시간 예산과 렌더링 등이었다. 고정 검증을 실제 누적 실행의 증거로 대체하지 않는다.

원본과 분석은 `.tools/context-ablation-v1/previous-traces/`, `previous-trace-analysis.json`, `clean-vs-live-context.json`에 있다. 초기 public screenshot4개도 filename SHA256을 검증해 보존했다.

## 제출한 실험

[비공개 노트북](https://www.kaggle.com/code/dannyahn/gga-context-ablation-policy712), 실제 Qwen3-VL-4B-Thinking 정책712, Internet OFF, 기존 학습과 같은 패키지·BF16/NF4 설정이다. optimizer나 학습은 실행하지 않는다.

Tower120초·Memory60초, 각2시드에서 네 조건을 실시간·중단 없는 기존 실행기로 플레이한다. 총16판이며 게임/시드별 조건 순서를 회전한다. 모든 조건의 모델 가중치·이미지·허용 response schema·샘플링 seed·시간 예산은 유지한다.

| 조건 | 모델에 전달하지 않는 정보 |
|---|---|
| full | 제거 없음 |
| no_memory | memory·누적 reusable_lessons |
| no_results | 도구 및 sub-agent returned_results·도구 crop |
| no_feedback | 과거 실행 ACK·최근 요청·interface_error·화면 효과/행동 피드백·파생 정체 카운터 |

현재 held/program 상태와 call budget, controls, 원래 screenshot은 제거하지 않는다. no_feedback은 실패 메시지만이 아니라 과거 행동 피드백 채널 전체를 제거하는 조건이다. 삭제 후 allowed tool/schema를 다시 계산하지 않으며, 같은 행동 공간에서 정보의 효과를 비교한다. 실제 도구나 host visual controller 자체를 끄는 실험은 아니다.

실시간 조건은 입력 길이에 따른 추론 지연 차이도 포함한다. 따라서 full에서 실제 첫 skip과 반복 skip 입력을 보존해, 동일한 이미지·동일한 RNG seed에서 세 정보 채널의8개 조합을 replay한다. replay는 추가 게임 플레이가 아니라 같은 실패 입력에 대한 조건별 선택 비교다.

## 수정 후보와 다음 검증

`kaggle/context_freshness.py`에 opt-in 후보를 마련했다. 변하지 않은 자기 메모를 새 관측으로 갱신하지 않고 출처·나이를 구분하며, 이전 프레임의 행동 권고를 현재 지시에서 분리한다. 실제 notes/help 같은 명시적인 사실 조회를 보존하고 ACK가 입력 접수이지 게임 성과는 아님을 명시한다. skip을 금지하거나 자동 시작·강제 클릭으로 대체하지 않는다.

`kaggle/context_compare.py`에 후속 비교 worker를 준비했다. 제거 실험의 증거를 확인한 뒤 memory/results/feedback 수정 여부를 명시적으로 지정해야 한다. 아직 이 worker를 Kaggle에 제출하지 않았다. 기존 하네스와 수정 하네스를 같은 정책712·게임 시드·샘플링 시드·시간 예산으로 짝짓고 실행 순서를 교차한다. 비교 시드는 진단 시드와 겹치지 않아야 하며, 누락된 원점수를0점으로 바꾸지 않는다. 게임 간 원점수를 합산하지 않고 게임별 실제 변화와 입력·지연·시작 여부를 함께 저장한다.

문맥 제거·수명·대응 비교 테스트12개가 통과했다. 이 중 실제 에이전트 통합 검사는 모델이 요청한 skip을 보존하고 다음 모델의 Enter 요청을 실행하는지 확인했다. 이는 scripted backend를 사용한 CPU 검사이며 실제 Qwen의 개선 증거는 아니다. 아직 기본 하네스에 적용하지 않았고 개선됐다고 주장하지 않는다. 제거·동일 입력 replay 결과를 확인한 뒤 적용할 부분을 선택하고, 새 시드의 실제 게임에서 기존 하네스와 같은 조건으로 비교해야 한다.

## 실행 상태

최초 제출에서 Kaggle이 제목에 맞춰 canonical slug를 바꿨으며 canonical ID로 버전2를 제출했다. 대기 중 두 버전을 제출한 경위이며 이후 동일 실험을 추가 제출하지 않았다. 2026-12-23 06:11 UTC의 실제 API 상태는 두 버전 모두 COMPLETE다. 과거 `queue-state.json`은 첫 RUNNING 전환에서 종료한 watcher의 기록이므로 현재 상태로 사용하지 않는다. 완료 결과는 각 `output-v*/gga-context-results/status.json`과 보존한 로그에서 확인한다.
