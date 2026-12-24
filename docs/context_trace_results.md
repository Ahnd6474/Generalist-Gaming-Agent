# Memory·Target의 실행 실패와 학습 과제

동일 정책944의 하네스를 고쳐 비교했다. 현재 실모델은 Qwen3-VL-4B-Thinking이며 RTX Pro6000·Internet OFF·BF16/NF4를 유지했다. 게임별60초, 시드1955001·1955002, 원래 전체 게임 목록에서의 sampling seed를 유지했다. 기존 자동 제어기도 유지했다. SFT·PPO·optimizer는 실행하지 않았다. 이 결과는 공식 Kaggle 점수가 아니다.

## 확인한 원인과 교정

| 문제 | 실제 증거 | 교정 |
|---|---|---|
| 문맥 초과 | 실행 결과가 반환·최근 실험 양쪽에 중복됐고, 서로 다른 실험2개만으로도 압축 후8192를 초과했다. | 중복 참조·전체 객체 테이블과 함께, 큰 effect는 원본을 보존한 episode 저장소에서 inspect_experiment로4개씩 조회한다. |
| 정체인데 대기 가능으로 판정 | 입력을 뗀 뒤 neutral watchdog program이 남았다. 카드 한 장을 연 뒤 시간 표시만 달라져 이미지 해시도 계속 바뀌었다. | 실행 중 입력은 program_left_s로 판정한다. idle 구간 시작 관측과 작은 grayscale 차이를 비교해 timer 변화에 의한 초기화를 막는다. |
| 위치 없는 버튼 입력 | 포인터가 없는 상태에서 좌표 없이 left 버튼 sequence를 반복했다. 접수 횟수는 증가했지만 카드 선택이 진행되지 않았다. | 포인터가 알려지지 않으면 버튼 프로그램에 좌표를 요구한다. 선택 불가능한 객체 위에서 위치 없는 버튼 반복도 제한한다. |
| ID 체계 혼동 | object_action에 vision ID 대신 rect-422-174-556-212를 반복해 object_not_visible이 반환됐다. | 현재 객체 ID만 응답 schema에 허용한다. click은 선택 가능한 객체, move는 현재 보이는 객체에 바인딩한다. |
| 시간 형식 불일치 | duration_ms와 duration_frames를 동시에 생성해 native validator가 거부한1회가 있었다. | 두 형식은 유지하되 step별 정확히 한 단위만 생성하도록 oneOf를 사용한다. |
| 움직이는 표적을 지난 위치에서 클릭 | 기존 Target 두 판의 hits/misses는0/11·2/21이었다. 입력은 관측보다3~4프레임 뒤 실행됐다. | 공개 과거 프레임의 속도와 이전 입력 ack 지연으로 짧은 포인터 선행량을 계산한다. 모호한 연결은 추정하지 않는다. |

프레임·이미지·memory 문자열·행동 token 배열을 임의로 자르지 않는다. 페이징은 현재 episode에 원본 결과가 실제 저장돼 있고 ID가 유효할 때만 적용한다. predicate나 completed 표시를 native 성공으로 취급하지 않는다.

## 학습이 필요한 부분

기존 제어기 분리 검사에서는, 모델 대신 일관된 클릭 요청을 넣었을 때 동일 Memory 시드·60초에서8쌍을 모두 맞췄다. native moves는13이었다. **이것은 모델 성능이나 공식 벤치마크 점수가 아니다.** 요청을13회 공급하면 기존 공개 픽셀 제어기로 완주할 수 있음을 확인한 검사다.

가중치를 고정한 모델은 조회·짧은 실험·skip·불필요한 이동에 시간을 많이 썼다. 문맥 초과가 없어도 다음 카드 선택을 충분히 이어가지 않았다. main의 정체 후 새 probe를 제한하고 직접 입력 또는 명시적인 skill 위임을 요구했지만, 이러한 실행 제약만으로 일관된 게임 능력이 학습됐다고 볼 수 없다.

실제 SFT manifest도 확인했다. 새 도구 시연468개 중 scene_snapshot140·find_ui54·track_objects110·verify_transition30, 합계334개(약71%)가 조회·검증이며 실제 입력·기존 제어 예시는134개였다. 전체에는 기존 복습1246개가 따로 포함되므로 전체 학습 자료의71%가 조회라는 뜻은 아니다. 새 자료는 주로 고정된 도구 사용 순서를 가르쳤으며 승리 시연이나 같은 상태에서 불필요한 도구 사용을 배제한 비교 정답으로 수집된 것은 아니다. 이 구성은 조건에 따른 도구 비사용·탐색 종료 판단을 별도로 지도해야 한다는 가설을 뒷받침하지만, 데이터 비율만으로 인과 관계를 확정하지 않는다.

다음 SFT는 도구 소개 예시만 늘리는 대신 아래 판단을 대비시켜야 한다.

| 공개 상태 | 지도할 선택 |
|---|---|
| 규칙과 입력 효과를 이미 알고 있고 현재 선택이 가능함 | 추가 조회 없이 실제 행동. Memory에서는 이미 열린 카드 대신 다음 카드를 선택하고 관측한 얼굴·위치를 기억한다. |
| 선택을 바꿀 만한 정보가 부족함 | 특정 불확실성에 대한 조회 또는 짧은 실험1회. 반환 후 다음 실제 행동까지 지도한다. |
| 입력 프로그램이나 확인 가능한 애니메이션이 진행 중임 | 목적 있는 대기. 단순한 program 항목의 존재나 저장 완료 메시지로 대기하지 않는다. |
| 모델이 입력을 유지했지만 더 진행되지 않음 | 공개 조작 설명에 맞게 해제하거나 다른 입력을 선택한다. 버튼 유지와 반복 클릭을 구분한다. |

같은 장면의 유용한 행동과 불필요한 실험을 대비한 정답·선호 자료가 필요하다. 이후 PPO를 재개한다면 실험 호출 수 자체에 성공 보상을 주지 않고, 후속 행동과 실제 성과가 비용 대비 나아졌는지 평가해야 한다. 모든 실험을 일괄 벌주면 필요한 탐색도 사라질 수 있다. 현재 PPO는 계속 보류한다.

진단에 사용한 기존 시드를 새 SFT 학습 자료로 재사용하지 않는다. 새로운 성공 시연의 실제 실행 행동과 그 시점의 공개 관측을 맞춰야 하며, 제어기에 준 고정된 요청 좌표를 실행 정답 좌표로 오인하면 안 된다.

## 재현 자료

- 구현: kaggle/context_budget.py, kaggle/decision_guard.py, kaggle/skill_runtime.py, kaggle/goal_skills.py, submission/target_motion.py.
- 실행 준비: scripts/prepare_trace_correction_evaluation.py, scripts/prepare_frozen_evaluation_retry.py.
- 실제 입력 집계: scripts/analyze_input_traces.py.
- timer 관측50개 재생: .tools/context-budget-v6/timer-noise-replay.json.
- 두 실험의 overflow 재구성10301→6801토큰: .tools/context-budget-v7/paging-replay.json. 실패 요청 자체를 회수한 것은 아니다.
- 기존 제어기 분리 검사: .tools/memory-controller-isolation/results.json 및 scripted-clicks/transitions.jsonl.
- 최신 고정 source: .tools/context-budget-v11/deploy. 실제 게시본과 설정 일치는 published.json에 기록한다.
- 관련132개 검사 통과: .tools/context-complete-tests.log. 문맥 보존·원본 페이지 복원·정체 판정·포인터 조건·객체 ID·시간 단위·실제 CPU forward/backward 및 기존 제어기 회귀를 포함한다.

## 최종 동일 가중치 비교

Kaggle 버전10은4판을 완료했다. status.json의 weights_unchanged=true와 기존과 동일한 adapter digest `94780663294720ad9035ec4f5558497bf5a2e4130c42e72003200de99ed947e3`를 확인했다. optimizer_created=false·training_executed=false·ppo_enabled=false다. source·비공개·Pro6000·Internet OFF 설정도 다시 내려받아 검증했다.

| 게임 | 교정 전 두 시드 | 최종 두 시드 | 최종 fallback |
|---|---|---|---|
| Memory | 0·0 | 0·0 | 0·0 |
| Target | 0·90 | 1652·0 | 0·0 |

Memory의 문맥 초과는69·0회에서0·0회가 됐다. 현재 두 판의 일반 형식 오류도0회다. 그러나 각 판에서 실제 두 장 비교는1회뿐이고 matched pairs는0이었다. 첫 판은 모델36호출 중 skip18회, 둘째 판은31호출 중 skip13회였다. 실제 trace에는 버튼 없는 좌표 sequence와 이동이 반복됐고 실제 클릭을 충분히 이어가지 않았다. 따라서 Memory 능력이 개선됐다고 판단하지 않는다.

Target 첫 판은7.2초에 시작해23명중·6실패,1652점이었다. 둘째 판은조회·대기 등에45모델 호출을 사용하고58.2초에야 시작했으며, 명중·실패가 모두0이었다. 두 판 모두 시작했으나 한 판의 개선과 다른 판의 퇴행이 함께 있어 일관된 성능 회복으로 보고하지 않는다. 초기 모양이 비슷해도 서로 다른 시드의 점수 차이를 그대로 counterfactual advantage로 사용해서는 안 된다.

최종 파일은 `.tools/context-budget-v11/output-v10/gga-context-budget-results`에 있다. transitions.jsonl·episode.json·live-results.json·plan.json·status.json·comparison.json·environment.json을 회수했다. 입력별 분석은 `.tools/context-budget-v11/input-analysis.json`이다. 전체16게임×2시드의 중간 후보 버전3도 완료·보존했지만, 일부 다른 게임은 퇴행했으므로 전체 게임의 개선을 주장하지 않는다. 이전 후보 중 높은 점수만 골라 최종 성능으로 보고하지 않는다.

## Counterfactual·COMA 적용 판단

[COMA 원 논문](https://arxiv.org/abs/1705.08926)은 중앙 critic으로 Q를 추정하고 같은 시점의 다른 agent 행동을 고정한 채 한 agent의 대안 행동을 평균한 baseline으로 기여를 평가한다. 실제 모든 대안을 매번 실행하는 대신 critic으로 비교하는 방식이다.

현재 main→sub-agent→main은 순차 호출이다. 이 구조에서는 한 호출을 바꾸면 이후 tool 결과와 모델 응답도 달라진다. 제안은 특정 결정 전의 관측·메모리·실행 stack·입력 상태를 고정하고, 직접 행동/조회/실험/위임/대기를 분기시켜 **이후 정책을 각각 다시 실행**하는 것이다. 동일한 남은 시간 예산의 실제 성과와 호출 비용을 비교하면 필요한 탐색과 불필요한 탐색을 구분하는 자료를 얻을 수 있다. 이것을 원형 COMA와 동일한 구현이라고 부르지 않는다.

현재 scene_snapshot은 공개 관측 저장 도구이며 환경 복구 도구가 아니다. 중간 상태의 counterfactual 실행에는 게임 상태·시간·RNG·입력·에이전트 문맥의 복제 또는 검증된 reset/prefix replay가 추가로 필요하다. 이 분기 실행기는 이번 교정에서 구현하거나 학습하지 않았다.

우선 실제 성공/실패 분기의 차이로 조건 판단 SFT·선호 자료를 만드는 것이 적절하다. 이후 실제 정책에서 수집한 후보의 호출 단위 PPO/GRPO로 연결하고, 분기 실행 비용이 병목일 때 COMA에서 아이디어를 가져온 Q critic을 고려한다. [GRPO 원 논문](https://arxiv.org/html/2402.03300v3)은 별도 critic 대신 그룹 점수로 baseline을 추정하지만, 전체 episode 후보 비교만으로 특정 호출의 기여가 분리되는 것은 아니다. 강제로 후보 종류를 지정해 수집한 자료를 그대로 on-policy PPO 표본으로 취급해서도 안 된다.

보상이 모두0인 실패만 있으면 COMA를 붙여도 좋은 대안에 대한 정보가 생기지 않는다. 성공 시연과 전환 판단을 먼저 확보해야 한다. PPO는 사용자 지시대로 계속 보류한다.
