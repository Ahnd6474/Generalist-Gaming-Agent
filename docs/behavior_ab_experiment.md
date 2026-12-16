# 보상 귀속·진행 균형·좌표/반복 교정 A/B

2026-12-14, 서버 /home/kasm-user/Generalist-Gaming-Agent에서 실행한다.
현재 단계와 완료 여부는 runs/ppo-ab-behavior-v1/run-state.json을 따른다.
D: 정식 로컬 디스크가 연결되지 않아 이 작업을 C: 미러에 대신 적용하지 않았다.

## 비교 조건

부모는 종료된 장기 PPO의 정책730(checkpoints/slot-0)이다.
A/B 최초 trainable SHA는 8f26f0960b825e55411b18d8c8fc208bd73fdedd703247fe7feebd2cee35c522,
full Adam SHA는 575a030536523d6724a23d2e54ce1314f6708e9aae26e494fe5b7a29c93eda6e로 같다.
A는 GPU0, B는 GPU1을 사용하며 각 프로세스 메모리 한도는21GiB다.
이는 한 정책의2GPU 동기학습이 아니라 같은 부모에서 출발하는 독립 비교다.

| 조건 | A | B |
|---|---|---|
| 수집/귀속 | 기존 rollout | 실행 직전 이전 행동 interval을 닫음 |
| 영상 | 65536 max pixels | 262144 max pixels |
| 시작 보너스/실패 | +.05/-.1 | +.005/-.01 |
| 메뉴 시간 비용 | .001/초 | .00005/초 |
| 호출/토큰/추론시간/invalid 비용 | 기존 | 기존의1/10 |
| 진행 보상 | 기존 normalized delta | OffLine×1/Asteroid×100/Blarg×1000, interval당 .1 cap |
| 반복 피드백 | 기존 | 공개 controls/좌표계/실행ack/반복횟수 |
| 반복 패널티 | 없음 | 반복≥4 + 진행0 + 화면변화<.006 + playing일 때만 -.00005 |
| 별도 교정CE | 없음 | 검증 데이터8배치, 배치6행, LR1e-6 |

게임 benchmark score와 raw_best는 변경하지 않는다. 보정은 학습 reward에만 적용한다.
B의 runtime은 강제 클릭/강제 subagent 호출/정답 좌표 lookup을 사용하지 않는다.
critic/perceive 사용, 새 행동 선택 및 memory 기록을 공개 정보로 유도한다.
최초 실패 교정은 시작 단계의 도움일 뿐 전투/조작 능력 개선을 보장하지 않는다.

공통 PPO는 clip.2/old-policy targetKL.02/최대2epoch/전체호출256 이하 full batch,
LR5e-7이다.6round×2episode=12판, 게임당4판/60초.
targetKL 조기종료가 발생하면 실제 optimizer step 수를 보고한다.
Reference 정책71의 기존 SHA/beta.02/frozen 상태를 유지한다.
정책71 KL은 penalty만 적용하고 누적 KL hard cap은 없다.
기존 MC return/역할EMA advantage를 유지하며 value head/GAE를 추가하지 않았다.
B의 해상도 전환은 명시적 allow_resolution_change flag만 허용하며
나머지 checkpoint hyperparameter/SHA/optimizer 검증은 유지한다.

## 데이터와 평가

.tools/behavior-corrections-v2/manifest.json과 각 파일SHA를 검증한다.
정확중복 제거 후54개 train:
synthetic 좌표24 + 실제 browser 시작검증6 + 반복 main12 + 사실 기반 critic12.
추가 synthetic 좌표8개는 평가 전용이다. 동일 화면 정답은 요청 텍스트에 넣지 않는다.
Cavebots 데이터/좌표를 교정학습에 포함하지 않는다.

학습 시드는912001~912012다.
학습 전/후 평가는 동일한 새 시드914001/914002에서
Off Line/Asteroid/Blarg각60초, 학습하지 않은 Cavebots는914001~914004각120초다.
모델이 스스로 시작하고 플레이하며 외부 oracle 시작 입력은 없다.
비교는 같은 시드에 대해 raw/normalized 점수와 시작 성공/메뉴체류/진행시간,
반복, 실행오류, 노드호출, memory, 추론지연을 함께 본다.
마지막 Cavebots는 A학습가중치+B실행기, B학습가중치+A실행기의 교차평가도 수행해
단순 실행기 교체와 가중치 학습 효과를 구분한다.
묶음 처치 비교이므로 개별 보상/해상도/교정 데이터의 인과효과를 각각 주장하지 않는다.
게임별2시드/Cave4시드의 짧은 pilot이며 hidden Kaggle test나 광범위 일반화 성능이 아니다.

실행 ceiling은 별도120분이다. 기존72시간 run의 마감을 늘리거나 부모를 덮어쓰지 않는다.
종료 조건은 각 arm12학습판+before/after/cross평가 완료이며 ceiling까지 계속 학습하지 않는다.

## 검증과 운영

실제브라우저 .tools/aligned-live-probe-v3/verified.json:
기존A는 올바른 클릭800650 다음의 잘못된 클릭640540에 시작보상을 줬다.
B는 올바른 클릭에만 주며 1.4초 모델지연 측정도 보존한다.
reward-only boundary는 get_observation을 호출해 정책 handout latency를 초기화하지 않는다.
D3 최초 입력전 화면은 그대로 다음 정책에 주지 않고 effect 이후 frame을 기다린다.
늦게 생성돼 실행하지 못한 응답은 reward=None으로 격리한다.
11개 새 테스트 포함124회귀 통과:
.tools/behavior-ab-regression-final.log.
기존 원본 소스는 .tools/pre-ab-v1-source에 보존한다.

- protocol.json: 비교 조건/원본·데이터·소스SHA
- A/initial-proof.json, B/initial-proof.json: 같은 부모weights/Adam 및 frozen ref71
- A/progress.json, B/progress.json: phase/저장버전/실제 업데이트 수
- A/evaluation.jsonl, B/evaluation.jsonl: 실제 게임별 원시결과
- 각episode/transitions.jsonl: 관측/행동/보상별항/귀속/모델호출
- A/learning.jsonl, B/learning.jsonl: 실제 PPO update
- B/supervised-updates.jsonl: 실제 교정CE update
- 각arm/latest.json → checkpoints/slot-*: 체크포인트
- A.log, B.log: worker
- data/state/ppo_ab_behavior_v1_supervisor.log: supervisor
- data/state/qwen_training.json, ppo_ab.json: 현재실행포인터
- comparison.json: scripts/summarize_behavior_ab.py로 원시기록에서 생성

실행 중 중복시작/소스변경을 하지 않는다. 소스SHA guard가 있으며 arm실패시 다른arm도 중단한다.
정상중단 후에만 scripts/run_behavior_ab.py --resume으로 남은 고정예산 안에서 재개한다.
기존 장기학습 재개명령을 현재 A/B에 사용하지 않는다.
자료 수집/삭제/commit/push는 이 작업에 포함하지 않는다.

## 별도 무행동 대조 진단

학습 후 점수를 보기 전인2026-12-14 20:36KST에 추가 진단을 정했다.
A/B 본 평가 완료 후 같은 새Cavebots4시드914001~914004에서
정확한PLAY1회 후skip만 하는CPU대조를 실행한다.
목적은 자동으로 쌓이는 생존 점수보다 실제조작이 나아졌는지 확인하는 것이다.
이 외부 시작 입력은 모델평가/학습에 넣지 않으며 모델 점수로 집계하지 않는다.
동시 게임의 시간측정에 영향을 줄 수 있어 본GPU실험과 겹쳐 실행하지 않는다.
기존 .tools/probe_cave_passive.py를 그대로 사용하고 원시자료를 보존한다.

## 실제 결과 — 완료

두 worker와 supervisor는 2026-12-14 21:28 KST 전후에 returncode [0,0]으로 정상 종료했다.
양쪽 모두 12판, PPO 6배치, Adam 12 step을 완료했다.
B는 추가 교정 8배치에서 48행을 사용했다. 중복 사용을 제외하면 46개 정답이다.
최종 버전은 A736/B744다. 모델의 실제 게임 평가는 총 48판, 별도 무행동 대조는 4판이다.

**이번 짧은 실험에서 교정 B의 일관된 실제 게임 향상은 확인하지 못했다.**
묶음 처치 비교이므로 개별 수정의 효과를 각각 단정하지 않는다.

### 실제 게임 원점수 평균

| 게임 / 제한시간·시드 수 | A 학습 전 | A 학습 후 | B 학습 전 | B 학습 후 |
|---|---:|---:|---:|---:|
| Off Line /60초·2 |46.5|46.5|46.0|46.5|
| Asteroid /60초·2 |0|0|5|0|
| Blarglike /60초·2 |1|1.5|1|1|
| Cavebots /120초·4 |78.75|70.50|103.25|69.25|

Blarglike 원점수 1은 benchmark normalized score가 0인 초기 수준이다.
미시작 raw_best=null은 평균에서 0으로 포함했고 원시값은 보존했다.
Cavebots의 학습 후 normalized mean은 A .117500/B .115417이다.
B는 학습 중 Asteroid에서 20점과 10점을 얻었지만 새 시드의 향상으로 이어지지 않았다.
Blarglike는 B의 학습 4판 모두 진행 보상이 0이었다.

### Cavebots 가중치 × 실행기 교차 평가

| 가중치 | 기존 실행기 A | 교정 실행기 B |
|---|---:|---:|
| 부모730 |78.75|103.25|
| A 학습736 |70.50|75.75|
| B 학습744 |85.75|69.25|

동일한 B 실행기에서 B 학습은 A 학습보다 -6.50점,
동일한 A 실행기에서는 +15.25점으로 방향이 바뀌었다.
따라서 B 가중치 자체가 일관되게 좋거나 나쁘다고 단정할 수 없다.
B의 최종 설정은 부모730+B 실행기의 103.25점에서 69.25점으로 낮아졌다.
가중치와 실행기의 상호작용 및 실시간 추론 경로 차이가 크다.

같은 4시드의 무행동 대조 평균은 원점수 **94.0**,
normalized mean **0.156667**였다. 개별 원점수는 [94, 94, 94, 94].
정확한 PLAY 입력 한 번 뒤 skip만 하는 별도 진단이며 모델 점수로 집계하지 않았다.
B의 최종 69.25점은 이 대조보다 낮았다.

### 점수 외에 확인한 실패

- B는 Cavebots 4/4판에서 언젠가 시작했지만, 마지막 914004는 **118.2초**에야 playing을 관측해 원점수 1이었다.
  A는 같은 시드에서 미시작, 전체 3/4 시작이었다. 단순 시작 성공률은 이 차이를 숨긴다.
  평균 메뉴 체류는 A35.975초/B30.975초, 평균 playing은 A69.625초/B75.675초였다.
- Cavebots에서 같은 행동을 4회 이상 이어간 실행 행동의 비율은 B평균2.38%, A13.11%였다.
  반복은 줄었지만 점수는 높아지지 않았다. 평균 결정 추론은 B2.508초/A2.014초였다.
- Asteroid 914001 step5는 main→coach→perceive→coach→main으로 **14.80초**가 걸렸다.
  coach가 이동·조준·발사를 제안해도 main은 Space를 실행했다.
  두 Asteroid 평가에서 playing 중 잘못된 Space는 A60회/B12회로 줄었지만 양쪽 모두 0점이었다.
- Cavebots 914001 step3의 **14.29초** 호출 체인에서 critic은 화면의 “Error: can't dig here”를 올바르게 지적했다.
  이후 coach의 Core 위치 추정과 main의 같은 750,370 우클릭은 유효한 목표 선택으로 이어지지 않았다.
  화면 끝 1599,450을 우클릭하는 등 행동이 다양해진 것이 좋은 전략을 보장하지 않았다.
- 학습 후 10판 평가에서 명시적인 memory 갱신은 양쪽 모두 0회였다.

관측 이미지와 실제 응답·행동의 출처는 failure-cases.json 및 각 episode의 transitions.jsonl에 보존했다.
평가 자료로 추가 적응 학습하지 않았다.
현재 남은 문제는 main의 계획→tool 실행 변환, 시각 대상의 grounding, 유용한 노드 결과의 활용이다.

### 좌표와 보상 검증

예약한 synthetic 좌표 8개는 A3/8→3/8, B0/8→0/8이었다.
B의 중심 좌표 Euclidean RMSE는 228.81→231.29px,
축별 평균 MSE는 26175.875→26747.875px²였다.
해상도 증대와 이번 짧은 교정 CE로 좌표 향상을 확인하지 못했다.
현재 좌표 학습은 JSON 좌표 토큰의 CE이며, 별도 xy 회귀 head/MSE 학습 loss는 추가하지 않았다.

보상 귀속은 구현 테스트, 실제 브라우저 재현, 저장된 실제 rollout으로 검증했다.
B의 보상 347행은 구성항 합계와 일치했고,
실행 전에 종료된 11개 sample은 return=None으로 학습에서 제외됐다.
첫 Asteroid 학습판은 진행 +.20/시작 net +.0049175로 진행 신호가 더 컸다.
보상 비율 수정이 유효 행동의 발견·재현까지 보장하지는 못했다.

completion-verification.json의 CPU 검사에서 학습 가중치·Adam·EMA·RNG의 유한성,
모든 Adam parameter step의 부모 대비 A정확히+12/B정확히+20,
가중치 변경 체인과 SHA, 평가 중 가중치 불변, reference71 및 고정 실험 소스 불변을 검증했다.
PPO 사후 oldKL 범위는 A .0000903~.0003883/B .0002889~.0005633,
target .02에 의한 조기 종료는 0회였다. KL 초과로 학습이 막힌 경우가 아니다.
124개 회귀 테스트 통과 후 고정 실험 소스는 변하지 않았다.

최종 체크포인트는 A/checkpoints/slot-1(736), B/checkpoints/slot-1(744)이며 각 latest.json이 참조한다.
기존 장기 run, 최고 모델, 정책71은 보존했다.
이번 실험 뒤 장기 학습으로 자동 전환하지 않았다.
다음 우선순위는 main의 올바른 실행 sequence와 subagent 반환 후 행동 정답,
시각 대상 좌표를 직접 지도하는 데이터와 학습 목표다.
추가 PPO만 오래 돌리거나 반복 패널티만 키우는 방향을 이번 결과로 정당화할 수는 없다.
