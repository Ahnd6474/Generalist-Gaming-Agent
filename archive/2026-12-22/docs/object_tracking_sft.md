# 객체 선택·반복 조회 교정과 Pong 추적 SFT

2026-12-15 SFT96회와 실제 게임48판 비교를 완료했다. 도구 지표와 Pong/Breakout은 개선했지만 전체 게임 성능은 하락했다.
정책1176을 부모로 추가96update SFT해 정책1272를 저장하고, 실제 게임48판을 비교했다.
D: 작업 경로가 연결되지 않아 기존 SSH 서버 /home/kasm-user/Generalist-Gaming-Agent 에서 작업했다.

## 실행기 수정

- 객체 ID를 불투명한 문자열로 만들고 공개 화면마다 객체 순서를 섞는다.
- 카드에 현재 보이는 상태, 선택 가능 여부, 공개 관측으로 기억한 face_group, 격자 위치를 제공한다.
- 일시적으로 격자 검출이 빠져도 이전에 검출한 위치의 테두리가 현재 화면에 보이면 유지한다.
- 열린 카드/맞춘 카드 클릭을 거부한다. 다른 정답 대상으로 자동 대체하지 않는다.
- 같은 관측에서 vision을 반복 요청하면 새 내부 모델 호출 대신 skip으로 다음 정상 관측을 받는다.
- 요청한 vision은5초 동안 정상 관측에서 갱신한다. 별도 비밀 스크린샷을 추가하지 않는다.
- track_paddle은 공개 컨트롤과 픽셀로 조작 가능한 패들·공이 확인될 때만 동작한다.
  정상 관측의 공 속도와 벽 반사를 이용해 도착점을 예측하고 패들을 이동한다.
  최대10초/64step 후 main으로 복귀하며 시작/서브 키를 대신 누르지 않는다.
  Pong에서는 상대 패들의 현재 공개 위치로 타격 각도를 조절한다. 네이티브 상태값을 읽지 않는다.

새 구현은 submission/grounded_tools.py, training/grounded_tool_agent.py 에 분리했다.
기존 실험용 public_tools.py/tool_namespace.py 와 기본 정책 진입점은 보존한다.

## 교정 자료와 SFT

.tools/object-tracking-data-v2: train847 / validation398.
객체 선택 train292(main76/skill216), validation120(main36/skill84).
상단왼쪽·하단오른쪽·오른쪽상단 등 명시된 공간 목표를 사용해 ID와 목록 위치를4가지로 바꾼다.
현재 자료에서는 유일한 face_group 매칭 목표 사례가 생기지 않았다. 페어 전략을 새로 학습했다고 주장하지 않는다.
반환 후 행동·반복 조회에서의 복귀·비선택 객체 거부 후 복구·직접 입력·추적 도구 선택을 포함한다.

기존12게임 성공시연의 공개 관측에서 실제 도구를 재실행한 교정 결정 쌍이다.
원래 성공 시연은 상태를 이용한 교사로 만들었고, 새로운 도구 선택 정답에 비공개 상태를 넣지는 않는다.
새 시드의 Pong 공개 픽셀 교사60초 시연3개를 별도 표시했다.
점수0–0/1–0/1–0은 제어기 부품 시험이며 Qwen 성능/승리 증거가 아니다.
train/validation 시드·이미지 중복0, 평가 궤적은 학습에 읽지 않는다.
초도v1은 객체 선택 검증 coverage 결함으로 보존하고 학습에서 제외했다.

96update×8call: 신규6개(객체 선택 main/skill각1·반환1·추적1·직접행동1·조회/복구1)
+ 기존 graph역할1 + 공식/합성 복습1. Adam LR1e-5/clip1.
CE + 정책71 고정 full-vocabulary KL beta.02; 언어 LoRA만 학습한다.
좌표용 LoRA1080/head1080은 따로 고정하며 MSE 재학습은 하지 않는다.
고정 입력의 좌표 features를 전후 동일 SHA로 검증한다.
체크포인트 runs/object-tracking-sft-v1/train/final 저장 완료(정책1272).

## 사전 등록한 실제 게임 비교

8종 Pong/Breakout/Memory/Target/Maze/Tower/Asteroid/Cavebots × 새 시드1265001/1265002 ×3조건.
parent_old=1176+기존 namespace 실행기,
parent_corrected=1176+수정 실행기,
sft_corrected=1272+동일 수정 실행기.
모든 조건의 좌표 매핑1080/temperature.6/tokens128/calls4/depth3 동일.
Pong·Maze120초, 다른 게임60초, 실제 시간 동안 게임을 멈추지 않는다.
Qwen은 교사 시작 없이 도구 호출과 실제 입력을 직접 선택한다.

GPU1은 SFT, GPU0은 부모32판을 시드별로 조건 순서를 교차해 평가한다.
학습 후 후보16판을 두 GPU의 공유 작업 큐로 분배한다.
소스 SHA/언어·좌표 가중치/48개 케이스 완결성을 검증한다.
독립 검증36개는 목록 첫 항목이 정답이 아닌 객체 목표24개+복귀6개+추적6개다.
실제 게임의 첫 항목 선택 자체는 오답 라벨이 아니므로 별도 기술 지표로 보고한다.
게임별2시드의 제한된 비교이며, 실행기 수정 묶음의 효과를 개별 기능의 인과 효과로 해석하지 않는다.
과거60초 Pong 점수와 이번120초 점수를 직접 이어 비교하지 않는다.

완료 상태: runs/object-tracking-sft-v1/owner-state.json, train/progress.json.
실행기/학습/평가 소스 동결본: .tools/object-tracking-sft-v1/source/manifest.json.
PPO는 중단 유지. 자동 기본 모델 승격/commit/push/추가 다운로드는 하지 않는다.

관련 회귀검사105개와 신규/수정 소스 Ruff 검사를 통과했다. 별도의 collector suite는 ML환경에 pyarrow가 없어 실행하지 않았다. 이번 변경은 collector에 적용하지 않았다.


## 체크포인트 사용

새 final은 언어 adapter이며 별도 point_head 파일을 복사하지 않는다.
FastFrozenToolPolicy에서 restore(final) 후 configure_grounding(runs/runtime-sft-v2/train/final)을 호출한다.
기본 GroundedQwenPolicy로 final의 head를 직접 읽으면 안 된다.
수정 실행기는 GroundedToolAgent 또는 연구용 submission/grounded_tool_entrypoint.py로 선택한다.
이 진입점은 저장소 training 패키지에 의존하며 독립 Kaggle 제출 번들은 아니다.
런타임의 지연 실행/host tool 궤적은 inference-only이며 PPO 학습 입력으로 바로 사용하지 않는다.

결과 집계와 저장본 검증:

```bash
.tools/graph-node-eval-env/bin/python -m scripts.summarize_object_tracking
CUDA_VISIBLE_DEVICES= .tools/graph-node-eval-env/bin/python -m scripts.verify_object_tracking
```

GPU0/1의 실행 시점, 워밍업, 동시 학습 부하가 다르므로 지연 수치는 별도 통제된 벤치마크로 해석하지 않는다.
생성 당시 augment 소스는 unused ROOT import 제거 전 SHA이며
.tools/object-tracking-sft-v1/generator-at-augmentation.py에 정확한 원본을 보존했다.
현재 실행 소스와 알고리즘/CLI는 같고 import 제거만 다르다.

## 완료 결과

105회귀검사/Ruff 및 저장본 검증을 통과했다. 모든 소유 학습·평가 프로세스와 프로세스 그룹이 종료됐다.
PPO는 중단 유지, 새 실행기/모델을 기본 정책으로 승격하지 않았다.

| 지표 |1176 기존|1176 수정 실행기|1272 추가SFT|
|---|---:|---:|---:|
|8게임 macro|0.165823|0.149282|0.112984|
|수집6종 macro|0.195125|0.183048|0.135089|
|공식2종 macro|0.077917|0.047986|0.046667|

기존 대비 최종 macro 변화는 -31.9%다. 48판 중 시작 실패도 제외하지 않았고, 해당 정규화 점수0을 포함했다.

| 게임(두 시드 원점수) |1176 기존|1176 수정|1272 SFT|
|---|---:|---:|---:|
|general_pong_v1|[0, 0]|[1, 2]|[1, 2]|
|general_breakout_v1|[70, 80]|[20, 10]|[120, 182]|
|general_memory_v1|[3, 3]|[2, 0]|[1, 0]|
|general_target_v1|[1199, 1684]|[1555, 1421]|[942, 589]|
|general_maze_v1|[0, 0]|[0, 0]|[0, 0]|
|general_tower_v2|[0, 0]|[None, 0]|[0, 0]|
|asteroid_capitalist|[0, 720]|[0, 40]|[0, 0]|
|cavebots|[56, 56]|[56, 55]|[56, 56]|

Pong/Maze120초, 나머지60초. Tower의None은 미시작/유효 원점수 없음이며 정규화0으로 포함했다.
Pong120초 득실점은 기존0–3/0–2 → 수정1–1/2–0 → SFT1–0/2–0이다. 네이티브 won은모두False여서 경기 승리로 주장하지 않는다.
Pong의 Qwen호출은 수정20/24회에서 SFT11/11회로 줄었고, 추적 제어는172/87회에서230/225회로 늘었다. SFT추적 처리 중앙값은 약60ms이나 전체Qwen호출은 여전히약2초다.
스크립트 교사3개 시드0–0/1–0/1–0은 별도 부품시험이며 위 실제 Qwen 결과와 구분한다.

### 고정 검증36문항

| 지표 |1176|1272|
|---|---:|---:|
|CE|0.362720|0.040517|
|엄격 출력 일치|2/36|19/36|
|도구 이름 일치|4/33|31/33|
|명시된 비첫항목 목표 선택|4/24|11/24|
|첫 항목 오선택|3/24|3/24|
|선택 가능한 카드 선택|10/24|22/24|
|반환 후 재조회|1/6|0/6|
|추적 도구 선택|3/6|5/6|

객체 목표 정확도는 개선했지만 첫 항목 오선택의 절대 건수는 줄지 않았다. 편향 완전 해결로 주장하지 않는다.
공간 목표24문항은 같은 공개 장면의 ID/순서 변형을 포함한다. 24개의 독립 게임/장면 성공률이 아니다.
일부 실게임에서 첫 항목을 고르는 것 자체는 정답일 수 있으므로 실제 로그의 첫 항목 선택 비율을 오답률로 해석하지 않는다.

### 실제 행동에서 남은 문제

| 전48판 조건별 합계 |1176 기존|1176 수정|1272 SFT|
|---|---:|---:|---:|
|vision 호출|144|132|38|
|wait_change 호출|12|13|85|
|Qwen 호출|459|423|375|
|invalid decision|16|1|1|

중복조회 시도는 수정 실행기58회에서 SFT1회로 줄었지만, 대기 호출은13회에서85회로 늘었다. 조회를 줄이는 것만으로 생산적인 행동이 늘지는 않았다.
Target에서는 대기 호출0→13회, 실제 클릭61→37회가 점수 하락과 함께 관측됐다. 개별 원인의 인과 효과를 별도 ablation으로 확정한 것은 아니다.
Memory는3/3→2/0→1/0쌍으로 떨어졌다. 신규 자료에는 유일한 face_group 매칭 목표 사례가 없었고, 도구ID 선택 학습이 짝 기억·탐색 전략의 학습을 대신하지 못했다.
카드/객체 종류는 공개 픽셀 heuristic이다. 일반 Target/UI의 기하 패턴도 card로 분류할 수 있어 실게임의 selectable/card 집계는 진짜 객체 종류의 정답 라벨이 아니다.
Maze/Tower는 계속0이고, Cave의56점은 시작 후 초기 진행이지 전략 승리 증거가 아니다.
다음 개선은 생산적 직접 행동/대기 선택 교정, 연속 공개 관측으로 짝 매칭을 학습하는 자료, 게임별 회귀를 막는 복습 비율 검증이 우선이다. 이번 요청에서는 후속 학습을 자동 시작하지 않았다.

### 저장본과 보존 검사

언어 SHA: cad0c38a2b02bb897f90c683fbe255777189f25d153c6d6952b75f474b7288c9.
새Adam96step·저장 tensor finite·모든 표집의 양의gradient·기존 baselines/optimizer/RNG 보존·정책71 및 기존827/838/959/1080/1176 자료 보존을 확인했다.
별도 고정 LoRA1080/head1080과 같은 입력의 좌표features는 전후 동일하다. final에 point_head.safetensors가 없는 것은 의도다.
검증: .tools/object-tracking-sft-v1/final-verification.json, final-tests.json, final-ruff.json, completion.json.
원자료·결과: runs/object-tracking-sft-v1/comparison.json/md, 각arm/results.json과 native transitions.jsonl.
원본 source SHA와 생성기 원본 보존까지 확인했다. C:미러 작업/commit/push/추가 다운로드는 하지 않았다.
