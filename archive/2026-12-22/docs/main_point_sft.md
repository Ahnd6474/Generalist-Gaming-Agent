# main 반환 후 행동 SFT와 좌표 head

2026-12-14 서버 /home/kasm-user/Generalist-Gaming-Agent에서 실행한다.
현재 상태는 runs/main-point-sft-v1/run-state.json 및 data/state/main_point_sft.json을 따른다.
D: 정식 로컬 디스크가 연결되지 않아 C: 미러를 대신 수정하지 않았다.

## 구현

training/main_action_data.py는 main이 coach/critic 반환 결과를 받은 실제 입력 형식
(returned_results, 공개 화면·조작법·held/program)을 구성하고 실행 행동을 정답으로 만든다.
정답은 critic 호출 자체뿐 아니라 클릭, 마우스 유지 sequence, 키 유지, 생산적인 program의 skip이다.
학습 정답의 좌표·영역·판독기 값은 provenance/target에만 저장하고 요청에 추가하지 않는다.

training/point_head.py의 PointHead는 Qwen 시각 토큰과 main 문맥을 받아
공간 attention 및 patch 안의 offset으로 연속 좌표를 예측한다.
학습 좌표는 x/(원본너비-1), y/(원본높이-1)이다.
loss는 좌표 MSE + .02×가장 가까운 patch의 CE다.
숫자로 생성된 JSON을 파싱해 MSE를 걸지 않고 미분 가능한 head 출력에 직접 건다.
head 특징 추출에는 action의 xy/x2/y2를 제거해 정답 누출을 막는다.

training/grounded_policy.py는 추론 때 main의 pointer 동작 좌표를 학습된 head로 채운다.
tool·키·버튼·호출 선택은 Qwen main이 결정하며 고정 라우터나 게임별 좌표 lookup을 넣지 않는다.
sequence의 각 pointer step, click/move/drag/scroll을 처리한다.
head의 저장 파일은 trunk SHA 및 두 전처리 해상도와 결합해 잘못된 조합을 거부한다.
실제 게임에 head를 연결해 평가하며 오프라인 좌표 loss만으로 성공을 주장하지 않는다.

**두 단계 SFT**다. 먼저 Qwen LoRA를 행동 CE + 정책71 token-KL penalty로 학습하고,
그 뒤 고정한 post-CE Qwen 특징에서 좌표 head를 MSE로 학습한다.
현재 MSE는 head를 업데이트하며 Qwen trunk까지 end-to-end로 역전파하는 실행은 아니다.
신규 좌표 head에는 정책71 대응 head가 없으므로 그 좌표 분포의 KL을 유지했다고 주장하지 않는다.
head는 결정적 연속 출력이어서 기존 token-only PPO와 호환되지 않는다.
해당 모드에서 log_distribution을 호출하면 오류를 내며, 향후 RL에는 연속 좌표 확률/ratio 연결이 필요하다.

## 데이터와 검증

최종 데이터 .tools/main-action-data-v4: train513 / validation158.
독립 이미지 묶음이며 정확 이미지 중복0, Cavebots 라벨0,
main 반환 문맥514개, 최대 target41token으로 기존96token 생성 제한 안에 든다.
감사 .tools/main-action-data-v4-audit.json, 파일SHA manifest.json.
v1/v2 실패 기록과 v3에서 교체한 데이터는 보존하며 최종 v4와 구별한다.

합성 GUI는 실제 browser 이벤트를 검증한다. 버튼 위치·화면 크기·조작 종류를 바꾸고,
교사의 수치 좌표를 main 요청에 넣지 않는다.
실제 Asteroid 교사는 공개 screenshot의 red component를 조준한다.
학습 seed916201~916204, 검증917201~917202,
각31개 pointer 장면에서 실제 입력 수락·program 이후 left 유지·episode 진행을 검증한다.
이는 약한 pixel 교사이며 최적 행동이나 개별 탄환 명중의 완전한 인과 귀속을 주장하지 않는다.
이전 탄환의 효과가 겹칠 수 있다는 한계를 각 provenance에 명시한다.
발사 sequence는 마지막에 즉시 해제하지 않아 다음 추론 중에도 입력이 유지된다.

세 공식 train 게임의 시작 입력도 fresh browser에서 검증했다.
독립적으로 영역 전체를 검증하지 않은 시작 bbox는 정제에서 제거하고,
실제로 클릭해 검증한 정확한 point target은 유지했다.
train.raw.jsonl과 manifest의 curation 항목에 원본 및 정제 내역을 보존했다.

tests/test_point_head.py와 기존 delegation/policy/aligned-rollout 검증 총41개 통과.
좌표 정답 누출 방지, MSE gradient/mask, 가변 patch padding, malformed 출력,
head 학습·저장복원, trunk/preprocessing 결합, main 반환 문맥을 검사했다.
.tools/main-point-regression-final.log.
실제 A6000 Qwen smoke에서도 시각252×2560 특징, MSE 역전파·가중치 변경,
저장·재로드를 검증했다(.tools/point-head-smoke-v1).

## 고정 실험

부모는 두 GPU A/B 이전 공통 정책730이다. 직전 B744를 누적하지 않는다.
parent, 데이터 manifest 및 실행 소스SHA는 protocol.json에 고정했다.
원래 checkpoint/최고 모델/reference71은 보존한다.

- GPU0: 부모730 기준 평가, GPU1: SFT. SFT 뒤 두 GPU에서 head 사용/미사용 평가를 병렬 실행한다.
- main CE96step, batch4, 새 SFT Adam/LR1e-5, reference71 beta.02.
  부모 PPO Adam moment는 새 목적함수에 그대로 사용하지 않고 명시적으로 초기화한다.
- batch는 native fire/합성 pointer/키·skip/시작으로 구성하고,
  매4step은 기존 train-only main-call/critic-return 정답을 replay한다.
- CE step16마다 checkpoint를 보존하고 after-main-ce도 따로 저장한다.
- head는 post-CE 특징 train최대320 / validation최대96을 cache한다.
  AdamW LR.001, batch16, 800step. 100step마다 검증 MSE로 best head/optimizer를 함께 고른다.
- main의 텍스트 생성은65536pixels, 좌표 특징 추출은262144pixels.
  모든 비교의 graph prompt와 실행기, 텍스트 해상도는 같다.
- 게임 평가는 새918001~918004: train게임 각각2시드60초,
  이번 학습에서 제외한 Cavebots4시드120초. 이전914시드 평가는 학습에 사용하지 않는다.
- 부모730 / SFT+head / 같은 SFT trunk에서 head 미사용의 세 조건을 비교한다.
  별도32개 main 직접 응답 검증 및 teacher-action 조건부 head 좌표 검증과 실제 게임을 구분한다.
- 실제 게임은 unpaused inference이며 force-start/teacher 좌표를 넣지 않는다.
- 전체 ceiling120분, 완료 후 자동 장기 학습을 시작하지 않는다.

## 상태와 결과 위치

학습·평가·저장본 검증을 모두 완료했다. 실제 결과는 아래에 기록했다.

runs/main-point-sft-v1:
protocol.json / run-state.json / before / train / after-head / after-language.
각 progress.json과 로그, evaluation.jsonl, supervised-probe.json을 확인한다.
train/ce-updates.jsonl, point-updates.jsonl, head-validation.jsonl,
after-main-ce, ce-step-*, final을 보존한다.
전역 상태 data/state/qwen_training.json / main_point_sft.json,
supervisor 로그 data/state/main_point_sft_v1_supervisor.log.

실행 중 고정 소스 수정이나 중복 실행을 하지 않는다.
현재 runner는 새 실행 전용이다. 실패 시 저장된 CE checkpoint·원시 로그를 먼저 확인하고,
동일 데이터/부모/남은 예산을 명시해 복구해야 한다.

## 별도 무행동 대조 계획

2026-12-14 22:24 KST에, SFT 후 실제 게임 결과를 보기 전에 추가 진단을 정했다.
모든 모델 평가가 끝난 뒤 같은Cavebots918001~918004에서
정확한PLAY1회 후skip만 하는CPU대조를 실행한다.
이 입력은 모델/학습에 제공하지 않고 별도 진단으로 집계한다.
자동으로 쌓이는 점수와 모델의 실제 조작 효과를 구분하기 위한 것이며,
모델 평가와 겹쳐 실행해 시간측정을 바꾸지 않는다.
원시기록은 passive-control/results.json 및 .tools/rl-behavior-audit/passive-918*에 보존한다.

## 실제 결과 — 완료

2026-12-14 22:44 KST 전후에 학습과 세 조건의 모델 게임 평가가 모두 정상 종료했다.
CE96step과 좌표 head800step을 실행했고, 사전에 정한 검증 MSE 기준으로 head100step을 선택했다.
최종 복합 체크포인트 버전은827이다.
모델 게임 평가30판, 별도 무행동 대조4판을 완료했다.

**main 행동 SFT의 실제 게임 향상을 확인했다. 좌표 head의 추가 효과는 게임마다 달랐다.**

### 실제 게임 원점수 평균

| 게임 / 제한시간·시드 수 | 부모730 | 행동 SFT만 | SFT + 좌표 head |
|---|---:|---:|---:|
| Off Line /60초·2 |46.0|46.5|64.0|
| Asteroid /60초·2 |5|855|825|
| Blarglike /60초·2 |1|1|1|
| Cavebots /120초·4 |24.75|46.75|110.25|

미시작 raw_best=null은 평균에서0으로 포함했다. 서로 다른 게임의 점수를 합산하지 않았다.
Blarglike 원점수1은 normalized score0인 초기 수준으로, 진행 능력의 개선은 확인되지 않았다.
Asteroid normalized mean은 .000868→.148438(SFT만)/.143229(head),
Cavebots는 .041250→.077917/.183750이었다.

Asteroid 개별 점수는 [0,10]→[740,970]→[920,730]이다.
입력 기록과 실제 화면에서 왼쪽 버튼을 유지하며 발사하고 돈을 얻는 것을 확인했다.
교사나 강제 시작 입력을 모델 평가에 제공하지 않았다.
같은 SFT 가중치에서 head를 쓰면 한 시드는 높아지고 다른 시드는 낮아졌다.
따라서 Asteroid 향상의 주된 근거는 올바른 발사 행동을 배운 main SFT이며,
head가 항상 추가 우위를 준다고 결론 내리지 않는다.

Cavebots는 [99,0,0,0]→[117,0,0,70]→[110,108,110,113]이었다.
10초 이내 playing 관측은1/4→1/4→4/4,
head 사용 시 최초 관측은 [9.6,9.6,9.6,6.4]초였다.
평균 메뉴 체류도89.575초→72.075초→8.2초로 감소했다.
시작 지연과 실패를 포함한 실제120초 플레이 점수가 개선됐다.
이번 결과로 확인한 범위는 시작과 짧은 플레이이며 건설·자원 운용 전략은 추가 평가가 필요하다.

같은 Cavebots4시드에서 정확한PLAY1회 후skip만 한 별도 대조는 모두94점,
평균 normalized score .156667이었다.
head 모델의110.25점/.183750은 이 대조보다 높았다.
이 외부 시작 입력은 별도 진단에서만 사용했고 모델의 학습·평가에 넣지 않았다.

### 반환 후 행동과 좌표 검증

같은 검증32개 입력에서 좌표를 제외한 정답 JSON 파라미터 일치는11/32→31/32였다.
실제 좌표가 필요한27개 중 지정 영역 적중은
부모0/27→SFT만10/27→head15/27이었다.
이 수치는 검증용 직접 main 응답이며 실제 게임 점수와 별도로 집계했다.

정답 action 종류를 조건으로 주되 xy를 제거한 head 검증96개에서는
정규화 좌표 MSE .02690735→.00403318, 영역 적중1/96→52/96이었다.
CPU로 저장 head를 다시 계산한 MSE .004033182도 GPU 결과와 일치했다.
800step 최종 상태보다 검증 MSE가 좋은100step을 선택했으며
head 가중치와 Adam moment도 그 시점으로 함께 복원했다.

선택된 head의 검증 유형별 결과:

| 유형 | 지정 영역 적중 | 정규화 MSE |
|---|---:|---:|
| 합성 발사 대상 |19/19|.000592|
| 합성 버튼 |25/28|.000440|
| 실제 Asteroid 교사 선택 대상 |8/49|.007421|

실제 적은 작고 여러 개가 동시에 보인다. 마지막 행은 교사가 고른 특정 적 영역과의 일치다.
다른 유효한 적을 조준해도 이 지표에서는 불일치가 될 수 있으므로,
이를 전체 실제 명중률로 해석하면 안 된다.
정밀한 실제 대상 라벨, 다중 정답 평가, 작은 물체의 좌표 보정은 계속 보강할 부분이다.
합성 GUI의 좋은 결과를 모든 실제 게임으로 확대하지 않는다.

### 실행과 지연

세 조건의 fallback은 부모27/357결정, SFT만12/315, head3/261이었다.
부모의 unknown internal operation 형식 오류가 감소했다.
남은 Blarglike 실패에는 critic/perceive의 긴 호출 JSON이96token에서 잘리는 사례가 있다.

Asteroid 평균 결정 추론 시간은 부모2.042초/SFT만2.899초/head3.365초였다.
head는 높은 해상도의 추가 forward를 사용하며 이 시간은 게임이 계속 도는 실제 평가에 포함했다.
발사를 바로 해제하지 않는 sequence가 추론 사이에도 입력을 유지하는 것을 확인했다.
Cavebots의 main→critic→main 호출도 실제로 남아 있어 graph 경로가 제거된 것은 아니다.
평가 중 학습이나 강제 라우팅을 하지 않았다.

구체적인 성공·남은 실패는 behavior-cases.json과 각 episode의
transitions.jsonl/관측 이미지에 보존했다.
main의 숫자 출력과 head가 조정한 실제 좌표도 calls.coordinate_head에 기록된다.
head는 실제 게임에서162개 main 호출에 적용됐다.

### 저장본 검증 및 사용

completion-verification.json에서 다음을 검증했다.

- 부모·고정 소스·정책71 reference 파일 불변, 평가 중 LoRA와 head 불변
- CE96개의 실제 가중치 변경 체인, 보상 sample0·게임EMA 불변
- 새 SFT Adam의 모든 저장 parameter step96, 선택된 head Adam step100
- 학습 가중치·optimizer·RNG 유한성, CE 후와 head 학습 후 LoRA tensor 동일
- main/좌표 head SHA 결합, 저장 head의 CPU 검증 재현, 세 조건 각10판 정상 평가
- head 사용 조건에서 실제 좌표 예측 적용, 미사용 두 조건에서는 적용0

LoRA SHA:
fc5f83ae005d0b8543c2e349ef4e5e803bb50167c726700594b83e5970d61ec1
head SHA:
379c5333c7f884956cc7692f2dd20efd331b6f50e19e28521200a6a95f6feafe

최종 경로는 runs/main-point-sft-v1/train/final.
after-main-ce와16step 간격 CE checkpoint도 보존했다.
GroundedQwenPolicy로 restore한 뒤 load_head(checkpoint), point_enabled=True로 사용한다.
기존 token-only PPO에 그대로 연결할 수 없으며 좌표 분포의 확률/ratio 연결은 별도 구현 대상이다.

41개 회귀 테스트와 최종 Ruff 검사가 통과했다.
실험은 단일 SFT seed, 게임당2시드/Cavebots4시드의 짧은 공개 게임 평가다.
hidden Kaggle test 성능이나 장시간 전체 게임 성능으로 확대하지 않는다.
새 장기 학습으로 자동 전환하지 않았다.
