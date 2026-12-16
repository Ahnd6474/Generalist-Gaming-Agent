# 전체 게임 학습 준비 완료

기존 서버의 수집 파일과 ML 환경으로 준비했다. 본 학습은 아직 시작하지 않았다.
설정 config/general_training_v1.json, 검증 .tools/general-prepare-v1/verification.json.

## 학습 구성

- 새12게임: Pong, Breakout, Space Invaders, Gravity Flip, Maze,
  Memory Match, Target Shooter, Treasure Dive, Tower Defense, original2048,
  Minesweeper, Laser Reflect.
- 8능력군을 먼저 선택하고 군 안에서 게임을 교대한다.
  매32판은 새게임24판 + 공식3게임 복습8판이다. Cavebots는 학습에서 제외한다.
- 기존 main→sub-agent 호출→복귀 구조를 사용한다. 본 학습에서 호출을 강제하지 않는다.
- 초기 모델은 기존 SFT 정책827. 새 Adam/role EMA로 시작한다.
  고정reference71 beta=.02, PPO clip=.2, old-policy target KL=.02, 2epoch.
  reference KL hard cap은 없다. 두 GPU에서 정책을 복제하고 gradient SUM을 수행한다.
- 72시간 학습 예산/최대4000판 설정이다. 먼저 닿는 조건에서 중단한다.
  저장·최종 평가에는 추가 시간이 필요하며 4000판 완주/점수 향상을 보장하지 않는다.

## 준비·검사 결과

- 고정된 수집 ZIP의 SHA 검증 후 학습용 사본 등록. 원본 변경/새 다운로드 없음.
- GGA BrowserEnv 12게임×2seed=24case: 입력, 점수 reader, 초기화/held-key 해제 확인.
- 실제 terminal을 관측한 것은 Maze/Memory/Target의6case다. 전게임 완주 검사가 아니다.
- 기본 조작 SFT train22/validation16, 이미지 중복0. 기존 main_point_sft.data 및
  reconstruct 로더38행, 이미지 크기·손상·행동schema·좌표 범위 검사 통과.
- 시연은 main의 입력 기술 자료다. 모든 게임의 전문가 궤적/모든 노드의 라벨은 아니다.
  특권 정보를 사용한 미로/카드 종료 검사용 경로는 SFT에서 제외했다.
- PPO·좌표·보상 관련47회귀 및 새 소스 Ruff 통과.
  .tools/general-prepare-v1/regression.log 참조.

### 두 GPU 실제 PPO 검사

| 실행 | 정책 | 누적 Adam step/parameter | 공동 호출 |
|---|---|---|---|
| runs/general-preparation-smoke-v3 | 827→828 | 0→2 | main6/coach2 |
| runs/general-preparation-smoke-v4 | 828→829 | 2→4 | main5/coach1 |

v4는 v3/final에서 가중치·Adam·rank별 RNG를 복원해 이어갔다.
두 rank 일치/유한성/실제 저장/고정reference를 확인했다.
old-policy KL 약.00137/.00150은 target.02 이하였다.
관측 응답prefix의 진단값이며 전역 KL 보장은 아니다.
v4 핵심 소스SHA는 현재 파일과 일치한다. v3는 보상 보완 전 소스를 보존한 run이다.
v1 FLA경로/v2 rank학습률 불일치 실패 기록을 보존했으며 성공으로 취급하지 않는다.
검사 정책828/829를 본 학습 초기값으로 자동 채택하지 않는다.

## 좌표 처리

학습 main/sub-agent 언어 LoRA와 별개로, grounding 전용 고정 LoRA827+고정 MSE head를 쓴다.
NF4 base는 공유한다. head MLP만 고정하는 방식과 달리 특징 추출도 고정된다.
두 실제 PPO 검사에서 같은 공개 이미지/행동의 좌표 변화는0이었다.
sampled text→고정 좌표 변환이므로 기존 token PPO 확률 계산과 모순되지 않는다.

좌표 head 자체는 이 PPO로 학습하지 않는다. 클릭 정밀도 추가 학습에는 별도 head SFT
또는 좌표 확률을 포함한 PPO가 필요하다. v4 Tower는2결정 안에 시작하지 못했고
그 실패도 보상에 반영했다. 이번 검사는 플레이 성능 향상을 입증하지 않는다.

## 보상·분할

- 게임별 진행 잠재값의 최고값 증가만 인정해 reset 재획득을 막는다.
  메뉴 대기/시작 실패/잘못된 입력/호출·토큰 비용/사망은 분리한다.
  시작 보너스는 한번 .002다.
- Gravity 시작1회 후 무입력 TRAIN seed4개 점수29/29/46/66을 측정해 floor66을 고정했다.
  경험적 기준이며 다른 seed의 모든 무입력 점수를 제거한다는 보장은 아니다.
- Tower_v2는 native 점수와 별도로 kill_points를 제공한다.
  RL에는 처치 점수를 써서 돈 소비/탑 배치/웨이브 시작·종료 보너스가 보상이 되지 않게 한다.
  구Tower_v1은 재현용으로 보존하고 현재 구성에서는 사용하지 않는다.
  실제로 Start→N 이후 탑 없이 기다린 대조에서 native50점/kill_points0을 확인했다.
- 정상 메뉴의 metric_valid=false는 고장이 아니다.
  미측정 진행 구간과 실행하지 못한 호출에 가짜 게임 보상을 만들지 않는다.
- 학습RL seed971000..978999, SFT961001/962001, 평가981001/981002.
  Cavebots는 학습/SFT에서 제외한다. 새게임 평가는 evaluation-only로 기록한다.

학습은 inference 중 가상 시간이 멈추는 fixed-step이다. 점수를 실시간 Kaggle 점수로
해석하면 안 된다. 공식4게임은 기존 실시간 aligned evaluator로 따로 평가하고,
새12게임은 보류seed fixed-step 진단 파일로 구분한다.
Procgen/Crafter 등 독립 구현 평가군은 아직 연결하지 않았다.
같은100-games UI의 새seed 결과를 광범위한 새게임 일반화로 확대하지 않는다.
현재 Maze는 기본모드다. Keykeeper 변형은 이번 기본 구성에서 켜지 않았다.
SFT38행은 준비 자료이며 PPO 실행기가 자동으로 CE 재생하지 않는다.

## 실행

서버 프로젝트에서 다음을 실행한다. 두 번째 명령이 본 학습을 시작한다.

\`\`\`bash
cd /home/kasm-user/Generalist-Gaming-Agent
.tools/qwen-env/bin/python -m training.general_train --preflight
.tools/qwen-env/bin/python scripts/run_general_training.py
\`\`\`

기본 출력 runs/general-training-v1. 기존 출력은 거부한다.
체크포인트 재개도 새 출력 폴더를 사용한다.

\`\`\`bash
.tools/qwen-env/bin/python scripts/run_general_training.py \
  --resume runs/general-training-v1/final --out runs/general-training-v2
\`\`\`

재현 순서(기존 수집 파일 필요, 다운로드하지 않음):

\`\`\`bash
.tools/qwen-env/bin/python scripts/check_general_games.py
.tools/qwen-env/bin/python scripts/calibrate_general_rewards.py
.tools/qwen-env/bin/python scripts/prepare_general_training.py --require-ready
.tools/graph-node-eval-env/bin/python scripts/verify_general_preparation.py
\`\`\`

기존 perf-kernels/perf-cc/playwright/graph-node-eval-env를 재사용하며 패키지를 설치하지 않았다.
D: 작업 루트가 연결되지 않아 원격 서버에서 준비했다.
C: 미러 편집, commit/push, 기존 자료 삭제, 새 수집 시작은 하지 않았다.
