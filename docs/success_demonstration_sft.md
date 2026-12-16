# 12게임 성공 시연 SFT와 실제 게임 전후 평가

2026-12-15 사용자의 요청으로 PPO를 저장·중단한 후 진행하는 실험입니다.
원격 작업 루트는 /home/kasm-user/Generalist-Gaming-Agent 입니다. 로컬 정식 D: 경로는 현재 연결되지 않아 C: 복제본을 수정하지 않았습니다.

## PPO 보존

runs/general-training-v1/final 에 정책838, next_episode22, update11을 저장했습니다.
LoRA 파일 SHA256: 5d1f9759d9aede8e85e7ed18ab30f240170e472bdd199f902ababeda997ab42c.
Adam, 두 rank RNG, 유한성, 고정 grounding827의 pin을 CPU 검사했습니다.
종료 요청 뒤 저장 완료를 확인하고, 이전 실행기가 자동 진입하는 final 평가의 두 worker만 종료했습니다.
따라서 프로세스 종료 코드는 정상 0이 아니며, 사용자 요청 중단으로 따로 기록했습니다.
증거는 .tools/general-success-sft-v1/ppo-stop-verification.json 입니다. PPO는 자동 재시작하지 않습니다.

## 성공 시연 데이터

training/success_demonstrations.py 의 스크립트 제어기가 실제 BrowserEnv와 main→sub-agent→main 실행기를 통해 입력합니다.
네이티브 게임의 지정 목표를 달성한 에피소드만 보존합니다. 모든 게임의 전체 클리어를 의미하지 않습니다.
고정 시간 간격 시연이며, 실시간 모델 평가와 구분합니다.

| 게임 | 성공 기준 |
| --- | --- |
| Pong | 2점 이상, CPU보다 앞섬 |
| Breakout | 벽돌 6개 이상 제거 |
| Invaders | 첫 적 wave 제거 |
| Gravity | 살아서 거리120 도달; 무행동 바닥66 초과 |
| Maze | 출구 도달 |
| Memory | 8쌍 모두 맞춤 |
| Target | 8회 명중, 500점 이상 |
| Dive | 살아서 보물50점 이상 반납 |
| Tower | wave2 이상 종료·prep, kill_points120 이상·생명18 이상 |
| 2048 | 512점 이상 |
| Mines | 모든 안전한 칸 공개 |
| Laser | 6개 chamber 모두 해결 |

게임당 train 성공2판 + 고정 validation1판 =36판, 본 수집 실패0판입니다.
pilot에는 Breakout의 직선 왕복 문제로 실패1판이 있었고, steering을 수정한 뒤 별도 본 수집을 수행했습니다.
pilot는 학습에 넣지 않았습니다. 본 수집과 pilot를 혼동하지 마세요.

train seed: 1001000 + game_index*100 + attempt, validation: 1101000 + game_index*100.
게임 순서는 training.general_games.GAMES 뒤 external_2048_v2 입니다.
train viewport800×900/960×1000, validation1024×900.
교사는 .tools/general-success-data-v1/teacher-assets 의 별도 복사본에서 읽기 전용 상태 export를 사용합니다.
원래 등록 게임 및 raw archive는 변경하지 않습니다. 카드·지뢰 교사는 공개된 카드/열린 숫자와 과거 관측만 봅니다.
다른 게임의 state-assisted teacher는 속도 등 내부 상태를 참고하므로, 전부 순수 화면 기반 인간 시연은 아닙니다.

학생 입력은 public screenshot·controls·기존 관측 memory·실제 sub-agent 반환뿐입니다.
숨은 teacher state, 보상 판독기 details, 정답 box, 미래 RNG를 학생 prompt로 넘기지 않습니다.
선택적인 시작 전 조언 호출은 같은 공개 화면의 실제 실행 시작 행동으로 직접 지도하는 예제도 만듭니다.

정제본: .tools/general-success-curated-v1.
train5021행(main4012/perceive270/coach239/critic269/skill231),
validation2778행(main2220/perceive148/coach132/critic148/skill130).
좌표 label은 train2005개, validation1119개입니다.
train/validation의 이미지 및 seed 교집합은0입니다. 현재 평가 seed와 Cavebots는 새 SFT에서 제외합니다.
manifest SHA256: 8b36d1eb9ea5c8ce62807f05677a7e960b401fdb0faec64839d6dacd9107346a.

## 학습

training.success_sft_train:
- 중단한 PPO838 LoRA에서 새 SFT Adam을 시작합니다.
- 120 updates×8 calls=960 balanced draws; 전체5021행을 1epoch 순회한다는 뜻은 아닙니다.
- 매 batch: main act4, main call1, 순환하는 sub-agent return2, 과거 교정 replay1.
- 게임 균등 표집으로 Pong의 긴 시연이 작은 게임을 압도하지 않게 합니다.
- 80회 checkpoint(정책918, Adam80)를 보존하고 시작 우선 표집의 slot 편향을 수정해 나머지40회를 재개했습니다. 원래80회 prefix와 수정 후40회가 최종120회입니다. 각 게임의 등장 횟수에 따라 시작 우선/일반 행동을 번갈아 뽑으며, 우선 표집은 decision0의 direct-start를 먼저 선택합니다. 게임별 첫 행동 지도 최소4회를 assertion으로 검사합니다. 초기 프로세스 로그와 수정 재개 로그를 각각 보존합니다.
- main과 perceive/coach/critic/skill은 같은 Qwen3.5-4B LoRA를 공유하고 각각 CE gradient를 받습니다.
- CE는 call별 token 평균, LR1e-5, grad clip1, 명시적인 im_end token 포함입니다.
- policy71은 고정 reference, full-vocabulary KL penalty beta.02를 유지합니다.
  이번 SFT는 PPO가 아니며, old-policy PPO ratio/clip/target-KL 중단을 적용하지 않습니다.
- 좌표 head는827의 head를 전이 초기화합니다. 언어 CE 후 갱신된 trunk로 특징을 새로 추출합니다.
- 게임별 최대 train32/validation24 pointer rows와 과거 point replay를 사용합니다.
- head만600 steps, LR5e-4, MSE+.02 spatial heatmap CE로 학습합니다.
  좌표 MSE가 Qwen trunk까지 end-to-end로 전파되는 것은 아닙니다.
- 게임별 평균 validation MSE를 선택 기준으로 사용하고, 선택한 head와 같은 step의 Adam 상태를 함께 저장합니다.
- 최종 head는 새 trunk SHA에 결합하여 저장합니다. PPO 때의 고정827 branch를 그대로 사용하는 것이 아닙니다.

GPU0은 PPO838 기준 평가, GPU1은 SFT에 사용합니다. 기준 평가가 완료되어 두 GPU가 비면 새 모델32판을 GPU별16판씩 나눠 평가합니다. 각 판 자체의 시드·실시간 시계·모델·제한은 동일합니다. --single은 단일 GPU 평가 옵션입니다.
이는 두 GPU에서 같은 SFT를 data parallel로 하는 구성은 아닙니다.
로그는 runs/general-success-sft-v1/train.log, train-resumed.log, train/progress.json, owner-state.json 입니다. owner-state의 시각은 phase 전환 시각이므로 생존 확인에는 worker progress의 heartbeat도 확인합니다.

## 실제 게임 평가

training.success_sft_eval 을 두 arm에 동일 적용합니다.
원래 등록 assets·실시간 unpaused clock·model-only 제어입니다. 교사나 시작 버튼 자동 입력을 넣지 않습니다.
새12게임 각994001/994002, 공식4게임 각995001/995002 = arm당32판.
Maze/Blarglike는120초, 나머지는60초. max_calls4, depth3, max_tokens128.
각 판에서 가중치가 바뀌지 않았는지 확인합니다. 평가 궤적은 학습에 넣지 않습니다.

scripts.summarize_success_sft 는 두 arm 전체가 완료되어야 comparison.json/md를 생성합니다.
점수뿐 아니라 플레이 상태 관측, 반복 행동, 잘못된 결정, sub-agent 호출/복귀, 지연과 native details도 비교합니다.
게임당2시드이므로 통계적 일반화나 모든 게임 승률 개선을 주장할 수 없습니다.
특히 fixed-step 전문가 행동이 수초의 추론 지연을 가진 실시간 정책으로 그대로 옮겨지지 않을 수 있습니다.

## 검증 명령

가상환경과 기존 CUDA/perf-kernels 환경 변수는 서버의 기존 환경을 사용합니다. 패키지를 새로 설치하지 않습니다.

```bash
.tools/qwen-env/bin/python -m training.success_dataset --source .tools/general-success-data-v1 --out .tools/general-success-curated-v1
.tools/qwen-env/bin/python -m scripts.verify_success_sft
.tools/graph-node-eval-env/bin/python -m training.success_sft_train --gpu 1
.tools/graph-node-eval-env/bin/python -m training.success_sft_eval --checkpoint runs/general-success-sft-v1/train/final --label after --gpu 1
.tools/graph-node-eval-env/bin/python -m scripts.verify_success_sft --checkpoint runs/general-success-sft-v1/train/final
.tools/qwen-env/bin/python -m scripts.summarize_success_sft
```

생성 경로는 exist_ok=False로 보호됩니다. 이미 실행한 명령을 같은 출력 경로로 중복 실행하지 마세요.
현재 상태와 최종 수치는 아래 결과 절에 기록합니다.

## SFT 저장·오프라인 검증 완료

정책959를 runs/general-success-sft-v1/train/final 에 저장했습니다.
언어 Adam step120, 선택된 head Adam step160과 가중치 일치, 유한성 및 head/trunk SHA 결합을 검증했습니다.
CE 0.813551→0.156898은 **검증 전체2778행의 평균이 아니라, 게임별 main 첫 행동+sub-agent 반환을 뽑은 고정24개 probe의 call 평균**입니다.
그중 main 첫 행동12개의 CE는0.250332→0.004770입니다. 이를 모든 상태의 main 정확도로 해석하지 않습니다.

head는266개 train 특징과175개 validation 특징을 사용했습니다.
갱신된958 trunk에서 old827 head를 전이한 뒤 head fitting 전후 macro-game MSE는0.044163→0.008560입니다.
이는 원래 PPO838의 별도 고정827 trunk+head에 대한 직접 MSE 전후 비교는 아닙니다.
작은 목표의 box 적중은12/103→21/103, 시작 좌표 subset은0/13→3/13에 그쳤습니다.
따라서 MSE 감소가 작은 카드·버튼의 충분한 클릭 정확도를 보장하지 않습니다.
600회 중160회에서 macro-game validation MSE가 가장 좋아 head와 Adam 모두 그 상태를 선택했습니다.
실제 게임 평가에서는 앞선 PPO838의 원래 branch와 새959의 학습 head를 그대로 비교합니다.

## 실제 실패 원인 분석

평가 궤적을 SFT에 다시 넣거나 평가 중 가중치를 변경하지 않았습니다.

- Memory: 새 모델은 seed994001에서 실제 클릭11회 모두 같은 카드(index1)를 눌렀습니다.
  seed994002도14회 중13회가 같은 카드였습니다. 픽셀 좌표가 조금씩 달라 기존 exact-coordinate repeat 지표에는 잡히지 않습니다.
  native DOM의 공개 카드 사각형과 실행 기록만 대조했습니다. 숨은 카드 내용은 보지 않았습니다.
  raw 언어 좌표와 head 적용 후 좌표도 함께 기록했습니다. 이 비교만으로 head를 끄면 점수가 좋아진다고 단정할 수는 없습니다.
  증거 .tools/general-success-sft-v1/memory-coordinate-diagnosis.json.
- Target: native target 수명은 처음1.4~2.3초이고 게임 진행에 따라 줄어듭니다(최저 clamp0.9).
  새 모델의 실제 클릭24/24회가 추론에만2.3초 이상 걸렸습니다.
  두 시드의 클릭 지연 중앙값은2.690/2.651초이며 최소도2.383초입니다.
  head 역시 호출 당시의 오래된 screenshot으로 좌표를 산출합니다. 지도학습의 정답 좌표가 맞아도 실행 전에 target이 없어질 수 있습니다.
  증거 .tools/general-success-sft-v1/target-latency-diagnosis.json.

다음 개선 후보는 행동 직전 최신 화면을 이용하는 빠른 좌표 보정, 작은 목표의 box 적중을 반영하는 head 목적/선택 기준,
명시적인 선택 대상 표현과 의미 단위의 반복 교정입니다. 이번 실행에서는 추가 runtime 변경을 섞지 않았습니다.

## 실제 게임 최종 결과 — 전반적 향상 실패

모델 전후32판씩64판과 head 제외 진단6판, 총70판을 완료했습니다.
동일 게임·시드·시간 제한·원래 assets로 평가했고 driver 오류는0이며 가중치 불변 검사를 통과했습니다.
새 모델959는 종합적으로838보다 좋아지지 않았습니다. 기본 정책으로 승격하지 않았고 PPO는 중단 상태입니다.

| 평가군 | 정책838 정규화 macro 평균 | 정책959+head | 개선/하락/동률 게임 |
| --- | ---: | ---: | --- |
| 새12게임, 각2시드 | 0.097458 | 0.085166 | 1 / 4 / 7 |
| 공식4게임, 각2시드 | 0.077442 | 0.015184 | 2 / 2 / 0 |

새12게임의 10초 이내 playing 관측은15/24→20/24, 한 번이라도 playing 관측은17/24→21/24입니다.
공식4게임은 10초 이내 및 한 번이라도 playing 관측 모두8/8→4/8로 하락했습니다.
첫 playing 관측은 관측 시각이며 정확한 내부 시작 버튼 처리 시각은 아닙니다.
2시드의 기술적 비교이므로 작은 점수 차이는 통계적으로 검증된 개선이 아닙니다.

| 게임 | 전 원점수(시드 순서) | 후 원점수 |
| --- | --- | --- |
| asteroid_capitalist | [950, 980] | [None, None] |
| blarglike | [1, 1] | [1, 2] |
| cavebots | [50, 50] | [None, None] |
| external_2048_v2 | [88, 136] | [16, 24] |
| general_breakout_v1 | [40, 147] | [80, 10] |
| general_dive_v1 | [0, 0] | [0, 0] |
| general_gravity_v1 | [29, 29] | [29, 29] |
| general_invaders_v1 | [None, 240] | [200, 210] |
| general_laser_v1 | [None, None] | [None, 0] |
| general_maze_v1 | [0, 0] | [0, 0] |
| general_memory_v1 | [1, 1] | [0, 0] |
| general_mines_v1 | [0.6338028169014085, 0.8028169014084507] | [0.704225352112676, 0.704225352112676] |
| general_pong_v1 | [None, None] | [0, 0] |
| general_target_v1 | [0, 0] | [0, 0] |
| general_tower_v2 | [None, None] | [None, None] |
| off_line | [46, 46] | [47, 47] |

None/null은 시작하지 못해 유효한 native 점수가 없다는 뜻이며, 정규화 점수에는0으로 반영됩니다.
Maze 등 일부 점수는 최종 목표 달성형이라 이동 자체와 점수가 구분됩니다.

## 좌표 head 제외 추가 진단

새959의 가중치를 그대로 사용하고 head 적용만 끈 실제 게임6판을 추가했습니다.
학습·checkpoint 변경·게임별 동작 규칙 추가 없이 같은 original assets/시드/시간 제한입니다.
이는 3게임 진단이며 head를 끈 정책의 전체16게임 성능을 검증한 것은 아닙니다.

| 게임 | 838 원점수 | 959+head | 959 head 제외 |
| --- | --- | --- | --- |
| Memory | 1·1 | 0·0 | 0·0 |
| Tower | 시작실패·시작실패 | 시작실패·시작실패 | 0·시작실패 |
| Asteroid | 950·980 | 시작실패·시작실패 | 40·920 |

Asteroid 첫 행동에서 언어 출력(800,625)은 기존 native 검증 데이터의 시작 정답과 같습니다.
head가 이를(754,539) 부근으로 바꾸어 시작하지 못했습니다. head 제외시2/2 시작했습니다.
Tower는 head 제외시1/2에서11초에 playing이 관측됐지만, 진행 점수는0이었습니다.
Memory는 head 제외해도0쌍입니다. 따라서 head만 끄는 것으로 전반적 문제가 해결됐다고 주장하지 않습니다.
증거 runs/general-success-sft-v1/ablation-comparison.json.

## 복습 표집 오류와 후속 코드 수정

정책959의 CE는 신규840 draws(고유581행) + 과거 복습120 draws로 구성됩니다.
복습을 파일 앞에서 순서대로 뽑은 구현 오류로120개가 모두 synthetic_ui였고,
준비돼 있던 Asteroid native fire124개·native start3개, Off Line/Blarglike start 각1개는 선택되지 않았습니다.
공식 게임의 보존을 의도한 복습 구성이 실제로 지켜지지 않았습니다.
이것만을 모든 회귀의 단일 원인으로 단정하지 않습니다. 좌표 head 제외 진단에서도 별도의 head 회귀를 확인했습니다.

이후 replay_example을 game+kind round-robin으로 수정해 앞쪽 합성 데이터 때문에 native 복습이 빠지지 않게 했습니다.
새 회귀 테스트를 포함한32개 테스트와 Ruff를 통과했습니다.
**이 코드는 정책959 학습 뒤 수정됐으며, 수정 후 재학습 결과를 이번 수치에 섞지 않았습니다.**
정확한 실험 당시 trainer/evaluator 소스는 .tools/general-success-sft-v1/trainer-at-policy959.py,
eval-at-primary-benchmark.py에 보존했고 실행 당시 소스 SHA와 일치함을 확인했습니다.

최종 checkpoint 검증은 .tools/general-success-sft-v1/final-verification.json,
소스·테스트 기록은 source-validation.json,
실제 점수·행동 비교는 runs/general-success-sft-v1/comparison.json/md에 있습니다.
PPO838과 실험959를 모두 보존했습니다. 새 PPO 또는 추가 SFT는 자동으로 실행하지 않았습니다.
