# 공식 게임 공동 강화학습 본 실행 v1

사용자 요청으로 외부 자료 72시간 SFT를 중단하고 현재 메인·서브 agent 공동 RL로 전환했다.
기록 시각: 2026-12-10T23:39:37+09:00.

## 중단한 SFT

기존 DDP 두 rank에 저장 콜백이 처리하는 SIGTERM을 보내 최종 저장 뒤 종료했다.
기존 supervisor/wrapper/torchrun/rank 프로세스가 모두 사라졌고 종료 코드는 0이었다.

- 최종: runs/qwen35-balanced-72h-v1/sft/v0-20261210-021449/checkpoint-10582
- 최적: 같은 버전의 checkpoint-500
- adapter뿐 아니라 optimizer/scheduler/RNG/trainer_state도 보존했다.
- 이전 상태는 data/state/qwen_balanced_72h.json 및 기존 run-state.json에 stopped_by_user로 기록했다.
- 전환 감사: data/state/sft_to_joint_rl_switch.json. 수집 데이터는 삭제하거나 재다운로드하지 않았다.

## 새 실행

- 실행기: scripts/run_joint_main.py. 공유 qwen_training.lock을 보유한 독립 supervisor로 계속 실행한다.
- 학습 코드: training.joint_online + joint_policy, on-policy REINFORCE / 역할별 이전 EMA 기준값.
- 부모: runs/joint-official-smoke-d62117120b/final, 정책 버전 3.
- 외부 자료 SFT 10582 모델에서 시작하지 않는다. 공식 게임만으로 검증한 공유 LoRA/optimizer/역할 기준값을 이어간다.
- 실제 초기 trainable SHA256이 부모 843f9fd0ae2f8f956faa288e630c0a733e2ee912d1d74f0969bf9a6f3f63c71c와 일치한다.
- 로컬 기본 모델 두 shard를 고정 리비전/metadata SHA256과 전부 대조했다. 새 모델 다운로드나 Torch/CUDA 설치는 하지 않았다.
- GPU: 현재 세션의 물리 GPU1 RTX A6000 48GB 한 장. CUDA_VISIBLE_DEVICES=1. 다른 GPU의 별도 프로세스는 중단하지 않았다.
- 설정: config/joint_official_main_v1.json, 새 출력 runs/joint-official-main-v1.
- 공식 train: off_line / asteroid_capitalist / blarglike 각 10회, 총 30에피소드, 각 최대 120게임초.
- train seed 6101~6130을 매 에피소드 다르게 지정했다. 같은 게임에 같은 seed만 반복하던 단순 3개 seed 설정을 피했다.
- 개발 평가: cavebots seed5101/5102, 전후 각각 2회, 학습에서 제외.
- LR 1e-6, temperature0.6, rank8, max_pixels65536. 공유 LoRA 파라미터 16,232,448개.
- diagnostic_delegate_first=false. 어떤 sub-agent를 언제 호출할지는 메인 모델이 결정한다.
- 메인과 실제 호출된 sub-agent의 call/return/act 출력에 같은 게임 return을 전달한다.
- 시작 화면/판독 불가 구간은 제외한다. 점수가 읽히지 않는 에피소드는 모델을 갱신하지 않을 수 있다.

초기 개발 평가 2회를 먼저 플레이한 뒤 학습 30회를 수행하고 마지막에 같은 개발 평가를 반복한다.
120초는 게임 시간 상한이며, 준비·커널 컴파일·정책 업데이트 시간은 별도다.
진행 중 결과로 성능 향상을 주장하지 않는다.

## 진행 확인

data/state/joint_official_main.json과 data/state/qwen_training.json이 현재 RL 상태다.
이전 진단용 data/state/joint_official_rl.json은 정책 버전3 결과를 보존한다.
로그는 data/state/joint_official_main_v1.log, 감독기 로그는 joint_official_main_supervisor.log다.
현재 프로세스: supervisor 221395, 학습 child 221444.
프로세스 번호만 재사용될 수 있으므로 향후에는 상태의 command/cwd와 /proc 명령을 함께 확인한다.

실제 업데이트는 runs/joint-official-main-v1/learning.jsonl, progress.json으로 확인한다.
각 업데이트의 생성 토큰 확률 대조, 역할별 호출/gradient norm, 가중치 변경 전후 SHA가 남는다.
latest/는 완료된 최근 체크포인트, initial/은 부모 재개 상태, final/은 30에피소드 및 후평가가 정상 완료된 뒤 생성된다.
각 에피소드의 요청·화면·행동·판독값·호출 그래프·rollout.pt·credit.json도 보존한다.


## 첫 실제 업데이트 확인

첫 OffLine seed6101은 120초/79결정, 최고 원점수46, 정규화0.05889885였다.
시작 화면의 최초 미측정 호출1개를 제외한 main 78호출/1470응답 토큰으로 실제 정책경사를 수행했다.
정책 버전3→4, gradient norm0.01458866, 가중치 SHA 변경 및 latest/adapter/learner.pt 저장을 확인했다.
첫 에피소드에는 sub-agent 호출이 없었다. 자연스러운 호출 선택을 유지하며 이 에피소드를 메인·서브 양쪽 출력 학습이라고 부르지 않는다.
서브 agent를 실제 호출하는 이후 에피소드에서는 그 출력도 같은 공유 정책 업데이트에 참여한다.
새 본 실행의 첫 학습 가중치 파일 SHA256은 df97b00d685471ae3a899b79d988fb841ab60631618ad08f70e2cd6c5a29dc62였다.

첫 기준 평가(Cavebots, 각120초)는 seed5101 원점수88/정규화0.14666667, seed5102 원점수94/정규화0.15666667.
이는 새 본 실행의 학습 전 기준값이다. 이전 8결정 진단과 시간 예산이 달라 직접적인 성능 향상으로 비교하지 않는다.
확인 시점에는 첫 업데이트 뒤 Asteroid Capitalist 학습 에피소드가 실행 중이며 CUDA/브라우저 오류는 없었다.
최신 숫자는 계속 바뀌므로 이후 확인에서는 상태 JSON과 learning.jsonl을 다시 읽는다.


## 완료 확인 — 2026-12-11

01:19 KST에 exit0으로 완료. 약1시간42분 소요.
학습30회 + 개발 평가4회가 모두 끝났고 현재 프로세스/GPU1 학습은 종료됐다.
실제 업데이트23회, 판독 구간 미확보로 제외7회, 정책 버전3→26.
학습에 기여한 호출은 main1393개/coach6개이며 모두 실제 생성 출력이다.
최종 adapter16,232,448원소 finite 및 마지막 업데이트 trainable SHA 일치를 확인했다.
final/adapter, processor, learner.pt가 저장됐고 검증 증거는 completion-verification.json이다.

Cavebots 두 seed의 원점수는 88→0, 94→105.
정규화 평균0.15166667→0.0875로 약42.3% 낮아졌다. 성능 개선으로 보고하지 않는다.
OffLine은10회 중8회46점, 나머지63/64점. 서로 다른 학습 seed이므로 인과적 개선 증거가 아니다.
Asteroid는10회 모두0점이며7회는 판독 구간이 없어 업데이트하지 않았다.
Blarglike는 대부분1점으로 정규화0이다.

브라우저 driver_error와 비유한 가중치 오류는 없지만,
전체2130결정 중438개(20.6%)는 invalid/fallback이었다.
이 중376개가 메인의 잘못된 return이다. 프로토콜 혼동과 시작 화면 조작 실패를 우선 개선해야 한다.
정상 종료를 플레이 품질 양호로 해석하지 말 것. 추가 학습은 자동 시작하지 않았다.

감독기 마지막 poll이 남긴 active_episode/evaluation_count 잔여값만 완료 파일 기준으로 정정했다.
학습 가중치·원본 rollout·평가 결과·설정은 변경하지 않았다.
