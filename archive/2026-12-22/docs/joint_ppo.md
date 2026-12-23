# 두 GPU PPO-Clip 공동 강화학습

사용자의 PPO 전환 요청에 따라 고정 정책71 KL hard cap으로 업데이트를 거부하던 경로를 교체한다.
정책71은 frozen reference penalty로 유지하고, 한 배치의 시작 정책(old policy) 대비 변화 폭은
PPO clipping과 target KL 조기 종료로 제어한다.

## 첫 실제 PPO 업데이트 저장·검증 (2026-12-12 21:13 KST)

실제 부모346에서 episode386 Blarglike8387 /387 OffLine8388을 병렬 플레이해
**정책346→347**, 다음episode388을 저장했다. 시험347과 다른 실제 본 정책이다.
72+80=152호출(main151/coach1), 2554응답토큰, 2epoch/총10 Adam 미니배치step.
clip fraction0.001420353, 사후old||current KL0.000167151,
current||reference71 KL0.000351194, reference SHA/beta.02불변,
oldtarget.02 추가step조기종료는발생하지않았다. reference hard cap은제거된상태다.
두 replica weights/optimizer SHA 일치 및 CPU 저장본검사 유한성/EMA/RNG/소스일치 확인,
모든 Adam parameter step이 부모 대비 정확히10 증가한것도 검증했다.
trainable SHA9c8df11cc0494c453b36a8f75b0ec397153546b7046a83a667927c5d93ae373e.
optimizer SHAe27f0aa871ae013da47f3221151cd4b7e886bdd2cc1ed34541d814affe823950.
증거 runs/joint-official-ppo-v1/startup-verification.json.
현재 supervisor242831/rank0 GPU0 worker242896/rank1 GPU1 worker242897.
다음episode388 Asteroid8389 /389 Blarglike8390에서계속PPO학습한다.
PPO전환후새heldout평가는390episode시점부터이며 점수개선으로아직주장하지않는다.
마감은원래12월14일18:35:25KST그대로다.

## 알고리즘과 한계

- 메인/coach/critic/perceive/skill이 공유하는 Qwen3.5-4B LoRA를 두 A6000에 복제한다.
- 각 GPU가 서로 다른 공식 공개 게임을 on-policy로 플레이한다. 두 rollout이 끝날 때까지 가중치를 고정한다.
- 먼저 rollout log probability와 teacher-forced 재계산을 기존 parity 기준(mean0.15/max1.0)으로 검증한다.
- 검증된 배치 시작 가중치의 전체 vocabulary 분포와 선택 토큰 log probability를 CPU/디스크에 고정한다.
  이는 매 배치 갱신되는 old policy이다. 캐시 생성/확률 재계산의 BF16 차이가 정책 변화로 해석되지 않도록 한다.
- 토큰별 ratio = exp(new_logp - old_logp).
  surrogate는 min(ratio*A, clip(ratio,0.8,1.2)*A)이다.
- **clip epsilon0.2, 최대2 epoch, rank당16호출 미니배치**.
  미니배치마다 양쪽의 유효 응답 토큰 수로 loss를 정규화하고 NCCL SUM gradient를 적용한다.
- Advantage는 기존 시간 할인 Monte Carlo return - 배치 시작 역할별 EMA이다.
  두 rank의 유효 호출 전체로 평균·분산을 구해 정규화한다. 상수 advantage는 그대로 유지한다.
  **새 value head·학습된 critic value·GAE를 추가한 actor-critic PPO는 아니다.**
  대화용 critic sub-agent와 상태 가치함수는 별개다.
- old-policy KL은 관측 응답 prefix의 전체 vocabulary **KL(old || current)**이다.
  현재 미니배치 전역 토큰 평균이 **0.02**를 넘으면 추가 optimizer step을 중지한다.
  이미 완료한 미니배치 step은 유지하며, 고정71과 멀어졌다는 이유로 전체를 롤백하지 않는다.
- target KL은 조기 종료 기준이다. 매 step 후 항상0.02 이하가 되는 hard bound가 아니다.
  clipping도 확률비를 절대 범위로 강제하는 projection은 아니다.
- 고정 **정책71**, beta **0.02**, **KL(current || reference71)**는 loss penalty로만 사용한다.
  reference KL과 old-policy KL을 각각 reference_kl_after / kl_after로 구분해 기록한다.
- 확률 불일치는 배치를 격리한다. NaN/분산 worker 예외 등 실제 오류는 양쪽의 해당 배치
  가중치·optimizer·EMA·RNG를 복구하고 실행을 실패 처리한다. 이는 PPO target 조기 종료와 다르다.

공유 LoRA/optimizer를 그대로 이어받으므로 부모와 학습 파라미터 구조는 동일하다.
논리적 policy version과 RL update count는 rollout 배치마다1회 증가한다.
실제 Adam step 수는 별도 ppo_optimizer_steps_completed로 누적한다.
PPO는 같은 rollout을 여러 번 사용하므로 기존1회 REINFORCE보다 한 배치 갱신 시간이 늘 수 있다.

## 보조 교정과 평가

시작 실패 보상과 교정 데이터를 보존한다.
30 RL episode마다 수행하는 교정은 **별도 CE + reference penalty**이며, teacher 행동을 PPO의
on-policy sample이나 게임 보상으로 취급하지 않는다. 역할별 보상 EMA를 갱신하지 않는다.
PPO 전환 후 보조 CE 학습률은 현재의 예정된 RL 학습률 이하로 제한한다
(기존 recipe의1e-5보다 작음). 보조 CE는1 epoch이며, 자기 배치 시작 정책과의 KL을 별도로 진단한다.
같은 정책의 Cavebots4시드 평가, 최초 정책71 baseline과 최고 정책164 체크포인트를 보존한다.
이 평가는 공식 공개 개발 게임의 고정 시드이며 Kaggle 비공개 test 점수는 아니다.

## 현재 실행과 재개

- 부모: runs/joint-official-parallel-v1, 정상 중단 정책346 / 다음episode386.
- 부모 trainable SHA: 7ba793840dff21596d46781d52cd3a4744ffed3a575423f413ae8b4675f23239
- 부모 optimizer SHA: 807505bb665684a2912ac3b368cc916681683eb13a16261f7dece3caf830ba74
- 새 설정: config/joint_official_ppo_v1.json
- 새 출력: runs/joint-official-ppo-v1
- 상태: data/state/joint_official_ppo.json, joint_official_long.json, qwen_training.json.
- 로그: data/state/joint_official_ppo_v1_{supervisor,rank0,rank1}.log.
- 마감: 최초 **2026-12-14 18:35:25 KST** 그대로. 72시간을 새로 시작하지 않는다.
- 기존 source는 .tools/pre-ppo-source에 보존한다.
- 원격 dshs-7e5eb360의 /home/kasm-user/Generalist-Gaming-Agent에서 작업했다.
  Windows 정식 D: 경로가 연결되지 않아 로컬 미러를 갱신한 것으로 주장하지 않는다.

처음 전환(실행 중 중복 실행 금지):

~~~bash
.tools/qwen-env/bin/python -u scripts/run_joint_ppo.py \
  --continue-from-run runs/joint-official-parallel-v1
~~~

정상 중단 후 동일 설정/소스로 재개:

~~~bash
.tools/qwen-env/bin/python -u scripts/run_joint_ppo.py --resume-run
~~~

공통 lock, 2-slot atomic checkpoint, 양쪽 가중치·전체 optimizer·EMA 일치 검사,
GPU별 CPU/CUDA RNG 저장·복원을 유지한다. 중단은 현재 supervisor에 SIGTERM을 보내 경계에서 저장한다.

## 전환 검증

기존 회귀를 포함한113개 테스트가 통과했다. 최종 재개 경로·기존 Adam moments 복구 변경 후
관련21개 테스트도 통과했다. PPO 양·음 advantage clipping gradient, 직렬 합산과의 분산 일치,
여러 epoch 동안 old policy 고정, 한 rank가 비었을 때의 합산, target 조기 종료 시 이전 step 유지,
reference KL이0.02를 넘더라도 업데이트 승인, 한 rank 예외 시 전체 상태 복구를 검사했다.

실제 A6000 두 장의 별도 smoke에서는 정책346→347, 16호출/258토큰,
2 epoch/4 Adam step, clip fraction0.0019841을 확인했다.
사후 old-policy KL0.000149689 / reference71 KL0.000688058.
저장본을 두 GPU에 재복원해 동일 weights/optimizer SHA와 rank별 CPU/CUDA RNG 정확 일치,
실제 NCCL 합산까지 검증했다. 증거는 .tools/ppo-smoke/restore-verification.json이다.
테스트347은 실제 학습의 부모에 섞지 않았다.

PPO clipping과 target-KL 조기 종료의 원리는
[OpenAI Spinning Up PPO](https://spinningup.openai.com/en/latest/algorithms/ppo.html) 및
[구현](https://spinningup.openai.com/en/latest/_modules/spinup/algos/pytorch/ppo/ppo.html)을 참고한다.
이 저장소는 별도 value head 대신 위의 MC/role-EMA advantage를 사용한다.

로그의 loss는 완료한 미니배치별 PPO surrogate + beta*reference KL의 평균이다.
기존 REINFORCE loss와는 목적함수·advantage 정규화가 달라 수치를 직접 비교하지 않는다.
게임 능력 개선 여부는 별도 heldout 게임 점수로 판단한다.
