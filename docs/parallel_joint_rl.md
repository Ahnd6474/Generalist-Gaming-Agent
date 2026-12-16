# 두 GPU 동기식 공동 강화학습

현재 실행은 [PPO-Clip 전환](joint_ppo.md)을 따릅니다. 아래는 이전 REINFORCE 실행 기록입니다.

2026-12-12, 단일 GPU 실행을 정상 중단한 **정책262 / 다음 episode214**에서 이어간다.
정책71은 고정 reference로만 사용한다.
실행 위치는 원격 dshs-7e5eb360의 /home/kasm-user/Generalist-Gaming-Agent이다.
정식 Windows D: 작업 경로는 연결되지 않아 로컬 복제본은 갱신되지 않았다.

## 본 학습 첫 공동 업데이트 검증 (2026-12-12 13:17 KST)

실제 부모262의 episode214 Asteroid8215 / episode215 Blarglike8216을 병렬 플레이해
**정책262→263**을 승인·저장했다. 66+68=134호출(main133/coach1), 응답2456토큰,
gradient norm0.009124639, 사후 평균KL0.008250583/역할최대0.008297135/
rank별역할최대0.015359826으로 모두0.02 이하, backtrack0회다.
이는 smoke의263과 별개인 실제본학습263이다.
양쪽 replica SHA 일치와 CPU검사 weights/Adam 유한성, rank별 RNG 저장,
원래마감/reference71 SHA/소스고정 일치를 확인했다.
trainable SHA f363551b1baa87f1aee50b6f96ddfb665fe94c78909c34144b6fcbcd27afc06b.
optimizer SHA a8e5e4780ca17286b069f2482e7ad2b73f4083ac6e0a2783389c7ae1ba34ff1c.
증거 runs/joint-official-parallel-v1/startup-verification.json.
다음episode216 OffLine8217 /217 Asteroid8218을 같은새정책으로 병렬플레이하며 계속학습한다.

## 현재 실행

- 설정: config/joint_official_parallel_v1.json
- 출력: runs/joint-official-parallel-v1
- 부모: runs/joint-official-startup-v4/checkpoints/slot-1, 정책262.
- 부모 trainable SHA256: 2131c93fa6a92bac22688a3a7509d445e06f498e08bd496f4fa0511b3921b637
- 최초 supervisor PID164215, GPU0 worker164218, GPU1 worker164219. 재시작 후에는 상태 파일의 PID를 조회한다.
- 상태: data/state/joint_official_parallel.json, joint_official_long.json, qwen_training.json과 실행 폴더의 run-state.json / progress.json.
- 로그: data/state/joint_official_parallel_v1_supervisor.log, joint_official_parallel_v1_rank0.log, joint_official_parallel_v1_rank1.log.
- 최초 시작 **12월11일18:35:25 KST**, 마감 **12월14일18:35:25 KST**. 재개 시72시간을 새로 부여하지 않는다.
- 첫 학습 배치: episode214 Asteroid Capitalist8215 / episode215 Blarglike8216.
- 기존 RL176회, KL 적용RL173회, 교정SFT15회와 역할별 EMA를 보존한다. 새 병렬 업데이트 수는 distributed_updates_completed.

## 업데이트 방식

각 A6000에 같은 Qwen3.5-4B NF4 base와 학습용 LoRA, 고정 reference71을 올린다.
메인과 coach/critic/perceive/skill은 공유 학습 LoRA를 사용한다.
각 worker는 서로 다른 게임/시드의 on-policy rollout을 수집한 뒤 자신의 GPU에서 역전파한다.
응답 토큰 수를 **두 rollout 전체 합계로 정규화**하고, NCCL SUM all-reduce로 gradient를 합친다.
역할별 보상 EMA도 양쪽 데이터를 합쳐 갱신한다. 학습률을 GPU 수에 비례해 올리지 않는다.

PEFT의 학습/reference adapter 전환과 가변 길이 호출 때문에 torch.nn.DDP wrapper 대신
명시적인 동기식 gradient 합산을 사용한다. 두 rollout이 완료되어야 공동 업데이트를 수행한다.
30 episode 평가 경계에 한 episode만 남으면 다른 rank는 빈 배치로 합산에 참여한다.
한 공동 업데이트에 정책 버전과 RL 업데이트 카운터는 한 번 증가하고, episode 커서는 보통2 증가한다.
느린 게임을 기다리는 구간에는 한 GPU 이용률이 낮아질 수 있다. 처리량2배는 보장하지 않는다.

## reference와 KL 제한

- reference: runs/joint-official-main-v2/final, **정책71**.
- 고정 trainable SHA: 6276b0e6ca8c380d46243ef8386ff89fdf33cb3cac7b27b184847f17b0dfb16b
- 전체 vocabulary forward KL(current || reference71), temperature0.6.
- **KL penalty beta0.02 / target KL0.02 nats/token** 유지.
- 제안 후 전역 평균, 역할별 평균, **각 rank의 역할별 평균** 모두 상한 이하여야 승인한다.
  한쪽의 큰 KL이 다른 쪽과 평균되어 숨겨지지 않도록 한다.
- 초과 시 양쪽 가중치·optimizer moments/step/LR·정책 버전·EMA·Torch RNG를 함께 되돌린다.
  LR을 반으로 줄여 최대3회 추가 시도하며 상한은 완화하지 않는다.
- 확률 재계산 parity 불일치는 양쪽 rollout의 해당 공동 업데이트를 취소한다.
  임의 예외와 NaN은 양쪽 실패로 처리하고 supervisor가 상대 worker도 중지한다.
- 이 제한은 관측된 응답 prefix에 대한 평균이다. 미관측 상태나 개별 토큰의 KL 상한을 보장하지 않는다.

시작 실패 보상(메뉴 대기-0.001/초, 시작+0.05, 끝까지 시작 실패-0.1)과
30 RL episode마다2배치 교정 CE replay도 유지한다.
교정 CE는 게임 보상/역할 EMA를 만들지 않으며 같은 KL 승인 절차를 거친다.
기존 정책164 best, 고정 Cavebots4시드 평가와 모든 원시 로그를 보존한다.
공식 공개 개발 게임 평가이며 Kaggle 비공개 test 점수로 해석하지 않는다.

## 저장·재개·중단

rank0만 atomic2-slot checkpoint를 저장하고 latest.json을 공개한다.
저장 전 양쪽 가중치·optimizer 전체 상태·정책 버전·EMA가 일치하는지 검사한다.
learner.pt에 rank0/1의 CPU/CUDA RNG를 함께 저장한다.
단일 GPU 부모에서 최초 전환할 때 rank0의 난수 상태는 보존하고 rank1만 결정적인 별도 seed로 초기화한다.

현재 실행 중에는 아래 명령을 중복 실행하지 않는다.
정상 중단 후 동일 소스/설정으로 재개:

~~~bash
.tools/qwen-env/bin/python -u scripts/run_joint_parallel.py --resume-run
~~~

중단은 상태 파일에서 확인한 supervisor PID에 SIGTERM을 보내면 된다.
현재 두 rollout과 갱신·저장이 완료된 경계에서 종료한다.
강제 종료나 한 worker만 수동 종료하지 않는다. 기존 단일 GPU launcher로 새 실행을 덮어쓰지 않는다.
공통 data/state/qwen_training.lock이 중복 실행을 차단한다.

## 검증 기록

기존 회귀와 실제2-process Gloo 분산 테스트 **101개 통과**.
직렬로 두 rollout을 합쳐 계산한 기준과의 일치, 빈 rank, CE/EMA 보존,
한쪽 parity/예외/오래된 정책/높은 KL에 대한 공동 거부·rollback을 검사했다.

실제 A6000 두 장/NCCL 테스트도 수행했다:

1. 높은 rank별 KL 제안은 공동 거부되고 원래 정책262/optimizer SHA를 보존했다.
2. 별도 정상 배치에서 정책262→263 승인, 16호출/261토큰.
   사후 평균 KL0.000681505, rank별 역할 최대0.00116585로 상한0.02 이하다.
3. 해당 저장본을 두 GPU에 다시 올려 양쪽 가중치·optimizer SHA와
   각자의 CPU/CUDA RNG가 저장값과 정확히 일치함을 확인했다.
   NCCL 합산 실제 실행도 양쪽에서 동일한 결과를 냈다.

테스트 산출물: .tools/parallel-smoke, .tools/parallel-accept-smoke,
후자의 restore-verification.json; .tools/parallel_regression.log.
이 테스트 정책263을 본 학습 부모로 사용하지 않았다.
본 학습은 실 checkpoint262에서 별도로 재개하며 실제 진행은 현재 상태 파일을 따른다.
