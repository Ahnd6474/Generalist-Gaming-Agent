# 정책71을 고정한 KL 제약 공동 강화학습

현재는 [시작 실패 보상·교정 학습 v3](startup_correction.md)로 이어갑니다. 아래는 KL v2 실행 기록입니다.

사용자 요청으로 2026-12-11 장기 공동 RL에 고정 reference KL penalty와 target KL 제한을 추가했다.
이전 실행은 정책74/3개 실제 업데이트/다음 학습 episode3까지 정상 저장하고 exit0으로 중단했다.
새 실행은 runs/joint-official-long-kl-v2이며 최신 상태는 data/state/joint_official_long.json이다.
학습 모델은 정책74에서 이어가고, reference만 runs/joint-official-main-v2/final 정책71로 고정한다.

## 손실과 제한

기존 on-policy 응답 토큰 REINFORCE + 역할별 이전 EMA baseline을 유지한다.

~~~text
L = - Σ[측정된 호출의 advantage × Σ 응답 토큰 log π] / N_measured
    + β × Σ[전체 응답 토큰 prefix의 KL(π || π71)] / N_all
~~~

- beta = 0.02, target KL = 0.02 nats/token.
- 현재 정책과 reference 모두 temperature0.6, top-k0/top-p1인 같은 분포를 비교한다.
- 샘플링한 한 토큰의 log-prob 차이만 사용하지 않고, 각 응답 위치의 전체 vocabulary 분포로
  forward categorical KL(current || fixed policy71)을 계산한다.
- 보상이 측정되지 않은 첫 호출도 KL에는 포함한다. 그 호출에 게임 보상이나 advantage를 만들어 넣지 않는다.
  에피소드 전체에 유효 보상이 없으면 기존처럼 optimizer 업데이트를 생략한다.
- optimizer.step 후 같은 관측·응답 prefix에서 KL을 다시 계산한다.
  전체 평균과 각 역할별 평균이 모두 target 이하인 제안만 승인한다.
  호출 수가 많은 main이 드문 coach/perceive 등의 KL을 가리지 않게 한다.
- 초과하면 가중치와 Adam moments/step/LR, 역할 baseline, 정책 버전, Torch CPU/CUDA RNG를 복구한다.
  같은 gradient에서 LR을 절반으로 줄여 최대3회 더 재시도한다.
  모두 실패하면 업데이트를 취소하고 이유와 거부한 KL을 기록한다. threshold를 자동 완화하지 않는다.
- 역할별 평균 제한이다. 개별 토큰의 KL 상한이나 관측하지 않은 모든 게임 상태의 전역 보장은 아니다.
- 기존 gradient clipping norm1.0, LR5e-7→1e-7 cosine, 확률 재계산 일치 검사는 별도로 유지한다.
  PPO ratio clipping이나 학습된 value head를 도입한 것은 아니다.

## Reference 동결과 자원

언어 LoRA default와 reference71이 같은 frozen NF4 기본 모델을 공유한다.
reference71은 optimizer에 포함하지 않고 requires_grad=False로 유지한다.
reference 계산 후 default 어댑터와 원래 trainable mask를 복구하며, 매 업데이트 전과 후보 검사 후
reference 가중치 SHA가 정책71과 그대로 같은지 검증한다. reference는 최신 모델이나 EMA로 갱신하지 않는다.

정책71 원본 adapter 파일 SHA256:
6fa39e40acd83361bd4b2657ff0b2be5e146063ddc5f62116487cb82c0e9dd42.
정책71 trainable SHA256:
6276b0e6ca8c380d46243ef8386ff89fdf33cb3cac7b27b184847f17b0dfb16b.

기본 모델 전체를 두 번 올리지 않는다. reference LoRA만 추가하고,
재검사용 FP32 reference 분포는 CPU RAM2GiB까지 보관하며 초과분은 .tools의 임시 캐시에 저장한다.
임시 캐시는 업데이트 종료 시 정리한다. 체크포인트에는 학습 어댑터만 저장한다.
복구할 때 config에 고정된 정책71 reference를 별도로 다시 로드한다.
물리 GPU1 A6000을 사용하고 GPU0의 기존 추론 프로세스는 유지한다.

## 이어 학습과 원래 예산

설정: config/joint_official_long_kl_v2.json.
감독기: scripts/run_joint_long.py, 학습기: training/joint_long.py,
KL 구현: training/joint_kl.py.

새 실행 첫 시작은 이전 실행을 지정한다.

~~~bash
.tools/qwen-env/bin/python scripts/run_joint_long.py \
  --continue-from-run runs/joint-official-long-v1
~~~

이전 실행이 정지돼 있고 완료된 checkpoint 포인터가 있을 때만 허용한다.
기존 게임·seed·예산·학습률 등은 그대로 두고 KL 설정만 바꿀 수 있다.
최신 정책74와 optimizer/EMA/RNG/episode커서3을 복구해 OffLine seed8004부터 진행한다.
이전 기준 평가와 best 포인터를 계승하고 학습 전4시드 평가를 다시 반복하지 않는다.
새 세그먼트의 초기 가중치와 migration.json을 보존하며, 이전 실행/체크포인트/소스 manifest를 덮어쓰지 않는다.
변경 전 추적 소스는 .tools/pre-kl-source에 보존했다.

최초 시작은 2026-12-11 18:35:25 KST, 마감은 **2026-12-14 18:35:25 KST**다.
중단·구현·검증 시간을 포함하며 새72시간으로 재설정하지 않는다.
30학습 episode마다 Cavebots5101~5104를 평가하고 최신 모델과 공개 개발 최고점 snapshot을 보존한다.
이는 공개 개발 평가이며 숨은 Kaggle test의 일반화 증명이 아니다.

현재 KL 실행을 중단 후 같은 설정/소스로 재개할 때는 다음 명령을 사용한다.

~~~bash
.tools/qwen-env/bin/python scripts/run_joint_long.py --resume-run
~~~

continue-from-run은 새 세그먼트로 전환할 때만 사용하며 --resume-run과 함께 쓰지 않는다.
진행 파일의 updates_completed는 이전3회를 포함하고, kl_updates_completed는 KL 적용 후의 실제 승인 횟수다.
learning.jsonl에 KL 전후/역할별 평균/beta/target/시도별 LR/rollback 결과/reference SHA를 남긴다.
기존 연속무업데이트9회·driver오류3회·여유50GiB·소스변경 정지 규칙도 유지한다.

## 검증

단위/회귀81개 통과, Ruff 및 diff whitespace 검사 통과.
KL 값과 gradient를 torch.distributions의 categorical KL 및 수치 미분과 비교했다.
샘플링하지 않은 행동의 확률 변화도 감지하는지, KL penalty만으로 reference에서의 이탈이 줄어드는지,
역할별 cap/상한 초과 복구/학습률 축소/Adam step 중복 방지/예외 후 복구/동결 reference/체크포인트 복구/
원래 마감과 커서 보존을 검사했다.

실제 Qwen3.5-4B GPU 검증 .tools/joint-kl-smoke:
20초/8결정 예산의 전평가→KL 학습→후평가 정상 완료, 정책74→75.
평균 KL9.6179e-5→3.8168e-5, beta0.02/target0.02, reference 정책71 SHA 유지.
이 짧은 검증 모델은 본 실행에 섞지 않았다.

별도 실제 GPU 검사에서는 target을1e-12로 엄격하게 둬 두 제안을 의도적으로 거부했다.
모델/optimizer moments와step/역할baseline/정책버전/CPU·CUDA RNG가 모두 이전과 정확히 같은지 확인했다.
이어서 승인된 검증 체크포인트75를 reference가 로드된 모델에 복구하고,
reference는 여전히71인 것을 확인했다. gpu-rollback-verification.json에 증거가 있다.
실제 장기 실행의 첫 승인 결과는 해당 실행의 startup-verification.json과 learning.jsonl을 확인한다.


## 본 실행 첫 KL 업데이트 확인

정책74→75의 실제 KL 적용 업데이트를 승인하고 저장했다.
OffLine8004에서 main86호출(유효 보상85개)/1376응답토큰이 손실에 참여했다.
이 에피소드에는 sub-agent 호출이 없어 KL 적용 후 coach가 학습됐다고 주장하지 않는다.
grad norm0.004530562, 평균 KL0.000585664→0.000701032,
target0.02 이하/추가 backtrack0회/reference71 SHA 불변을 확인했다.
KL penalty는 보상 최적화와 함께 사용하므로 승인된 업데이트마다 KL이 감소해야 하는 것은 아니다.
가중치·optimizer 상태가 모두 finite이며 체크포인트를 검사했다.
현재 전체 업데이트4회 중 KL 적용1회, 다음은 Asteroid Capitalist8005다.
실행 전체나 점수 개선이 완료됐다는 뜻이 아니다.

새 trainable SHA: 196f5fe8c8c6fb13c8bcd2fbd40549bbb289f0e8b999b0483dad431ec93361fd.
새 adapter 파일 SHA: 8710ae3b188aa61c4274fb21de12751b961ad4fc7c739456d53a4af772733b5d.
원래 시작·마감/부모74·커서3/reference71/소스SHA/최신체크포인트가일치하는 증거:
runs/joint-official-long-kl-v2/startup-verification.json.
