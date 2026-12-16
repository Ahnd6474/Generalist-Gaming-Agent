# 72시간 메인·서브 에이전트 공동 강화학습

현재는 [정책71 고정 KL 제약](joint_kl_control.md)을 추가한 KL v2 실행으로 이어갑니다. 아래는 최초 실행의 운영 기록입니다.

사용자가 2026-12-11에 장기 강화학습을 요청했다. 공식 게임 RL 정책 71을 부모로 사용한다.
설정은 config/joint_official_long_v1.json, 감독기는 scripts/run_joint_long.py,
학습기는 training/joint_long.py다. 실제 실행 상태는 data/state/joint_official_long.json을 조회한다.

## 학습 범위와 예산

- 모델: 로컬 고정 리비전 Qwen3.5-4B / NF4, 언어 LoRA rank 8.
- 메인과 coach/critic/perceive/skill이 하나의 LoRA와 optimizer를 공유한다.
  메인이 sub-agent 호출 여부를 결정한다. 호출되지 않은 역할에 gradient가 있었다고 간주하지 않는다.
- 방법: on-policy 응답 토큰 REINFORCE, 역할별 이전 EMA baseline.
  학습된 critic/value head나 PPO 구현을 뜻하지 않는다.
- 부모: runs/joint-official-main-v2/final, 정책 71과 optimizer/EMA/Torch RNG를 복구한다.
  중단된 외부 자료 SFT는 재시작하거나 혼합하지 않는다.
- 공식 공개 학습 게임: OffLine, Asteroid Capitalist, Blarglike 순환.
  학습 seed는 8001부터 매 에피소드 증가, 최대 3000회는 상한이다.
- 에피소드 최대 120게임초/128결정, role-scoped-json-v3, 강제 sub-agent 진단은 끈다.
- 초기화·평가·저장을 모두 포함한 72시간 벽시계 예산.
  마지막 30분에는 새 학습 에피소드를 시작하지 않고 종료 평가·저장에 사용한다.
  종료 시각은 최초 long-run.json의 deadline_unix이며 재개해도 연장하지 않는다.
- LR은 5e-7에서 1e-7로 벽시계 cosine 감소. 복구한 optimizer의 이전 LR을
  매 업데이트 때 명시적으로 덮어써 새 스케줄이 적용되게 한다.
- 현재 할당된 물리 GPU1 A6000 한 장을 사용한다. GPU0의 별도 추론 프로세스는 유지한다.

## 평가와 보존

학습 전, 매 30학습 에피소드 후, 종료 시 Cavebots seed 5101/5102/5103/5104를 평가한다.
평가는 가중치 고정·별도 게임 인스턴스·고정 샘플링 RNG로 실행하며 학습 보상에 섞지 않는다.
이는 같은 공개 개발 평가셋의 반복 측정이다. 최고값 선택이나 seed 수 확대를 숨은 Kaggle
test/미지 게임 일반화의 증명으로 해석하지 않는다. 실제 시간 환경의 타이밍 차이도 남는다.

- latest.json: 완료된 체크포인트와 다음 학습 에피소드 커서를 원자적으로 게시하는 포인터.
- checkpoints/slot-0, slot-1: 현재 게시된 슬롯을 보존한 채 반대 슬롯에 저장한다.
  저장 중 중단되면 이전 포인터의 모델·optimizer·EMA·Torch RNG·커서로 재개한다.
- initial/, evaluated/: 평가한 정책은 별도 디렉터리에 보존한다.
- best.json: 완성된 평가 그룹의 평균 정규화 점수가 가장 높은 보존 모델을 가리킨다.
  학습 자체는 최신 정책에서 이어가며, best 선택으로 optimizer를 되감지 않는다.
- learning.jsonl: 실제 optimizer 결과, gradient·확률 재계산 일치·가중치 SHA 변경 증거.
- evaluation.jsonl 및 개별 episode/transitions: 실제 게임 점수와 원시 플레이 기록.
- progress.json / run-state.json: 현재 단계, 카운터, 활성 게임, checkpoint, heartbeat.

공유 data/state/qwen_training.lock으로 중복 학습을 막는다.
디스크 여유 50GiB 미만, 연속 driver 실패 3회, 연속 보상 미측정/zero-gradient 9회,
추적 소스 변경, 비유한 값/샘플링 분포 불일치가 발생하면 조용히 계속 학습하지 않는다.
학습기 heartbeat가 30분 이상 진행되지 않거나 72시간 마감이 오면 감독기가 정상 종료를
요청하고 10분의 정리 시간을 준다. 이때도 멈추면 해당 자식 프로세스 그룹만 종료한다.

## 실행과 재개

이미 준비된 Linux 세션의 저장소 루트에서 실행한다. Torch/CUDA 재설치는 필요 없다.

~~~bash
.tools/qwen-env/bin/python scripts/run_joint_long.py
~~~

기존 실행이 종료된 것을 확인한 뒤 같은 설정·추적 소스로 재개한다.
최신 슬롯에서 복구하고 미완료 에피소드는 attempt 번호가 붙은 새 폴더에 다시 실행한다.
기존 로그나 게임 기록을 삭제하지 않는다. 최초 72시간 마감이 지난 실행은 거부한다.

~~~bash
.tools/qwen-env/bin/python scripts/run_joint_long.py --resume-run
~~~

SIGINT/SIGTERM은 현재 에피소드와 업데이트를 정리한 뒤 체크포인트와 summary를 저장한다.
NaN이나 실제 코드 오류는 failed로 남는다. 안전 장치로 멈춘 실행을 완료된 72시간 학습으로
표시하지 않는다. 채팅 종료와 무관하게 감독기가 백그라운드에서 작업한다.

## 검증

새 장기 실행 유틸리티와 기존 위임·보상·공유 gradient·실행기 관련 68개 CPU 테스트를 통과했다.
저장 중 예외가 나도 게시된 체크포인트/커서를 보존하는지, 경로 이탈/메타데이터 변조 거부,
기한 유지 및 만료 거부, 학습률·seed 분리를 검사했다.
별도의 짧은 실제 GPU 실행과 본 실행 시작 검증은 아래 실행 기록에 추가한다.

## 본 실행 시작 기록

시작: 2026-12-11 18:35:25 KST, 최초 마감: 2026-12-14 18:35:25 KST.
supervisor 13912, learner 13921.
출력 runs/joint-official-long-v1, 로그 data/state/joint_official_long_v1.log.
초기 정책71의 원래 trainable SHA는 6276b0e6ca8c380d46243ef8386ff89fdf33cb3cac7b27b184847f17b0dfb16b.

사전 실제 GPU smoke는 .tools/joint-long-smoke에 보존했다.
20초/8결정 예산으로 전평가→학습→후평가가 끝났고 정책71→72/메인7유효호출/
112응답토큰/grad norm0.0186208/가중치변경을 확인했다.
별도 GPU 프로세스가 신규 슬롯의 모델과 optimizer·EMA·Torch RNG 상태를 복구했고
학습 가중치가 모두 finite임을 확인했다. restoration-verification.json에 기록했다.
이 짧은 smoke의 점수는 성능 개선 근거로 사용하지 않으며, 이 모델을 본 실행 부모에 섞지 않았다.

## 본 실행 첫 업데이트 검증

본 실행 첫 실제 업데이트까지 확인했다. OffLine seed8001/84결정/원점수63,
유효 main84호출+coach1호출/1377응답토큰으로 정책71→72.
공유 gradient norm0.007699705, coach 개별 gradient0.002008188로 모두 양수다.
가중치 SHA 6276b0e6...→828809f8635d6ed632f009af6760216b2f146a3c4015d3d9f938af5d59a55b1e.
최신 adapter 파일 SHA cac594a0644afeaee31bd2cc0781941d68dc2223faf926773a0585f68f07e324.
16,232,448개 학습 가중치와 저장된 optimizer 상태가 모두 finite이고, 확률 재계산 일치 검사도 통과했다.
runs/joint-official-long-v1/startup-verification.json에 실제 체크포인트 검증 증거를 보존했다.
학습 전 Cavebots5101/5102/5103/5104는 원점수56/미시작0/94/94,
정규화 평균0.10166667이다. 이전 v2의2시드평균0.14와 직접 비교해 학습 악화/개선이라고 해석하지 않는다.
현재 정책72로 Asteroid Capitalist seed8002를 플레이하며 계속 학습 중이다.
실행 전체나 성능 개선을 완료했다고 주장하지 말것.
