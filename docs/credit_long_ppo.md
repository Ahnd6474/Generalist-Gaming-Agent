# 정책230601의 추가3라운드 PPO

정책230601에서 총3라운드를 이어간다. GPU 잔여 시간을 확인한 뒤 hyeonsoo15에서2라운드, flowkite에서1라운드를 순차 실행하도록 준비했다. 실제 접수·배정·학습 여부는 `.tools/credit-long-ppo-v1/`와 `.tools/credit-long-ppo-v2/`의 영수증·로그를 기준으로 판단한다. 준비나 접수만으로 학습 완료·성능 개선을 주장하지 않는다.

- 매 라운드37게임×2판과 기존 추가24판, 총98판을 현재 고정 정책으로 새로 수집한다. 모든 실패도 유지하며 성공 개수로 업데이트를 막지 않는다.
- 유효 호출 전체를 게임·에피소드별 균형 가중치로 누적해 라운드당1회 업데이트한다.37게임 중 유효 호출이 없는 게임이 있으면 부분 게임 업데이트를 차단한다. 일부 게임의 advantage가0일 수 있으며, 포함과 실제 비영 gradient를 구분한다.
- PPO-Clip0.1, learning rate3e-7,1epoch, reference KL penalty0을 유지한다. 조회의 먼 미래 처치 보상 제거·Memory turn별 귀속·potential/baseline 동기화·품질 검증 critic·seed replay·고정 과거 신호 scale을 유지한다. 자동 게임 제어기는 사용하지 않는다.
- 가중치뿐 아니라 optimizer504항목·critic과 optimizer·게임별 비용 계수·신호 이력7,112행·replay302레벨을 첫 재개 시 복원한다. 다음 계정에는2라운드 종료 시점의 갱신된 상태를 넘긴다. replay는 과거 행동을 재학습하는 대신 해당 시드에서 현재 정책으로 다시 플레이한다.
- 각 업데이트 후 `checkpoints/round-N`을 저장하고, 최종 체크포인트와 함께11파일 SHA를 검증해 로컬에도 회수한다. 정책 ID 계획은230602·230603·230604다. 실제 업데이트 전에는 생성됐다고 표시하지 않는다.

평가는 Target·Tower·Memory·Asteroid4종이다. 기존 시드9935001·9935002·9935003과 새로운 시드9935101·9935102·9935103을 사용한다. 기존12판의 모델 sampling seed9937000…9937011을 그대로 보존하고, 새12판에는9938000…9938011을 사용한다. 새 시드6개 전체를 학습/replay에서 제외한다. 정책230601의 기존12판 결과를 재사용하고 새12판을 학습 전에 평가한다.2라운드 후24판, 마지막3라운드 후24판을 같은 조건에서 비교한다. 실시간 추론 지연과3시드 변동이 있으므로 공식 Kaggle 점수나 통계적 개선 확정으로 해석하지 않는다.

`scripts/continue_credit_long_ppo.py`가 첫 실행의 완료·회수·37게임 포함·2step·정책230603·모든 round checkpoint·감사ZIP CRC를 확인한 후 두 번째 실행을 준비하고 사전 검사·접수한다. 중단·회수 오류·해시 변경이면 자동 중복 제출하지 않고 오류를 기록한다. 두 세션을 동시에 돌리지 않는다. RTX Pro6000, competition 연결, Internet OFF, 기존 이미지와 모델을 유지한다.

준비: `python -m scripts.prepare_credit_long_ppo --part 1`. 독립 검사: `python -m scripts.preflight_critic_ppo --root .tools/credit-long-ppo-v1`. 컨트롤러는 Kaggle API 환경에서 `python -m scripts.continue_credit_long_ppo`로 실행한다. 최신 상태는 `continuation-status.json`, 진행은 `latest-status.json`, 비교는 `three-round-comparison.json`에 저장한다. 로컬 컨트롤러가 다음 계정 실행을 접수하므로 이 컴퓨터가 켜져 있어야 한다.
