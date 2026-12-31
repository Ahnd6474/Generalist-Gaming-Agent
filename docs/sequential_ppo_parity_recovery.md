# 12라운드 PPO의 확률 일치 검사 중단과 복구

## 재현 결과와 확률 분리 보정

2026-12-29 02:22:10 UTC 모니터링에서 둘째 라운드의302개 optimizer 단계가 끝나고 정책1217·`checkpoints/round-2` 저장과 셋째 라운드 전환을 확인했다.12라운드 목표 중2개를 완료했고 이번 연속 학습의 완료 단계는 첫289+둘째302=591회(그 이전 이력까지1,488회)다. 셋째 라운드 첫 Blackjack을 유효39호출로 저장해1/37판을 완료했다. 마지막 미니배치 loss0.166677·clip_fraction0.03509, traceback/모니터 오류는 없었다. 이는 실제 gradient와 체크포인트·다음 수집까지의 복구 확인이며 게임 점수 개선의 증거는 아니다. 새 checkpoint의 로컬 회수·SHA 검증은 실행 종료 후 별도 수행한다. 근거는 `.tools/sequential-ppo-dannyahn-v6/round-two-checkpoint-observed.json`이다.

버전6의 실제 GPU 재개를 확인했다.2026-12-29 02:19:02 UTC 관측에서 대기 중 둘째 라운드의 gradient 업데이트가272회까지 진행됐고 두 번째 epoch였다. 마지막 loss는-0.8247·clip_fraction0.1364였으며 오류/NaN은 관측되지 않았다. 동결 old 확률은 신호가 있는550호출을 재계산했고 원본 유효1,216호출은 보존했다. 평균 수집/학습 logp 절대 차이0.006107·최대1.01208, 평균 중요도 가중치0.999977, 상한 적용 비율0.00007985(약0.008%)를 기록했다. 이272회는 당시 진행 중 라운드의 단계이며 완료 체크포인트는 아직 첫 라운드289회였다. 관측 근거는 `.tools/sequential-ppo-dannyahn-v6/gradient-resume-observed.json`이다. 아래 초기화 기록은 이전 시점이다.

보정 [버전6(session389743647)](https://www.kaggle.com/code/dannyahn/gga-sequential-all-game-mc-ppo?scriptVersionId=389743647)을2026-12-29 01:42:34 UTC에 접수했다. RTX Pro6000·CUDA probe와 실제 초기화 로그를 확인했고01:45:48 UTC에는 Input 검증 단계였다. 당시 새 gradient 단계는0이므로 보정의 GPU 학습 재개가 이미 확인됐다고 표시하지 않는다. 모니터는 `.tools/sequential-ppo-dannyahn-v6/`에서5분 간격으로 동작한다.

버전5에서 문제를 수치로 재현했다. Hextris의 main 호출1400(`find_ui`, query=`ArrowDown`)에서 자유 토큰 평균 오차0.04067·최대0.502955가 나와 최대 기준0.5를 넘었다. 현재 default와 동결 anchor의 가중치는 정확히 같고 selected logp 차이는0이었다. 원본 trace와 캐시의1,246호출도 토큰·확률·schema/순서가 전부 일치했다. 따라서 캐시 변조나 다른 가중치 혼합이 아니라 같은 가중치의 생성 경로와 학습용 full-sequence 재계산 경로 사이의 확률 차이로 좁혀졌다. 어떤 GPU kernel이 차이를 만들었는지까지는 규명하지 않았다. 버전5는 기준을 낮추지 않고 paused checkpoint와 버퍼·상세 진단을 저장했고 새 optimizer 단계는0이었다.

버전6은 [verl의 decoupled PPO 수식](https://verl.readthedocs.io/en/latest/algo/rollout_corr_math.html)에 따라 수집 확률과 PPO clipping의 old 확률을 분리한다. 수집 때 실제 저장한 `sample.old_logps`는 그대로 보존한다. 업데이트 직전에 같은 동결 가중치·같은 JSON 제약·같은 입력으로 학습 경로의 old logp를 따로 계산해 두 epoch 동안 고정하고, `exp(trainer_old - rollout_old)`의 token importance weight(상한2)를 PPO 항에 곱한다. PPO ratio와 clip0.1은 `current/trainer_old`에 적용한다. KL 벌점이나 target-KL 중단은 추가하지 않는다. 이는 strict parity 허용치를 키우는 변경이 아니라 실제 수집 분포를 별도 보정하는 목적 함수 변경이다.

수집/old가 같을 때 기존 PPO와 정확히 같아지는지, clipping이 걸리지 않을 때 두 비율의 곱이 `current/rollout`인지, 중요도 상한·원본 확률 불변·실제 gradient·0 advantage forward 생략·비유한 확률 거부를 검증했다. 전체82개 사전 검사를 통과했다. 버전6의 실제 GPU 업데이트 통과 여부는 `.tools/sequential-ppo-dannyahn-v6/`에서 확인한다. 전체 목표12라운드, 완료1라운드·289단계, 대기 중2라운드37판·유효1,216호출은 유지한다. 아래는 strict 진단 버전5를 준비할 당시 기록이다.

버전4는 첫 라운드37게임·PPO289단계를 완료해 정책1216을 저장한 뒤, 둘째 라운드37게임의 유효1,216호출을 수집했다. 둘째 업데이트의 gradient 단계 전에 `on-policy masked probability parity failed`로 종료됐다. 새 단계는289회 그대로이며12라운드가 완료된 것이 아니다. KL 초과·할당량 소진·GPU OOM 오류와 구분한다.

현재 검사는 생성 시 저장한 JSON 제약 적용 로그확률과 동결한 같은 정책의 teacher-forcing 재계산값을 비교한다. 자유 토큰 평균 오차0.05 또는 토큰 최대 오차0.5를 넘으면 막는다. 기존 오류는 실패한 sample/game/token과 오차 크기를 남기지 않았으므로 정확한 원인은 아직 확정할 수 없다. 같은 가중치에서도 추론/학습 경로의 수치적 차이가 생길 수 있다는 일반적 사례는 [verl Rollout Correction](https://verl.readthedocs.io/en/latest/algo/rollout_corr.html)에 설명돼 있으나, 이 프로젝트의 실제 원인으로 단정하지 않는다. vLLM을 사용하는 실행도 아니다.

정책1216의 체크포인트와 둘째 라운드37개 캐시 파일을 원본 SHA로 검증해 회수했다. digest는 `946d120dbafa8d448dd58fec9337a52f3437c05e362f68a6d93a1488ca50f48c`다. 모델·optimizer·RNG·실제 생성 토큰·old 확률·보상은 그대로 유지한다. 원래 버전4가 예외 경로에서 `training-audit.zip`을 만들지 못했지만, 업데이트 재개에 필요한 tensor와 metadata는 개별 Output에서 회수했다.

복구 버전5는 수학적 목적·확률 기준을 바꾸지 않고, 실패 시 sample/role/version·prefix/응답 길이·최악 토큰·저장/재계산 logp·기준 초과량을 기록한다. 추가로 현재 default와 동결 anchor의 selected logp 차이 및 adapter 가중치의 정확한 일치를 진단한다. 저장한 행동 확률을 teacher-forcing 값으로 덮어쓰거나 실패 표본을 조용히 버리지 않는다. 다시 실패하면 새 진단·동일 정책 체크포인트·완성된 버퍼를 paused로 저장한다.

첫 라운드 이력289회·둘째 라운드 update 커서를 유지해 정책1216에서 재수집 없이 다시 검사한다. 통과하면 원래 남은 라운드를 진행하며, 목표는 총12라운드 그대로다. 생성/프롬프트/행동/보상 구현은 그대로이고 오류 보고·안전 저장 경로만 달라진 변경을 캐시 계약 이전 증거에 명시했다.76개 사전 검사·52개 Input 파일 SHA 검사를 통과했다. 실제 GPU 재계산 통과 여부는 별도 실행 로그로 확인한다.

자동/수동 모니터가 종료 자료를 동시에 받다 생긴 파일 교체 충돌도 확인해, 실행 루트별 OS 파일 잠금을 추가했다. 잠금·해제와 기존 모니터 재시도 동작6개 검사를 통과했다. 중복 다운로드가 새 학습 버퍼의 원인인 것으로 해석하지 않는다.

근거는 `.tools/sequential-ppo-dannyahn-v4/`의 원본 오류·회수 증거, `.tools/sequential-ppo-dannyahn-v5/`의 복구 배포·실제 실행 로그다. 준비 도구는 `scripts/resume_sequential_parity.py`다. 코드 변경은 확률 검증 진단을 강화한 것이며, 원인 해결이나 성능 개선이 이미 검증됐다고 표시하지 않는다.
