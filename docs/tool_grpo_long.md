# 도구 GRPO 장기 학습

2026-12-16 사용자가 장기 학습 실행을 지시했다. 기존 데스크톱 dshs-7e5eb360의 A6000 두 장을 사용한다. 새 GPU 할당이나 다운로드를 하지 않는다. 소스는 canonical D: 미연결로 서버에 반영했다.

## 실행 설정

- run: `runs/tool-grpo-long-v1`, config: `config/tool_grpo_long_v1.json`.
- 부모: `runs/tool-grpo-v2/final` 정책1179. 가중치와 Adam 상태(기존18step), rank별 Torch/CUDA RNG를 복구한다.
- 정책71 full-vocabulary KL beta .02, old-policy target KL .02 early stop, PPO clip .2, LR5e-7, 2epoch, trajectory 균등 weight.
- 실제 생성 토큰 확률을 캡처하고 재계산 parity mean .15/max1 검증. mismatch 그룹 전체 격리, 기준 완화 없음.
- GPU 작업량 균형화 + old/ref hostcache 각2048MiB/rank. 모델 커널과 정밀도, grounding1080/head는 유지한다.
- 외부12게임 + 공식 Asteroid, 13게임 순환. Cavebots는 학습하지 않는다.
- G4: 같은 게임·seed·초기 공개 상태에서 후보4개의 전체 궤적을 비교한다. 임의 중간 상태 복제는 아니다.
- 목표 유효 업데이트300그룹(그룹당 후보4개). 최대780시도/3120플레이, 72시간 상한. 동률/격리/토큰없는 후보 그룹은 목표 학습량에서 제외하므로300그룹 도달을 보장하지 않는다.
- 첫 시도는 Target, 다음 Memory/Asteroid/Breakout 순. Pong/Maze120초, 기타60초. 모델/게임 seed는 validation/test와 분리한다.
- Gravity는 기존 검증 floor66, Tower는 기존 kill_points 지표를 private 학습 결과로 사용한다. actor에 점수/숨은 상태를 전달하지 않는다. Tower kill_points는 정상 관측 경계에서 얻은 최고치이다.

## 평가·저장·복구

초기 비교 기준은 완료된 정책1179의 `runs/tool-grpo-v2/after.json`을 SHA·언어weights·추론 소스 일치 검사 후 재사용한다. 신규 실행에서 다시 측정한 before로 오인하지 말 것. validation은 같은8게임/2seed1375001·1375002 및 sampling1373000으로 유효50업데이트마다 수행한다. best.json 선택은 학습에 등장한7게임만 사용하고 Cavebots는 모니터링에만 포함한다.

종료 시 validation16판과 별도 새 시드1589001·1589002에서 부모1179/최종정책을 각각16판 비교한다. 새 test sampling seed1593000+rank를 양쪽에 동일 적용한다. 2seed 기술 비교이며 통계적 일반화 증거는 아니다. 기본 정책을 자동 승격하지 않는다.

각 완료 그룹을 임시 폴더에 저장한 뒤 rename하고, 두 rank의 가중치·Adam 일치 확인 후 `latest.json`을 교체한다. SHA가 일치하는 완료 체크포인트만 재개한다. report SHA와 경로도 progress에 보관해 미완료 시도/중복 로그를 집계에서 제외한다. 재개할 때 새 attempt 폴더를 써 기존 결과를 덮어쓰지 않는다.

최대2회 자동 재개한다. source/모델 pin 위반은 재시도하지 않는다. 50GiB 디스크 여유와 종료 평가용1시간을 예약한다. 다섯 번의 연속 informative 확률 격리는 검토를 위해 중단한다. 수동 중지는 run/STOP 생성이며 다음 그룹 경계에서 저장 후 종료한다. SSH 연결을 끊어도 분리된 owner가 실행되며 서버 자체 중단은 별개이다.

## 상태와 결과

- `owner-state.json`: owner/worker PID, attempt, heartbeat, deadline, 실패/재개 상태.
- `run-state.json`: rollout/update/validation 단계, 완료 그룹과 유효 업데이트 수.
- `attempt-N/initial-state.json`: 실제 복구 checkpoint·optimizer 최대step·digest·rank RNG 복구 확인.
- `latest.json`: 원자적으로 완료된 재개 지점과 정확한 학습량.
- `worker-N.log`: ALIGNED_PLAY/PPO_BACKWARD/PPO_STEP 실제 실행 로그.
- `validation-u*-a*.json`, `best.json`, `test-parent-a*.json`, `test-final-a*.json`.
- 종료 집계 `long-summary.json`: 커밋된 그룹 수, optimizer step, 유효 학습 호출/출력 token, 새 test 비교.

GPU 사용량만으로 학습 성공을 판단하지 말고 마지막 PPO_STEP과 커밋된 정책 버전을 함께 확인한다. 정제 데이터 다운로드/새 SFT는 이 run에서 시작하지 않는다.
