# 정책1467 Memory 포함 PPO

실행: `dshs-7e5eb360:/home/kasm-user/Generalist-Gaming-Agent/runs/tool-memory-ppo-v1`.
로컬: `C:\Users\HOME\Documents\GitHub\Generalist-Gaming-Agent`.
[자동 갱신 상태·비교 결과](memory_ppo_v1_results.md).

기존 실행은 그룹 경계에서 정책1467을 원자 저장한 뒤 사후32판을 마치고 정상 종료했다. 실제41그룹·164플레이·PPO256 Adam step, 기존 체크포인트99파일 및 source/data285파일의 보존 검증을 완료했다. 새 실행은 정책1467의 weight digest `29ce47ab1648a282d398d00c822b50dd6d19a88c01b64e369badde49b7b47771`에서 시작한다. 새 실행의 보존 대상은 parent를 포함한100파일이다.

## 학습 구성

- 기존 Asteroid/Maze/Breakout/Pong/Tower에 Memory를 추가한다. 7개 slot의 순서를 Memory→Maze→Pong→Memory→Asteroid→Breakout→Tower로6회 반복한다.
- 최대42그룹 G4=168실제 플레이. Memory12그룹48판, 나머지5개 게임은 각각6그룹24판이다. train seed1641000..1641041은 평가 seed와 분리했다.
- Memory 학습120초, Maze240초, Pong120초, 나머지60초. 평가는 기존과 동일하게 Memory60초를 사용한다. 학습 중 점수와 평가 점수를 직접 섞지 않는다.
- Memory는 native pair score(0..8)의 실제 증가 delta만 국소 보상으로 쓰고 전체 matched-pair 성과의 G4 leave-one-out 항도 유지한다. 한 쌍 증가는 정규화0.125, 기존 local score unit .05 기준2.5units이다. 조회·반복 클릭 자체에 양의 점수를 주지 않는다. 점수 감소/리셋은 그룹 격리한다. 미리 정답 카드 위치를 모델에 전달하지 않는다.
- 기존 owned-local delta/PPO clip .2/2epochs/LR5e−7, reference71 beta .02 penalty_only/old-policy targetKL .02, frozen1080 grounding/head, GPU2장 동기 학습을 유지한다.
- 추가 SFT 없이 PPO만 이어간다. reward 단위·KL·LR이 같음을 검증해 Adam496 state·maxstep256 및 두 rank RNG를 그대로 복구했다. 초기 optimizer SHA `85c649614cbb603b12b7ac4c0bec7fa02c1206449df895a9ddfddee4fdcec239`가 parent learner.pt의 CPU 재계산 결과와 일치했다.

8시간 상한과 최종 평가1시간 예약, 그룹별 원자 저장, source/config/기존 모델 pin을 유지한다. 실제 완료량과 early stop/격리는 결과 JSON에서 확인한다. 현재 Memory를 포함시킨 사실이 퇴행 회복을 의미하지는 않는다. Tower·Asteroid의 행동/보상 원인은 [별도 점검](tower_asteroid_diagnosis.md)에 기록했으며 이번에는 변경하지 않았다.

## 비교·검증

정책1467의 사후32판을 새 실행의 기준 평가로 재사용한다. 새 평가를 수행했다고 표시하지 않는다. weights SHA, 동일한 actor·reader source, viewport/해상도 정책, runtime, 평가8게임×4seed, sampling seed1623000과 시간창을 검증하고 mismatch 시 거부한다. 학습 드라이버의 재사용 분기와 준비/테스트 파일만 actor source 비교에서 제외한다. 최종 PPO 뒤에는 같은 조건으로32판을 새로 플레이한다. 기준 JSON SHA는 config에 고정했다.

Memory의 당면 기준은 정책1467의 `[1,0,1,0]`(평균0.5쌍), 퇴행 전 정책1422는 `[5,7,4,5]`(평균5.25쌍)이다. 다른 게임의 원점수·시작·목숨·실점·Maze 완료/거리·Tower 실제 처치·불가 도구 호출도 함께 확인한다. 공식 Kaggle 점수가 아닌 자체 실시간 게임 비교이며4seed의 한계가 있다. 기본 정책은 자동 승격하지 않는다.

검증: Memory pair delta/소유 호출/점수 리셋, optimizer unit 일치, 다른 weights/runtime/actor를 가진 baseline 재사용 거부 및 기존2rank PPO/CE 회귀를 포함해68테스트 통과. source75파일을 C:와 서버에서 대조해 mismatch0을 확인했다. `.tools/memory-ppo-v1/{failure-audit,optimizer-proof,local-mirror-check}.json`에 근거를 보존한다.
