# 정책1417에서 시작한 delta PPO 파일럿

## 완료 결과

`tool-delta-ppo-v3`는 약62분에 정상 종료했다. GPU2장으로 5그룹20플레이 모두 유효 업데이트했고 Adam44step을 적용해 최종정책1422를 `runs/tool-delta-ppo-v3/final`에 저장했다. 전후16판씩32평가도 완료했다. 학습 프로세스 종료를 확인했으며 추가 실행이나 기본정책 승격은 하지 않았다.

| 범위 | 전 | 후 | 해석 |
|---|---:|---:|---|
| 전체8게임 정규화 평균 | 0.177220 | 0.224666 | 관측 상대변화 +26.77% |
| 학습 대상5게임 | 0.046951 | 0.044799 | −4.59%, 대상 능력 개선 근거 부족 |
| 모니터링3게임 | 0.394333 | 0.524444 | Target·Cavebots에서 상승 |

전체 상승은 주로 Target 원점수1249/1233→2002/1670, Cavebots 미시작2판→생존56/56초에서 나왔다. Cavebots의 생존시간 증가는 시작 성공의 영향이 커서 전략 능력 향상으로 단정하지 않는다. 학습 대상에서는 Maze 탈출0→0·벽 충돌35/32→37/34, Pong 본인0→0·상대10/7→10/8, Breakout115/50→115/50이었다. Asteroid 원점수는790/820→770/860으로 소폭 변동했지만 남은 목숨2/3→2/2로 피해 억제는 개선되지 않았다.

Tower 원점수50/0→0/0이나, 전후 모두 실제 처치0이었다. 전의50점은 wave 보너스여서 이를 실제 전투 성과의 하락으로만 해석하지 않는다. Tower 부분 보상은−0.075→−0.0125로 좋아졌지만 처치는 늘지 않았다. 이는 부분 점수 개선만으로 정책을 채택하면 안 된다는 사례다. 종료시 일시정지는 전후 모두 False였다.

최대 그룹평균 old-policy KL0.000712142<목표0.02, early stop·격리 없이5그룹을 완료했다. 정책71 reference·frozen grounding을 유지했고, 최종가중치 변경을 확인했다. 실행 소스65개와 보존 대상 모델100파일 SHA가 모두 일치했다. 최종 가중치 digest는 `9c747bb7f39428d432da1fda709a65962af8500685714864d6f99249c95326d7`이다.

이번은2 seed의 자체 실시간 파일럿이다. 전체 평균 상승을 학습 대상 게임의 일반적인 개선으로 해석하거나 장기학습 확대로 곧바로 연결할 근거는 부족하다. [상세 결과](delta_ppo_1417_results.md), [전체 비교 JSON](../../../.tools/action-delta-launch-v1/comparison.json).

사용자 지시로 기존 `tool-grpo-long-v1`에 STOP을 기록했다. 진행 중이던 그룹370까지 마친 뒤 final 체크포인트를 원자적으로 저장하고 `stop_requested`로 정상 종료했다. 기존 학습은371개 그룹 시도·238회 유효 업데이트, 마지막 정책1417이다.

부모는 서버 `runs/tool-grpo-long-v1/attempt-0/checkpoints/final`. 가중치 digest `e3aacb2b0f445afeb9dfee2c64248a9d25651a3bb6b65a818b6637497e217a4e`, Adam1583step·496state entries, 저장된 rank RNG2개를 이어받았다. CPU 원본과 새 실행의 optimizer digest 모두 `f52d71a13d77405722fa48f618812cf23c77c9176ef01a7803347bc18edb0e0c`로 일치했다.

첫 v1은 사전 Breakout 평가에서 native terminal 뒤 재시작을 감지해 중단됐다. 업데이트0회를 확인하고 실패 로그·source snapshot을 보존했다. delta 모드에서는 native terminal에 도달하면 입력을 중단하도록 수정하고, 추론 중 종료에 대한 회귀 테스트를 추가했다. 서버38테스트 통과 후 같은 부모1417에서 v2를 시작하고 사전 평가도 다시 진행한다. v1의 부분 결과는 v2 개선 비교에 섞지 않는다.

v2는 사전 Target 평가에서 종료와 클릭 사이의 경쟁으로 재시작을 검출해 업데이트0회 상태에서 중단됐다. 이후 브라우저 capture 단계의 종료 입력 가드·terminal latch와, 입력 직전 종료 시 이전 제어의 마지막 사건을 별도 관측 구간으로 귀속하는 처리를 추가했다. 실제 Target 종료 후 Enter 재시작 차단 및 이전 제어 귀속/새 응답 masking 테스트를 확인했고 서버52회귀를 통과했다. [실제 가드 검증](../../../.tools/action-delta-launch-v1/guard-smoke.json). v1/v2 실패는 보존하며 v3 비교에 섞지 않는다.

기존 학습 프로세스 종료와 체크포인트5개 SHA·실행 소스76개를 확인한 후 서버의 기존 파일을 `.tools/action-delta-launch-v1/server-before`에 보존하고 새 코드를 적용했다. 현재 실행은 `runs/tool-delta-ppo-v3`, owner1487947이다. PID·진행 상태는 이후 서버에서 재조회한다.

## 비교 조건

- [실제 설정](../../../config/tool_delta_ppo_1417_v3.json). 부모1417, 같은 Qwen3.5-4B·frozen1080 좌표 계층·정책71 reference.
- GPU2장, G4, Asteroid/Maze/Breakout/Pong/Tower 각1그룹, 총20플레이.
- 이전 장기 학습과 겹치지 않는 학습 seed1601000..1601004. 사전/사후 공통 평가 seed1605001/1605002.
- 학습 대상5게임 외에 Target·Memory·Cavebots를 모니터링한다. 총8게임×2 seed로 전후 각각16판.
- Maze/Pong120초, 나머지60초. 같은 실행기·sampling seed·평가 설정으로 원점수와 partial delta를 따로 비교한다. 자체 검증이며 공식 Kaggle 점수가 아니다.
- PPO clip.2/2epoch/LR5e-7/reference71 beta.02/targetoldKL.02 및 GPU workload balancing 유지. 전체 성과 LOO advantage +0.25×실행 귀속 MC delta return−own cost.
- 새 실행 사전 검사: 소스65개·기존 모델100파일 보존 등록. 서버에서 보상/실행경계 관련37회귀 통과 후 시작했다. 전체 구현 검증은 [방법 문서](hybrid_delta_ppo.md).

## 상태와 산출물

학습5그룹·전후32평가를 모두 완료했다. [결과 문서](delta_ppo_1417_results.md)와 `.tools/action-delta-launch-v1/comparison.json`을 C:에 가져왔고 원점수·부분보상·행동지표·기존파일 보존을 함께 기록했다. 아래는 실행 중 사용한 상태 확인 방법이다.

- 서버 `run-state.json`, `owner-state.json`, `worker.log`로 실행 상태를 확인한다.
- 이 파일럿의 `run-state.updated_groups`는 기존 non-long runner에서 갱신되지 않는다. 실제 학습량은 `rank-0/group-*.json`의 `update.updated`·optimizer_steps와 최종 정책번호로 집계한다.
- 각 에피소드 `episode.json`의 원점수·성공/시작 상태, `delta-credit.json`의 사건별 보상·호출 귀속·부분 return을 비교한다.
- [부모 체크포인트 증거](../../../.tools/action-delta-launch-v1/parent-proof.json), [CPU 부모 Adam](../../../.tools/action-delta-launch-v1/parent-optimizer.json), [새 모델 복구 증거](../../../.tools/action-delta-launch-v1/initial-state.json).
- 전후 평가가 모두 끝나기 전에는 부분 집합 평균을 전체 성능으로 비교하지 않는다. 2 seed 결과로 일반화나 통계적 개선을 확정하지 않으며 기본 정책으로 자동 승격하지 않는다.
