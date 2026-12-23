# 정책1422 국소 delta 재학습 결과

2026-12-18T10:42:23+09:00

서버 `runs/tool-local-delta-ppo-v2`, 상태 `complete`, 단계 `complete`.
PPO 완료 41/50그룹, 유효 업데이트 41회, PPO Adam step 256회.
평가: parent1422 32/32, 성공 SFT 후 32/32, PPO 후 32/32판.

reference71 beta .02, old-policy targetKL .02, PPO clip .2/2epochs, GPU2장. 공식 Kaggle 점수가 아닌 동일 조건의 실제 게임 평가이다.

별도 성공 CE: 256행, 4/4회, Adam step 30회. PPO 행동 확률을 붙인 시연이 아니다.

## 성공 SFT 직후

| 게임 | parent1422 원점수(4seed) | 해당 단계 원점수(4seed) | 정규화 차이 |
|---|---|---|---:|
| asteroid_capitalist | [920, 0, 0, 0] | [0, 840, 0, 810] | +0.031684 |
| general_maze_v1 | [0, 0, 0, 0] | [0, 0, 0, 0] | +0.000000 |
| general_breakout_v1 | [50, 92, 40, 50] | [10, 30, 10, 80] | -0.025500 |
| general_pong_v1 | [0, 0, 0, 0] | [0, 0, 0, 1] | +0.035714 |
| general_tower_v2 | [60, 90, 50, 0] | [10, 0, 0, 50] | -0.017500 |
| general_target_v1 | [1300, 1792, 1607, 1537] | [1660, 1246, 1592, 1367] | -0.046375 |
| general_memory_v1 | [5, 7, 4, 5] | [2, 3, 2, 3] | -0.343750 |
| cavebots | [56, 56, 55, 55] | [55, 55, 56, 55] | -0.000417 |

## 전체 SFT+PPO 후

| 게임 | parent1422 원점수(4seed) | 해당 단계 원점수(4seed) | 정규화 차이 |
|---|---|---|---:|
| asteroid_capitalist | [920, 0, 0, 0] | [0, None, 0, 0] | -0.039931 |
| general_maze_v1 | [0, 0, 0, 0] | [1, 1, 1, 1] | +1.000000 |
| general_breakout_v1 | [50, 92, 40, 50] | [22, 0, 100, 0] | -0.027500 |
| general_pong_v1 | [0, 0, 0, 0] | [1, 1, 1, 1] | +0.142857 |
| general_tower_v2 | [60, 90, 50, 0] | [None, None, None, 0] | -0.025000 |
| general_target_v1 | [1300, 1792, 1607, 1537] | [288, 0, 60, 267] | -0.702625 |
| general_memory_v1 | [5, 7, 4, 5] | [1, 0, 1, 0] | -0.593750 |
| cavebots | [56, 56, 55, 55] | [None, None, None, None] | -0.092500 |

8게임 정규화 평균 **0.206398 → 0.164092**, 차이 **-0.042306**.
학습 대상5게임 **0.024586 → 0.234671**.

## 행동 지표

| 지표 | 전(4seed) | 후(4seed) |
|---|---|---|
| Asteroid 남은 목숨 | [2, 2, 2, 2] | [3, None, 3, 3] |
| Breakout 남은 목숨 | [0, 0, 0, 0] | [3, 3, 3, 3] |
| Pong 상대 득점 | [10, 8, 10, 10] | [0, 3, 0, 1] |
| Tower 실제 처치 점수 | [10, 40, 0, 0] | [0, 0, 0, 0] |
| Maze 벽 충돌 | [36, 35, 32, 39] | [0, 0, 0, 0] |
| Maze 잔여거리 | [112, 124, 141, 115] | [0, 0, 0, 0] |
| Maze 완료 | [False, False, False, False] | [True, True, True, True] |
| Tower 일시정지 | [False, False, False, False] | [False, False, False, True] |

도구 호출·추론 시간·native 부분 보상은 비교 JSON의 각 case에 함께 기록한다. 부분 보상만 늘고 원점수·진행·생존이 개선되지 않은 게임은 성공으로 판단하지 않는다.

소스·데이터·기존 모델 SHA 보존: `True`, 285 source/data 파일·99 기존 checkpoint 파일. 실제 모델 변경 `True`.

현재 최대 관측 old-policy 평균 KL: `0.0024336825650096688`. early stop `[]`. skip `[]`.

4seed 실시간 비교에는 타이밍 변동과 작은 표본 한계가 있다. SFT/PPO 효과는 각 단계와 parent의 동일 runtime 비교로 구분한다. 기본 정책 자동 승격은 하지 않는다.

[실험 설계](local_delta_1422_experiment.md) · [전체 비교 JSON](../../../.tools/local-delta-v2/comparison.json)
