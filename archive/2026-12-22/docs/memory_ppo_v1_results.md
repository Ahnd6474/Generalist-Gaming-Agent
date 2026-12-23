# 정책1467 Memory 포함 PPO 결과

2026-12-18T15:17:21+09:00

서버 `runs/tool-memory-ppo-v1`, 상태 `complete`, 단계 `complete`.
PPO 완료 4/42그룹, 유효 업데이트 4회, PPO Adam step 40회.
평가: parent1467 32/32, PPO 후 32/32판.

reference71 beta .02, old-policy targetKL .02, PPO clip .2/2epochs, GPU2장. 공식 Kaggle 점수가 아닌 동일 조건의 실제 게임 평가이다.

## Memory 포함 PPO 후

| 게임 | parent1467 원점수(4seed) | 해당 단계 원점수(4seed) | 정규화 차이 |
|---|---|---|---:|
| asteroid_capitalist | [0, None, 0, 0] | [0, 0, 0, 0] | +0.000000 |
| general_maze_v1 | [1, 1, 1, 1] | [1, 1, 1, 1] | +0.000000 |
| general_breakout_v1 | [22, 0, 100, 0] | [20, 45, 0, 0] | -0.014250 |
| general_pong_v1 | [1, 1, 1, 1] | [1, 1, 1, 0] | -0.035714 |
| general_tower_v2 | [None, None, None, 0] | [None, None, None, 0] | +0.000000 |
| general_target_v1 | [288, 0, 60, 267] | [285, 238, 436, 0] | +0.043000 |
| general_memory_v1 | [1, 0, 1, 0] | [1, 0, 1, 0] | +0.000000 |
| cavebots | [None, None, None, None] | [None, None, None, None] | +0.000000 |

8게임 정규화 평균 **0.164092 → 0.163221**, 차이 **-0.000871**.
학습 대상6게임 **0.205976 → 0.197649**.

## 행동 지표

| 지표 | 전(4seed) | 후(4seed) |
|---|---|---|
| Asteroid 남은 목숨 | [3, None, 3, 3] | [7, 3, 6, 3] |
| Breakout 남은 목숨 | [3, 3, 3, 3] | [3, 3, 3, 3] |
| Pong 상대 득점 | [0, 3, 0, 1] | [0, 1, 1, 3] |
| Tower 실제 처치 점수 | [0, 0, 0, 0] | [0, 0, 0, 0] |
| Maze 벽 충돌 | [0, 0, 0, 0] | [0, 0, 0, 0] |
| Maze 잔여거리 | [0, 0, 0, 0] | [0, 0, 0, 0] |
| Maze 완료 | [True, True, True, True] | [True, True, True, True] |
| Tower 일시정지 | [False, False, False, True] | [False, False, False, False] |

도구 호출·추론 시간·native 부분 보상은 비교 JSON의 각 case에 함께 기록한다. 부분 보상만 늘고 원점수·진행·생존이 개선되지 않은 게임은 성공으로 판단하지 않는다.

소스·데이터·기존 모델 SHA 보존: `True`, 75 source/data 파일·100 기존 checkpoint 파일. 실제 모델 변경 `True`.

기준 평가는 정책1467의 완료된32판을 weights·runtime·sampling·source 검증 후 재사용한다. 기존 정책1422 Memory 기준은 평균5.25쌍, 정책1467은0.5쌍이다. 이번 목표는 이 퇴행의 회복 여부를 직접 확인하는 것이다.
현재 최대 관측 old-policy 평균 KL: `0.0019854739249402344`. early stop `[]`. skip `[]`.

4seed 실시간 비교에는 타이밍 변동과 작은 표본 한계가 있다. PPO 효과는 parent와 동일 runtime 비교로 확인한다. 이번 실행에는 추가 SFT가 없다. 기본 정책 자동 승격은 하지 않는다.

[실험 설계](memory_ppo_v1_experiment.md) · [전체 비교 JSON](../../../.tools/memory-ppo-v1/comparison.json)
