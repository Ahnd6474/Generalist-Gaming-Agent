# 독립 순차 실행 하네스 A/B 결과

정책712·가중치 고정·RTX Pro6000. 공식 Kaggle 점수가 아니다.

버전3의 전체64판이 완료됐고 가중치 digest 불변과 계획32쌍의 완료를 확인했다. 원점수가 양쪽 모두 있는24쌍은 상승4·동일8·하락12이며8쌍은 미측정이 포함돼 점수 차이를 계산하지 않았다. 서로 다른 게임의 원점수를 합산하지 않는다.

**이 후보는 전체적으로 퇴행했다.** 시작 성공28/32→24/32, fallback0→8이었다. Invaders는230·240→300·250으로 상승했지만 2048·Breakout·Maze·Memory·Target 등은 하락했다. 기본 하네스로 승격하지 않는다. 기존 자동 제어기를 후보에서 함께 제거한 비교이므로 범용 도구 추가만의 인과 효과로 해석하지 않는다.

모든 `run_skill` 호출이 포함된7개 에피소드의 원본 transitions를 추가 회수해 검사했다. 자연 선택48회 중46회가 실행 대기 상태를 만들었고, **43회가 실제 기본 입력으로 실행돼 모두 `execution.ok=true`로 접수됐다**. 종류는 키 입력34·클릭7·sequence2다. 결과 반환은 `completed`27·시간 예산 초과 `uncertain`16이며, **시각 목표 확인 `predicate_observed`는0회**다. `completed`는 행동 실험의 관측 종료이며 게임 성공이 아니다. 나머지 호출은 입력에 도달하지 않았으므로 성공으로 집계하지 않는다.

UI 판독(`find_ui`)·객체 추적(`track_objects`)·장면 저장/검증·옵션 저장/재사용 조회는 자연 선택0회였다. 모델은 직접 `press_key`를919회 선택했다. 도구의 실행 연결은 확인됐지만 지각·가설 검증·옵션 재사용을 활용하는 능력의 개선은 입증되지 않았다.

실행 인자 오류2건도 남았다. 2048에서 `duration_ms=200`을 출력해 하한300ms 검사를 통과하지 못했다. 일부 goal query에는 실제 화면 문구/객체 kind 대신 `Slide tiles to the left.` 같은 행동 설명을 넣었다. 따라서 형식 생성만으로 올바른 검증 목표 사용까지 해결된 것은 아니다. 모델 호출 기준 가중 평균 지연은 기존1.129초·후보1.170초이며, 전체 결정 지연이나 자동 제어기 입력의 지연과 구분한다.

원본 결과: `.tools/interaction-harness-v1/output-v3/gga-interaction-results/`. 추가 접수 검증: `.tools/interaction-harness-v1/trace-audit-v3.json`(전체48호출 포함7개 trace, 누락0). 이 결과는 게시한 버전3에 해당한다. 로컬 후속 버전4의 과거 프레임 검출 보강은 평가에 포함되지 않았다.

| 조건 | 판수 | 시작 | 모델 호출 | fallback |
|---|---:|---:|---:|---:|
| compact_baseline | 32 | 28 | 925 | 0 |
| interaction | 32 | 24 | 1144 | 8 |

| 게임 | 시드 | 기존 원점수 | 후보 원점수 | 기존 시작 | 후보 시작 |
|---|---:|---:|---:|---:|---:|
| asteroid_capitalist | 1935001 | None | None | False | False |
| asteroid_capitalist | 1935002 | 520 | None | True | False |
| blarglike | 1935001 | 1 | 1 | True | True |
| blarglike | 1935002 | 1 | 1 | True | True |
| cavebots | 1935001 | 57 | None | True | False |
| cavebots | 1935002 | 57 | None | True | False |
| external_2048_v2 | 1935001 | 92 | 28 | True | True |
| external_2048_v2 | 1935002 | 56 | 28 | True | True |
| general_breakout_v1 | 1935001 | 195 | 50 | True | True |
| general_breakout_v1 | 1935002 | 127 | 30 | True | True |
| general_dive_v1 | 1935001 | 0 | 0 | True | True |
| general_dive_v1 | 1935002 | 0 | 0 | True | True |
| general_gravity_v1 | 1935001 | 29 | 29 | True | True |
| general_gravity_v1 | 1935002 | 29 | 83 | True | True |
| general_invaders_v1 | 1935001 | 230 | 300 | True | True |
| general_invaders_v1 | 1935002 | 240 | 250 | True | True |
| general_laser_v1 | 1935001 | None | None | False | False |
| general_laser_v1 | 1935002 | None | None | False | False |
| general_maze_v1 | 1935001 | 1 | 0 | True | True |
| general_maze_v1 | 1935002 | 1 | 0 | True | True |
| general_memory_v1 | 1935001 | 3 | 1 | True | True |
| general_memory_v1 | 1935002 | 5 | 0 | True | True |
| general_mines_v1 | 1935001 | 0.4225352112676056 | 0.5070422535211268 | True | True |
| general_mines_v1 | 1935002 | 0.16901408450704225 | 0 | True | True |
| general_pong_v1 | 1935001 | 2 | 0 | True | True |
| general_pong_v1 | 1935002 | 0 | 0 | True | True |
| general_target_v1 | 1935001 | 2137 | 0 | True | True |
| general_target_v1 | 1935002 | 2205 | 0 | True | True |
| general_tower_v2 | 1935001 | 0 | None | True | False |
| general_tower_v2 | 1935002 | None | None | False | False |
| off_line | 1935001 | 46 | 46 | True | True |
| off_line | 1935002 | 46 | 46 | True | True |

## 모델이 선택한 도구와 실행 결과

```json
{
  "games": 32,
  "started": 24,
  "model_calls": 1144,
  "fallback": 8,
  "model_tool_choices": {
    "press_key": 919,
    "run_skill": 48,
    "click": 145,
    "skip": 13
  },
  "experiment_outcomes": {
    "completed": 27,
    "uncertain": 16
  },
  "physical_origins": {
    "delegating_agent": 1070,
    "host_tool_experiment_release": 89,
    "host_tool_experiment_primitive": 43,
    "host_tool_experiment_wait": 81,
    "native_terminal_gap": 2,
    "delegating_fallback": 8
  },
  "tool_errors": [
    "teacher label does not match a permitted JSON branch",
    "teacher label does not match a permitted JSON branch"
  ]
}
```

실행 완료·시각 조건 관측을 게임 성공으로 해석하지 않는다. 도구를 거의 선택하지 않았다면 도구 사용 능력의 개선 근거가 아니다. 서로 다른 게임의 점수를 합산하지 않는다. 원점수의 유불리는 각 게임의 scoring direction과 실제 플레이를 함께 확인해야 한다.
