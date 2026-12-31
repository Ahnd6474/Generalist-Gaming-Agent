# 정책1215 → 1227: 추가12라운드 PPO 결과

후속 [라운드별 플레이 감사](sequential_ppo_round_play_audit.md)는444판의 수집 로그와185판의 상세 지표를 대조한다. 수집 중의 점수 변동·시작 실패·도구/역할·보상 신호와 원점수에 포함되는 Tower 웨이브 보너스를 별도로 확인했다.

2026-12-29 확인: dannyahn의 [버전7](https://www.kaggle.com/code/dannyahn/gga-sequential-all-game-mc-ppo?scriptVersionId=389924293)은 `COMPLETE`로 종료했다. 37게임 전체 수집 후 유효 호출로 업데이트하는 추가12라운드를 모두 마쳤고, 최종 정책은1227이다. 이번12라운드에서 optimizer3,592회, 이전897회를 포함하면4,489회다. 복구 버전7에서는905회 수행했다.

마지막 라운드는287회 업데이트했다. 마지막 미니배치 loss는0.04312136296, gradient norm0.1916723, clipping 비율11.11%, sampled old-KL 진단값0.0035893이다. 이 loss는 전체 평가 손실이나 점수가 아니다. 복구 실행905개 loss는 모두 유한했고 traceback·저장 공간 guard는 발생하지 않았다. clip0.1과 MC advantage, 수집/학습 확률 보정을 유지했으며 KL 벌점과 target-KL 중단은 사용하지 않았다.

최종 체크포인트는 `.tools/sequential-ppo-dannyahn-v7/output/checkpoints/final/`로 회수했다. manifest의11개 파일 SHA256을 모두 검증했고 optimizer/RNG·좌표 head·adapter를 보존했다. 검증 근거는 `.tools/sequential-ppo-dannyahn-v7/completion-verification.json`이다. 앞선 버전6의 디스크 소진은 [저장 공간 복구](sequential_ppo_storage_recovery.md)로 해결했다.

## 고정4게임 실제 플레이

정책1215의 기존 사전 평가를 재사용하고 정책1227을 사후 평가했다. 게임별 동일 시드8505001에서 각1판이며, 공식 Kaggle 점수가 아니다. 자동 게임 제어기는 양쪽 모두 사용하지 않는다. 원본 비교는 `.tools/sequential-ppo-dannyahn-v7/output/comparison.json`, 사후 trace는 같은 폴더의 `training-audit.zip`에 있다.

| 게임 | 정책1215 | 정책1227 | 실제 행동·결과 |
|---|---:|---:|---|
| Target | 0 | 35 | 명중0→1, 빗나감17→17. 작은 개선이며 명중률 문제는 남음 |
| Tower | 0, 시작 성공 | 점수 없음, 시작 실패 | 배치2→0, 웨이브1→0, 처치점수0→0 |
| Memory | 1쌍 | 0쌍 | 반복 step1→30, 유효 짝 시도7→3 |
| Asteroid | 90 | 350 | 모델 요청 `hold_pointer`27회, 남은 목숨3→2 |

Tower 사후 trace는 첫 클릭(436,424) 이후 Escape 요청91개를 기록했다. 마지막 요청은 제한 시간 종료로 실행되지 않았고, 실제 입력은 첫 클릭과 Escape90회였다. 메뉴를 벗어나지 못했으며 배치·웨이브·처치가 없었다. 판독 실패를0점으로 대체하지 않고 원점수 `null`과 시작 실패를 그대로 기록한다.

Memory는43개 클릭 요청 중42개가 실행됐지만 같은 좌표 반복이 늘고 짝을 만들지 못했다. Target은 시작 UI 탐색 후 클릭했고, Asteroid는 모델이 요청한 범용 hold_pointer가 실제 입력으로 이어졌다. 사후4판의 fallback은 모두0회, 자동 게임 행동도0회였다. 실행 오류 없이 정책 자체가 실패한 사례와 구분한다.

두 게임 개선·두 게임 퇴행으로 전반적인 성능 향상은 확인되지 않았다. 각1판이라 일반화나 통계적 개선도 단정할 수 없다. 최종 정책1227과 기준1215를 모두 보존하며, Tower의 시작 실패·Escape 반복과 Memory의 반복 클릭을 우선 교정 대상으로 삼을 수 있다. 추가 학습·평가 실행은 이 결과에 포함하지 않는다.
