# 정책200420 →200422 PPO 완료 결과

[보상 귀속·potential·replay와 퇴행 원인 감사](outcome_ppo_failure_audit.md)에서 실제 호출별 advantage와 전후 행동을 분석했다. 보상 누락은 없었지만 성공 표본, critic 품질, 보상 순서와 seed 우선순위에 문제가 있었다.

37게임×2판×2라운드 수집과 PPO, 같은3시드의4게임 전후 평가를 완료했다. 전체 개선은 확인되지 않았고 Target·Tower·Asteroid는 점수가 낮아졌다. Memory 점수는 같았다. 이 비교는 공식 Kaggle 점수가 아니다.

| 게임 | 학습 전 | 학습 후 |
|---|---|---|
| Target | 89 · 118 · 0 | 0 · 55 · 0 |
| Tower | 150 · 184 · 150 | 150 · 50 · 170 |
| Memory | 1 · 1 · 0 | 1 · 1 · 0 |
| Asteroid | 750 · 0 · 120 | 350 · 0 · 140 |

학습은148판·유효4,671호출을 각각2epoch 사용했다. 첫 라운드4회, 둘째8회로 optimizer12회이며 모든 optimizer step에37게임을 포함했다. 둘째 라운드 최종 PPO loss는+0.422548, clipping비율4.61%였다. 학습·평가 오류, 확률검사 중단, 저장공간 오류는 없었다.

Tower는 전후 모두1배속이다. 아래 값은 원점수의 웨이브 보너스와 구분한 native 처치 점수 및 실제 타워 증가 증거다.

| 판 | 실제 배치 이벤트 | 최대 타워 수 | 최대 처치 점수 |
|---|---:|---:|---:|
| baseline-3-general_tower_v2-9935001 | 0 | 0 | 0 |
| baseline-4-general_tower_v2-9935002 | 2 | 2 | 34 |
| baseline-5-general_tower_v2-9935003 | 0 | 0 | 0 |
| evaluation-3-general_tower_v2-9935001 | 0 | 0 | 0 |
| evaluation-4-general_tower_v2-9935002 | 0 | 0 | 0 |
| evaluation-5-general_tower_v2-9935003 | 1 | 1 | 20 |

PBRS의 첫 라운드는 초기0 potential로 준비했고, 둘째 라운드의 실제 비영 potential 호출 수와 비용 종류는 아래 원본 감사 요약에 남겼다. Replay는 이전 seed를 현재 정책으로 재수집했으며, 각 라운드 우선순위 갱신은 완료된 수집 자료에서 계산됐다. 여러 요소를 함께 켠 실험이므로 개별 요소의 효과는 분리해 말할 수 없다.

```json
{
  "1": {
    "episodes": 74,
    "nonzero_potential_calls": 1580,
    "cost_total": 0.4670000000000003,
    "cost_events": {
      "unproductive-repeat-discrete-input": 423,
      "selection-cancel-cycle-without-deployment": 44
    }
  },
  "0": {
    "episodes": 74,
    "nonzero_potential_calls": 0,
    "cost_total": 0.43900000000000017,
    "cost_events": {
      "unproductive-repeat-discrete-input": 399,
      "selection-cancel-cycle-without-deployment": 40
    }
  }
}
```

최종 정책200422의 체크포인트11파일을SHA검증하고 감사ZIP의CRC도검증했다. 파일은 `.tools/outcome-cost-ppo-v2/output/checkpoints/final/`, 비교 원본은 `.tools/outcome-cost-ppo-v2/output/comparison.json`, 원본trace는 `training-audit.zip`에 보존한다. 기본 모델 자동 교체나 추가 학습은 하지 않았다.
