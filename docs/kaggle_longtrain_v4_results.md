# Kaggle 버전4 학습 결과

[후속 loss 점검](sft_loss_audit_v4.md): 기본 CE 계산의 수치 테스트는 통과했으나, 실제 행동/좌표별 loss와 held-out SFT loss가 없어 전체 평균 하락만으로 행동 개선을 판단할 수 없다. 복습 포함 skip 정답 비율은4.91%다.

[GGA V1 버전4](https://www.kaggle.com/code/dannyahn/gga-v1)는 약4시간31분 후 오류로 종료됐다. 11시간 목표를 완료하지 못했다.

SFT는 454/454 step을 완료해 정책712를 저장했다. 처음50 batch 평균 CE는0.7391, 마지막50 batch 평균은0.1301이며 마지막 batch는0.1424다. 이는 훈련 정답 loss이며 실제 플레이 점수나 validation loss가 아니다.

PPO는 첫 cycle의15게임×4후보=60판을 수집하고27개 optimizer step을 적용해 정책713을 저장했다. 두 번째 cycle은11개 임시 갱신 후 behavior/old-policy 확률 일치 검사에서 실패했으며 해당 cycle 전체가 rollback됐다. KL 초과 중단과는 다르다. 실패한 sample과 수치 오차는 로그에 없어 정확한 원인은 확정할 수 없다.

완료된 전체 평가는 SFT 정책712의16게임×2시드=32판이다. 파일명이 `before.json`인 이유는 PPO 시작 전 평가이기 때문이다. 정책713의 PPO 후 전체 평가는 없다. 학습 후보 점수를 PPO 평가 결과로 사용하지 않는다.

아래 비교는 기존 정책258(v3)과 SFT 정책712(v4)의 같은 평가 시드1775001·1775002다. 하네스 v3/v4의 차이도 있어 가중치만 변경한 엄밀한 A/B는 아니다. 공식 Kaggle 점수가 아니다. None은 0점으로 대체하지 않았다.

| 게임 | 정책258 원점수 | SFT712 원점수 | 시작·진행258→712 |
|---|---|---|---|
| asteroid_capitalist | 50 / 미시작·미판독 | 미시작·미판독 / 0 | 1/2 → 1/2 |
| blarglike | 미시작·미판독 / 미시작·미판독 | 1 / 1 | 0/2 → 2/2 |
| cavebots | 미시작·미판독 / 미시작·미판독 | 미시작·미판독 / 미시작·미판독 | 0/2 → 0/2 |
| external_2048_v2 | 0 / 0 | 52 / 12 | 2/2 → 2/2 |
| general_breakout_v1 | 90 / 80 | 40 / 0 | 2/2 → 2/2 |
| general_dive_v1 | 0 / 0 | 0 / 0 | 2/2 → 2/2 |
| general_gravity_v1 | 29 / 74 | 29 / 43 | 2/2 → 2/2 |
| general_invaders_v1 | 30 / 90 | 110 / 0 | 2/2 → 2/2 |
| general_laser_v1 | 미시작·미판독 / 미시작·미판독 | 미시작·미판독 / 미시작·미판독 | 0/2 → 0/2 |
| general_maze_v1 | 1 / 1 | 1 / 1 | 2/2 → 2/2 |
| general_memory_v1 | 3 / 2 | 0 / 0 | 2/2 → 2/2 |
| general_mines_v1 | 0 / 0 | 0.169 / 0 | 2/2 → 2/2 |
| general_pong_v1 | 1 / 1 | 1 / 0 | 2/2 → 2/2 |
| general_target_v1 | 미시작·미판독 / 미시작·미판독 | 1813 / 미시작·미판독 | 0/2 → 1/2 |
| general_tower_v2 | 0 / 0 | 미시작·미판독 / 미시작·미판독 | 2/2 → 0/2 |
| off_line | 미시작·미판독 / 미시작·미판독 | 7 / 61 | 0/2 → 2/2 |

시작·진행 확인은21/32→24/32, fallback은94→3으로 바뀌었다. 이미 playing으로 시작하는 게임도 포함하므로 이 수치를 메뉴 시작 성공률로 부르지 않는다. Mines의0.1690은71칸 중12칸을 연 비율이다.

형식 오류 감소와 별개로 명시적 모델 skip이0→634회, 실행 입력 분류가886→331회로 바뀌었다. 현재 실패는 도구 대기만으로 설명되지 않는다. Memory 첫 시드는 한 번의 move 뒤16회 skip, 두 번째는 클릭 없이44회 skip이었다. Tower 첫 시드는 입력 없이82회 skip했으며 두 시드 모두 타워0개·kill_points0이었다. 두 번째 Tower는 메뉴 시작 판독 실패 상태에서 내부 wave1까지 갔으므로 시작 판독과 내부 게임 상태도 구분해야 한다.

원본 SFT에는 skip 정답239개가 있다. 이 중113개는 native-event 검증이 없는 public_tool_replay(notes/effect/vision) 뒤 skip이며,126개는 검증된 성공 시연 또는 productive wait다. 반복 기억 설명과 skip의 과잉 일반화가 의심되지만 자료 개수만으로 인과관계를 확정하지 않는다. Memory·Tower의 행동 정답/대기 정답을 분리하고 시작·진행 상태별 교정이 필요하다.

우선순위는 실패 sample의 확률 재현 오차를 수치와 함께 기록해 PPO 중단 원인을 재현하고, 같은 하네스에서 정책258·712·713을 평가하는 것이다. 그 다음 잘못 일반화된 skip/대기 정답을 교정해야 한다. 이 확인 작업에서 새 GPU 학습은 시작하지 않았다.

원본 결과: `.tools/kaggle-gga-v1/v4-output/gga-longtrain-results/`. 분석: `.tools/kaggle-gga-v1/v4-results-analysis.json`. 로그: `.tools/kaggle-gga-v1/remote-v4-final.log`.

SFT 정책712(`checkpoints/sft-final`)와 PPO 정책713(`checkpoints/cycle-0`)의 adapter·optimizer/RNG·processor·진행 상태도 로컬에 내려받았다. 각 checkpoint의 인증 대상10파일 SHA256이 모두 일치한다. 검증 기록은 `.tools/kaggle-gga-v1/v4-checkpoint-verification.json`이다.
