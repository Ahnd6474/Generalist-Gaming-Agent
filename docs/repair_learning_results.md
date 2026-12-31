# 보상 복구·교정 SFT·2라운드 PPO 완료 결과

Kaggle [dannyahn 버전2](https://www.kaggle.com/code/dannyahn/gga-repair-sft-mse-ppo?scriptVersionId=390062055)는 `COMPLETE`로 종료했다. 최종 정책1577, traceback 관측 없음이다. 체크포인트11개 파일의 SHA256을 모두 검증했고 `training-audit.zip`의 CRC도 통과했다. 정상 실행 완료와 성능 개선은 구분한다. 이번 고정4게임 평가에서 전체 개선은 확인되지 않았다.

[후속 원인 분석](repair_learning_failure_audit.md): 고정48개 검증에서 Tower·Memory가 빠진 점, 교정 정답에 포함된 무효 클릭·취소 편향, 실제 PPO 함수가 무성과 호출에도 양의 advantage를 부여하는 사례를 확인했다. 사람 시연을 넣을 행동 단위와 필요한 검증을 제안하며 새 학습은 실행하지 않았다.

## 학습 완료 범위

- 시작 모델: 동일4게임×3시드 비교로 선택한 정책1227.
- Target MSE: 버전1의 완료된60epoch 결과를 재사용. 선택 기준 개선이 없어 기존 head 보존.
- Bootstrap SFT34단계 + 분기·도구 교정 SFT312단계. SFT 최종 정책1573.
- 교정 정답485개, 기존37게임/좌표·도구 복습271개. 교정2회 노출로1,241행×2epoch를 학습했다. 보유 인간 actor585행을 새로 넣은 실행은 아니다.
- PPO1라운드: 37게임×2판=74판, 유효2,469호출,618단계.
- PPO2라운드: 37게임×2판=74판, 유효2,368호출,592단계.
- PPO 합계1,210단계, 복습 SFT 별도2회. MC advantage와 clipping 중심이며 고정 reference KL penalty/target-KL 중단은 사용하지 않았다.
- SFT 후12판·PPO 후12판 평가 완료. 모델 소유 행동이며 세 평가 단계 모두 자동 게임 제어기 행동0개다.

## 고정48개 검증 loss

세 단계의 정답 ID 집합48개가 동일한 것을 대조했다.

| 시점 | 정책 | 평균 응답 CE |
|---|---:|---:|
| 학습 전 | 1227 | 0.319087 |
| SFT 후 | 1573 | 0.236437 |
| PPO 후 | 1577 | 0.239824 |

마지막 PPO minibatch 목적함수는−0.222897, clip fraction 약9.72%, old-policy KL 진단0.00422였다. 이 수치를 고정 정답의 CE와 같은 지표로 비교하지 않는다.

## 실제 게임 평가

각 칸은 같은 시드9515001·9515002·9515003 순서의 원점수다. `—`는 점수가 없는 시작 실패이며0점으로 대체하지 않았다. 공식 Kaggle 점수가 아니다.

| 게임 | 학습 전1227 | SFT 후1573 | PPO 후1577 |
|---|---|---|---|
| Target | 0 / 0 / 104 | 0 / 0 / 0 | — / 0 / 0 |
| Tower | — / — / — | — / 0 / — | 150 / 50 / — |
| Memory | 0 / 0 / 1 | 0 / 1 / 1 | 0 / 0 / 0 |
| Asteroid | 170 / 250 / 270 | 10 / 550 / — | — / 100 / 220 |

시작 성공은9/12→9/12→9/12로 총합은 같지만 성공한 게임·시드가 달라졌다. 기록된 반복은176/527→210/522→239/501 결정으로 늘었다.

Tower 최종 세 판의 전체 `reading_before/after` trace에서 최대 타워 수는 모두0, 최대 `kill_points`도 모두0이다. 웨이브는 각각2·1·1까지 진행했다. 따라서150·50점은 실제 배치·처치 개선의 증거가 아니다. 마지막 상태만 보고 배치가 없었다고 결론 낸 것이 아니라 중간의 전체 기록까지 확인했다.

Target은 PPO 후 세 판 모두 명중0이고 그중 한 판은 시작하지 못했다. Memory는 SFT 후 일부 짝이 생겼지만 PPO 후 세 판 모두0으로 퇴행했다. Asteroid도 기준1227보다 낮으며 한 판 시작에 실패했다. 게임당3시드의 소규모 평가여서 일반화 성능을 확정하지 않지만, 이번 모델을 더 나은 기본 정책으로 승격할 근거는 없다. 추가 학습이나 모델 교체는 자동 실행하지 않았다.

## 보존 자료

- [결과 요약·Tower trace 최대값](../.tools/repair-learning-v2/result-audit/summary.json)
- [학습 전/SFT 후/PPO 후 원본 비교](../.tools/repair-learning-v2/output/repair-comparison.json)
- [회수한 전체 학습·수집 감사 ZIP](../.tools/repair-learning-v2/output/training-audit.zip)
- [최종 체크포인트 manifest](../.tools/repair-learning-v2/output/checkpoints/final/checkpoint.json)
- [11파일 해시 검증](../.tools/repair-learning-v2/final-checkpoint-verification.json)

모니터의 `retrieval.json`에는 MC 전용 실행에서 생성하지 않는 과거 critic/pilot 파일들과 정상 완료로 생성하지 않은 `repair-failure.json`에 대한 HTTPError가 있다. 실제 학습 오류와 구분하며, 필수 결과·최종 모델 파일 회수/해시 검증은 완료했다.
