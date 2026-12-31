# 순차 PPO 버전3 중단·회수 결과

사용자 지시로 `hyeonsoo15/gga-sequential-all-game-mc-ppo` 버전3, 실행ID389515393을 중단했다. 취소 직전에 버전별 Output redirect와 원격 코드 셀을 다시 대조했고 지정한 실행과 일치했다. 취소 요청은2026-12-29 01:14:10 KST에 전송했고01:14:46에 CANCEL_ACKNOWLEDGED를 확인했다. 다른 원격 실행은 변경하지 않았으며 자동 재시작하지 않았다.

## 회수 결과

| 항목 | 최종 관측 |
|---|---|
| 마지막 저장 로그 | `[]`, 이벤트0개 |
| 공개 Output 목록 | 파일0개, 다음 페이지 없음 |
| 전체 Output ZIP | 22바이트, 정상적인 빈 ZIP, CRC 검사 통과 |
| 버전3에서 회수한 새 체크포인트 | 0개 |
| 버전3에서 회수한 새 수집 파일 | 0개 |
| 취소 후 재조회 | 01:18에도 동일하게 로그·파일0개 |

출력 ZIP은 `.tools/sequential-ppo-v3/recovery/session-389515393.zip`에 보존했다. SHA256은 `8739c76e681f900923b900c9df0ef75cf421d39cabb54650c4b9ad19b6a76d85`다. 빈 ZIP을 학습 결과 백업 성공으로 표시하지 않는다.

## GPU 시간 해석 정정

버전3 접수 전 GPU 누적 사용량은15,333.305초였다. 실행 중에는 세션 경과 시간에 따라 증가했으나 취소 뒤 **15,333.305초로 되돌아왔고**, 반복 조회에서도 유지됐다. 최종 API 기준 이 실행의 순 GPU 사용량 증가는0초이며 계정 잔여량은약25시간44분이다. 앞선 약2시간 차감 표시는 진행 중 세션의 임시 시간 집계였으므로 실제 GPU 연산이나 최종 차감으로 해석하면 안 된다.

대조 이력에서도 실제 동작한 버전1은 누적 사용량을14,561.573→15,237.359초, 초기화 오류로 끝난 버전2는15,237.359→15,333.305초로 증가시켰다. 과거 실제 학습 후 취소한 critic 버전3의 사용량도 다음 실행 전에4,287.188→8,917.070초로 남았다. 따라서 이번 관측을 모든 취소 실행의 사용량이 사라진다는 일반 규칙으로 확대하지 않는다.

## 어디까지 진행했는가

확실히 남은 기록은 Kaggle의 실행 접수·RUNNING 상태와 사용자 취소뿐이다. worker 로그 스트림 URL이 끝까지 발행되지 않았고 첫 ALLOCATED_GPU 출력, 모델 로딩 출력, controller 설정/초기 체크포인트, 수집 단계 상태 파일이 모두 회수되지 않았다. GPU 최종 사용량 증가도0초다.

이 증거는 **Kaggle worker/GPU 배정 또는 실행 준비 단계에서 실제 작업이 시작되지 못한 상황**과 일치한다. 새 수집이나 PPO가 진행됐다고 볼 증거는 없다. 특정 Python 줄, torch/CUDA 내부 또는 플랫폼의 image pull/data mount 같은 내부 원인을 직접 확정할 로그는 제공되지 않았다. 이를 PPO loss·보상·미니배치 문제로 진단하지 않는다. source pull의 execution_count/output 배열은 실제 완료된 버전1도 비어 있어 실행 진척의 근거로 쓰지 않았다.

## 보존된 유효 자료

기존 정책1212 체크포인트11개 파일과 Snake·Pong2판의 tensor cache2개를 다시 SHA 검증했고 오류는0개다. 원본91개 호출 중 유효88개, 기준 평가4판은 기존 private resume Input과 로컬 `.tools/sequential-ppo-v2/resume-input/`에 남아 있다. 이 자료는 버전3의 신규 성과가 아니다.

실제 증거는 `.tools/sequential-ppo-v3/recovery/`의 `cancel-receipt.json`, `output-index-first.json`, `output-index-final.json`, `archive-recovery.json`, `result-summary.json`, `original-material-verification.json`, `quota-history.json`에 있다. 새 장기 실행 전에 초기 시작 마커·GPU 확인·단계별 제한 시간을 넣은 짧은 startup 검사를 먼저 하는 것이 다음 확인 방법이다. 이 회수 작업에서는 새 GPU 실행을 접수하지 않았다.
