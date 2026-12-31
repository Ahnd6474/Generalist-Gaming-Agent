# 버전3의 GPU 시간 차감·로그 미발행 조사

후속 [실제 중단·회수 결과](sequential_session_recovery.md)에서 사용자 취소 후 로그·파일0개와 GPU 최종 사용량 증가0초를 확인했다. 아래는 취소 전에 관측한 임시 시간 집계와 제한된 API 정보이며 실제 GPU 연산·최종 차감을 의미하지 않는다.

대상은 `hyeonsoo15/gga-sequential-all-game-mc-ppo` 버전3, 실행ID389515393이다. API의 버전별 Output redirect로 실행ID를 확인했고, 원격 코드 셀을 정규화해 제출한 버전3과 정확히 일치함을 확인했다. 아래는2026-12-28 23:49~23:59 KST에 수행한 읽기 전용 조사다. 원격 실행은 변경하거나 중단하지 않았다.

## 확인된 사실

| 확인 경로 | 관측 결과 |
|---|---|
| 정확한 버전3 상태 API | RUNNING, failureMessage 없음 |
| 실행ID 직접 로그 RPC | HTTP400 FAILED_PRECONDITION |
| owner/slug/version REST 로그 | 같은 미발행 오류 |
| SDK 기본 수준인60초까지 URL 발행 대기 | 여전히 upstream log URL 미발행 |
| 저장 로그 API | 버전3은0자; 대조군 버전1은130,100자·버전2는15,914자 |
| Output 목록 API | 버전3의 공개된 파일0개 |
| status/state/latest 파일 직접 다운로드 | 모두404 |
| 계정 GPU 할당량 | 396.95초 동안396.92초 증가, 약1초/초 |
| 계정에서 조회되는 다른 제출 실행 | 최신 순차 PPO 외에는 RUNNING 확인되지 않음; 일부 오래된 노트북은 조회 오류 |
| 노트북 화면의 세부 세션 API | 토큰에 kernelSessions.get 권한이 없어403 |

Kaggle SDK는 로그 스트림 URL이 worker에 배정된 뒤 session manager에 의해 발행된다고 설명한다. 현재 확인된 문제는 이 등록/조회 경로에서 실제 URL이 제공되지 않는다는 점이다. 클라이언트가 잘못된 버전을 조회하거나 토큰 전체가 동작하지 않는 경우는 대조 조회로 배제했다.

할당량은 시간 집계이며 실제 GPU utilization, 프로세스, CUDA memory 또는 optimizer step의 증거가 아니다. 따라서 RUNNING·GPU 시간 증가만으로 수집/학습 진행을 확정하지 않는다. 반대로 로그/Output이 비어 있다는 사실만으로 학습이0단계라고 확정하지 않는다. 모니터는 미수신 상태를null로 기록한다.

## 현재 확인할 수 없는 점

- 수집이2판 이후로 진행됐는지,37게임 수집이 끝났는지.
- PPO가 시작됐는지, 현재 policy/step/loss.
- 컨테이너 준비·torch import·모델 로딩에서 정체됐는지.
- 작업은 진행되지만 로그 중계만 고장난 것인지.

초기 코드에는 torch import와 CUDA 확인 직후 flush하는 ALLOCATED_GPU가 있고, 모델 로딩 전에도 의존성 검사 출력이 있다. 단순히 PPO의 출력 간격이 길다는 설명으로 session manager의 URL 미발행을 설명할 수는 없다. 다만 전체 로그 중계가 실패하면 이 초기 출력도 보이지 않으므로, 이를 근거로 특정 코드 줄에서 멈췄다고 주장하지 않는다. source pull에 출력 없는 원본 셀이 나오는 것은 API의 정적 소스 응답이며 미실행 증거로 사용하지 않는다.

## 다음 확인 방법과 보존 범위

현재 API 권한으로는 원격 PID/GPU utilization/worker bootstrap 상태를 볼 수 없다. 마지막 저장 단계 확인을 위한 선택지는 현재 실행을 중단해 Kaggle이 공개하는 Output을 회수하는 것이다. 이 경우 저장 전 업데이트가 유실될 수 있으므로 사용자에게 중단 여부를 확인했다. 실행ID를 다시 검증한 뒤 대상 한 개만 중단하고, 상태·native trace·현재 checkpoint와 미완료 라운드 tensor cache를 회수하는 계획을 준비했다. 자동 재시작은 계획에 포함하지 않는다.

정책1212, 기준 평가4판, Snake·Pong2판의91개 호출은 별도 private resume Input과 로컬에 이미 보존돼 있다. 새 실행에서 생성한 자료의 회수 가능성은 종료 뒤 실제 Output으로 확인해야 한다.

원본 근거는 `.tools/sequential-ppo-v3/diagnostics/`의 `investigation-summary.json`, `version-controls.json`, `normalized-source-comparison.json`, `long-wait-log-result.json`, `frontend-session-status.json`, `owned-kernel-states.json`에 있다. 정확한 중단/회수 계획은 `intervention-plan.json`이다.

## 과다 조회·IP 차단 대조 검사

2026-12-29 01:09 KST에 모든 로컬 모니터를126초간 중지한 뒤 같은 계정·네트워크로4개의 읽기 요청을2초 간격으로 보냈다. 상태·할당량·완료된 버전1 로그는HTTP200이었다. 현재 버전3 로그만HTTP400 FAILED_PRECONDITION으로 실제 upstream 로그 URL 미발행을 반환했다. HTTP429, Retry-After, rate-limit 헤더는 없었다. 현재 전체 API 또는 로그 API의 IP 차단을 뒷받침하는 징후는 확인되지 않았다. 이 결과로 과거의 일시적 제한까지 부정하지는 않는다.

별도 모니터 버그는 발견했다. 이미 종료된 `.tools/policy-owned-ppo-v1/`의 이전 프로세스가 사후 평가에 대응되는 사전 게임 키가 없는 요약 오류로131번 재조회하고 있었다. canonical 코드의 수정이 이미 실행 중인 Python 프로세스에는 적용되지 않아 지속된 것이다. 해당 로컬 프로세스를 종료했다. 현재 실행의 모니터도 조사 동안 중지했으며 원격 학습에는 손대지 않았다.

모니터는 완료된 실행의 후처리 예외에서 재다운로드를 반복하지 않고 오류 파일을 남긴 뒤 종료하도록 수정했다. 기본 주기를300초로 낮추고429/503의 Retry-After를 존중한다. 이 동작4개 검사를 통과한 뒤 현재 버전3의 모니터 하나만5분 간격으로 재시작했다. 원본 HTTP 상태·제한 헤더 대조는 `api-rate-control-results.json`, 과거 반복 조회 횟수는 `stale-monitor-audit.json`에 보존한다.
