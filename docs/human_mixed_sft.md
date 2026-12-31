# 사람 플레이와 기존 시연을 섞은 SFT

2026-12-26. [Kaggle 실행](https://www.kaggle.com/code/flowkite/gga-human-mixed-sft) 버전1을05:40:34 UTC에 제출했다. 최초 상태는 RTX Pro6000 **GPU 배정 대기**였다. 제출은 학습 시작이나 완료를 뜻하지 않는다. 실제 상태·optimizer 단계·전후 평가 수는 `.tools/human-mixed-sft-v1/round-state.json`으로 확인한다.

## 데이터와 학습

- 기존37게임의 검증 시연2,940개와 사람 녹화10게임의 제어 구간1,087개를 섞는다. 사람 자료 비중은 총4,027개 중 약27%다.
- 사람 자료는 게임당 최대128개·상황당 최대4개로 제한한다. 일반 마우스 이동·키 자동 반복이 정답을 압도하지 않도록 하되 Pong의 마우스 제어는 유지한다. 성공 여부로 필터하지 않아 실패·재시작도 포함돼 있다.
- 실제 키/버튼 유지 시간에서 최대1초의 제어 구간을 만들고 모터의50ms 단위를 명시한다. 확실한 episode 안에서는 약8초·1초 전 화면을 최대2개 제공한다. 경계 추정 구간에는 이전 화면을 붙이지 않는다. 미래 결과·다른 판의 기억·기록되지 않은 agent 도구 호출은 만들지 않는다.
- 사람 정답은 `human_observed_input=true`, `native_event_verified=false`, `ppo_eligible=false`, `audit_status=deferred`를 유지한다. 사람 시연 SFT용 명시적 로더를 사용하며 기존 검증 시연 로더의 조건은 바꾸지 않는다. native 재생 감사나 성공 선별 단계를 녹화·변환 경로에 추가하지 않았다.
- 원본과 기존 변환 자료는 유지한다. 학습용 표집은 `human_play/sft/observed-v2/`에 따로 보관한다. 원래 스크롤 정답3개에는 실제 기록의 포인터 좌표를 보완했다.

[비공개 입력 Dataset](https://www.kaggle.com/datasets/flowkite/gga-human-observed-sft-v2)은 약180MB다. API 자격 증명은 데이터·노트북에 넣지 않았다.

정책1110의 실제 체크포인트와 파라미터 해시를 확인한 뒤 시작한다. 기존 Qwen3-VL-4B-Thinking, 언어 LoRA rank8/NF4를 사용한다. 공유 main/sub-agent 어댑터에 JSON 응답 CE를 적용한다. 학습률2e-6,1epoch,batch8로 계획504optimizer 단계다. 기존 시연의 sub-agent·도구 정답은 유지하며 PPO는 실행하지 않는다.

## 실제 비교

1. 학습 전38게임×새2시드(2895001·2895002)를 실제 플레이한다.
2. 기존 validation 자료에서 고정한 최대4개/게임, 총64개(16게임)로 학습 전 CE를 측정한다.
3. 혼합 SFT를 실행하고10batch마다 체크포인트를 저장한다.
4. 같은 고정 정답의 학습 후 CE와 같은38게임×동일2시드의 실제 플레이를 비교한다.

전후 총152판은 같은 GPU·실행기·자동 제어기·시드·시간·샘플링을 사용한다. 원점수·시작 성공·비-skip·반복·fallback·입력 거부·도구 사용·지연을 함께 보고한다. 판독 실패를0점으로 바꾸지 않는다. 공식 Kaggle 점수가 아니며, 사람 자료만의 기여도를 분리한 대조 실험도 아니다.

RTX Pro6000, Internet OFF, 최대11시간이다. 학습 종료 뒤 평가할 시간을 확보한다. 이전 분기 수집 실행은 중단하거나 수정하지 않았다. GPU 대기 중 자동 중복 제출·하드웨어 변경을 하지 않는다.

## 파일과 결과

- [노트북](../kaggle/human_mixed_sft.ipynb)
- [사람 자료 준비](../human_play/prepare_sft.py), [별도 사람 입력 로더](../kaggle/human_sft_data.py)
- [학습·평가 실행기](../kaggle/human_sft_cycle.py)
- [배포 준비](../scripts/prepare_human_mixed_sft.py), [제출·모니터](../scripts/run_human_mixed_sft.py)
- 제출 영수증 `.tools/human-mixed-sft-v1/run-upload.json`
- 최신 상태 `.tools/human-mixed-sft-v1/round-state.json`

GPU 결과는 `/kaggle/working/gga-human-mixed-results/`에 저장한다. `sft-progress.json`, `comparison.json`, `analysis.md/html`, 고정 검증 CE와 `checkpoints/sft-final/`은 로컬 `.tools/human-mixed-sft-v1/output/`에서 확인한다. 버전1은 정상 종료했고 SFT504단계·정책1614와 전후76판씩의 평가가 완료됐다. 유효 점수30게임 중6개 개선·6개 퇴행·18개 동일이며, 시작 성공은65/76→63/76이다. 전체 성능 개선으로 결론 내리지 않는다.

### Pong 원본 관측 비교

네 판의 전체 trace와 핵심 원본 관측92장을 내려받아 해시를 확인하고 화면·입력을 비교했다. 내 점수만 보면 `[1,0]→[0,0]`이지만 상대 점수까지 보면 첫 시드 `1:0→0:10`, 두 번째 `0:2→0:9`로 수비 퇴행이 크다. 첫 시드의 학습 후에는 추적 `move`가94→0개, `sequence`가0→34개로 바뀌고 패들이 아래 끝에 머무는 관측이 반복된다. 두 번째 시드도 중간에는 추적하다가 약92초부터 같은 좌표의 클릭·sequence 반복으로 이탈한다.

native `sequence`는 마지막 키 상태를 다음 프로그램 또는 watchdog 해제까지 유지한다. 단일 단계의 `duration_ms`만으로 키 해제를 의미하지 않는다. 사람 Pong128행이 모두 단일 단계 sequence이고 keyup은 표집되지 않아, 관측 시간창과 실제 입력 의미의 불일치를 먼저 교정해야 한다. 인과적 기여도의 분리는 추가 대조 실험이 필요하다. 기존 원본·데이터·정책·하네스는 이번 분석에서 변경하지 않았다.

수집기는 [review_pong_play.py](../scripts/review_pong_play.py)이며 `--overview`로 실점 주변·전체 시간대의 원본을 우선 수집한다. 요청 간격과429 cooldown을 적용하고 기존 다운로드를 재사용한다. 로컬 `.tools/human-mixed-sft-v1/pong-review/index.html`은 서버 없이 학습 전후 화면·실제 입력을 비교한다. 같은 폴더의 `analysis.md`, `trace-analysis.json`, `visual-review.json`에 근거를 남겼다. 화면은 저장 관측의 부분집합이며 연속 영상이 아니다.

입력4,027개 모두 현재 응답 규약을 통과했고, 사람 자료의 native 검증 표식을 바꾼 항목은0개다. 관련28개 단위 테스트가 통과했다. GPU 학습·실제 성능 개선의 검증과는 구분한다.
