# 사람 입력 상태 교정과 추적 복습 SFT

2026-12-26. 이전 사람 혼합 SFT 정책1614의 Pong은 원본 화면·입력 비교에서 퇴행했다. 첫 시드 `1:0→0:10`, 두 번째 `0:2→0:9`였고, 자동 추적 대신 단일 단계 sequence의 아래 키를 유지하거나 같은 좌표의 클릭을 반복했다. 이번 실행은 정책1110에서 교정 자료로 다시 SFT한다. 이전 정책·녹화·변환 자료·Kaggle 실행은 유지한다.

## 변환 교정

- [공통 입력 변환기](../kaggle/human_input_program.py)가 실제 관측한 keyup·pointerup·부분 해제·상태 변경을 sequence에 넣는다. 마지막 단계의 duration만으로 키가 해제된다고 가정하지 않는다.
- 관측하지 못한 해제를 만들지 않는다. 입력 창이 끝날 때도 누르고 있었다면 마지막 상태가 유지됨을 provenance에 명시한다. pause·episode·active segment 경계를 넘지 않는다.
- 키보드 이벤트에 마지막 포인터 좌표를 다시 실행하지 않는다. 키·버튼이 없는 실제 포인터 이동은 move로 표현한다. 이전 관측에 키가 눌려 있었다면 move로 숨기지 않고 실제 빈 상태를 sequence로 명시한다.
- 한 조작의 해제가 관측되면 그 조작을 끝낸다. 이후의 별도 클릭까지 하나의 정답으로 묶지 않는다. 실제 드래그의 포인터 이동은 유지한다. 좌표를 원본 화면 픽셀로 투영하고 화면 경계 반올림은 마지막 유효 픽셀로 제한한다.
- 표집에서 keyup·pointerup·blur도 보존한다. 성공 여부를 검사하거나 필터하지 않으며 native 검증 표식을 바꾸지 않는다. 과거 화면만 prompt에 들어가고 미래 입력은 정답에만 사용한다.

원본 일반 변환기 `human_play/recording.py`와 SFT 전용 변환기 `kaggle/human_sft_data.py`가 공통 입력 의미를 사용한다. 새 학습 자료는 `human_play/sft/input-repair-v4/`에 별도로 저장한다. 내부 수정 중 만든 v1~v3는 업로드·학습하지 않았다.

## 학습 자료

| 자료 | 고유 행 | 학습 노출 |
|---|---:|---:|
| 기존37게임 시연 | 2,940 | 2,940 |
| 사람10게임의 교정 입력 | 1,175 | 1,175 |
| 실제 모델의 Pong 추적 결정 | 41 | 82 |
| 합계 | 4,156 | 4,197 |

Pong 사람128행에는 move76개와 sequence52개가 있다. 원본 사건은 pointermove77·keyup21·pointerup5·keydown18·pointerdown7이다. move로 표현할 수 없는 상태 전환은 sequence로 보존한다. 전체 사람 자료에는 실제 해제가 관측된 프로그램1,018개가 있다.

추적 복습41개는 정책1110이 실제 수행한 track_paddle 요청과 원래 공개 관측이다. 원본 판은 실점 없이1점을 얻었다. 이를2회 노출하며, 실패 클릭에 임의의 성공 정답을 붙이거나 반사실적 우열 검증을 했다고 주장하지 않는다. 사람 입력과 별도 provenance·로더로 관리하고 native_verified/PPO 표식을 올리지 않는다. 해당 과거 평가 시드2895001은 이번 학습용이므로 새 평가에서 제외한다.

## 실행과 비교

- [새 노트북](../kaggle/human_input_repair_sft.ipynb): 정책1110, 기존 Qwen3-VL-4B-Thinking 언어 LoRA rank8/NF4, 학습률2e-6·1epoch·batch8, 예정525 optimizer step. PPO는 실행하지 않는다.
- 새 평가 시드2896101·2896102의38게임을 학습 전후 각76판 플레이한다. 같은 GPU·하네스·자동 제어기·예산을 사용한다. 원래1614 결과는 별도 시드의 참고 결과이며 직접 대응 비교로 취급하지 않는다.
- 실제 관측 드래그의 최장 정답321토큰이 닫힐 수 있도록 전후 모두 출력 상한384토큰을 적용한다. 나머지 사람 정답은192토큰 이내다. 완성된 JSON은 즉시 종료한다. 이 상한 변경도 이전 실행과의 조건 차이다.
- 원점수·시작 성공·반복·fallback·지연·고정 검증 CE를 기록한다. Pong은 상대 점수·키 유지·move/sequence·추적 출처도 별도로 출력한다. 판독 실패를0점으로 바꾸지 않는다.
- `input_control_analysis.py`가 Pong 네 판의 원본 관측·trace를 한 ZIP으로 묶어 개별 이미지 요청의429 문제를 줄인다. 미기록 프레임을 생성하지 않는다.

RTX Pro6000, Internet OFF, 최대11시간이다. 모델·브라우저·의존성은 이전 검증 Input을 사용하고 데이터셋은 새 비공개 Dataset으로 분리한다. 실제 제출·GPU 배정·학습 단계는 `.tools/human-input-repair-v1/run-upload.json`, `round-state.json`, `gpu-live.log`를 기준으로 확인한다. 노트북 준비를 학습 시작이나 성능 개선으로 표현하지 않는다.

2026-12-26 10:47:27 UTC에 [새 실행 버전1](https://www.kaggle.com/code/flowkite/gga-human-input-repair-sft)을 API로 제출했다. [비공개 입력 Dataset](https://www.kaggle.com/datasets/flowkite/gga-human-input-repair-v1) 업로드와 준비가 완료됐고, 최초 상태는 QUEUED/GPU 배정 대기였다. 제출 직후 SFT0단계·전후 평가0판이며 실제 시작은 이후 로그로 확인한다. 읽기 전용 모니터가 완료 후 보고서·최종 체크포인트·Pong 원본 ZIP을 받는다. 자동 재제출은 하지 않는다.

## 실행 도구와 확인 범위

- `scripts.prepare_paddle_rehearsal`: 기존 실제 모델 추적 기록 재사용
- `scripts.prepare_human_input_repair`: 자료 ZIP·소스 해시 고정·노트북 생성
- `scripts.preflight_human_input_repair`: 학습 표현·해시·응답 문법 확인. 녹화 품질 감사·성공 선별 아님
- `scripts.run_human_mixed_sft --root .tools/human-input-repair-v1`: API 업로드·단일 실행 제출
- 같은 명령에 `--monitor`: 읽기 전용 진행 확인·완료 보고서/체크포인트/Pong 원본 자동 수신

관측 해제·부분 해제·드래그·pause 경계·좌표 경계·표집·실제 native 스케줄러의 해제 시각을 포함한 관련14개 테스트가 통과했다. GPU 학습과 실제 게임 개선은 별도 결과로 확인한다.

사용자 요청으로 GPU 배정 대기 중 실행 버전1을 취소했다. API 상태는 CANCEL_ACKNOWLEDGED이며 평가·SFT는 시작되지 않았다. 해당 모니터를 중지했고 자료·코드·노트북은 보존한다. 취소 영수증은 `.tools/human-input-repair-v1/cancel-receipt.json`이다.
