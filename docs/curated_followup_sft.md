# 평가 완료 후 정제 사람·상대 움직임 SFT

**완료:** 버전3은621/621단계·전후168판을 마쳤다. [검증 loss·실제 점수·Tower 실패 원인](curated_followup_results.md)을 확인한다. 아래 초기 제출·실패·수정 기록은 이 완료 결과에 이른 이력이며 현재 실행 중이라는 의미가 아니다.

2026-12-26. 사용자가 현재 평가 완료 후 시작 모델을 고르고, 정제한 사람 자료를 기존 시연과 섞어 SFT하며, 실제 Pong·Tower 퇴행을 다시 평가하도록 요청했다. **PPO는 보류한다.** 현재 평가를 중단하거나 그 실행의 코드를 바꾸지 않는다.

## 현재 확인 결과와 재실행

**최신 재실행은 버전3이다.** 2026-12-26 14:40:22 UTC에 제출했고, 최초 상태는 RTX Pro6000 배정 대기·학습 전 평가0판·SFT0단계다. 최신 영수증·상태·출력은 **`.tools/curated-followup-bootstrap-fix-v3/`**를 확인한다.

버전2는 RTX Pro6000을 배정받았고 ZIP/펼친 데이터 검증(333개+3,588개)과38게임 환경 검사까지 통과했다. 그러나 학습 child가 실행 자산 경로를 등록하기 전에 `training.distributed_context`를 import해 `ModuleNotFoundError: training`으로 종료됐다. 모델 로딩·학습 전 평가·SFT까지 진입하지 못했다. 기존 로컬 검사는 저장소 경로가 이미 등록돼 있어 이 문제를 놓쳤다.

실행 자산 초기화를 모든 `training` import보다 앞에 두도록 고쳤다. 저장소 PYTHONPATH와 기존 harness 경로를 제거한 별도 프로세스에서 실제 노트북에 들어갈 실행 파일을 실행해, 배포 runtime의 training 모듈과 학습4,961회 노출분·검증157개를 모두 읽는 검사를 통과했다. 로컬 Windows Torch의 rendezvous는 libuv 미지원으로 실행되지 않아 같은 worker 파일을 직접 새 프로세스로 실행했다. 따라서 이 검사는 GPU 분산 실행이나 모델 로딩을 검증한 것이 아니며, 해당 한계도 `startup-command-check.json`에 기록했다. 관련46개 단위 검사와 최종 자료·노트북 검사가 통과했다.

버전1·2의 실패 로그와 데이터는 보존했고, 선택 모델1110·입력 Dataset·학습량·평가 시드·PPO 보류 조건은 유지했다.

기존 평가는76/76판을 완료했다. 정책1656은 정책1110 대비 유효 점수33게임에서6개 개선·8개 퇴행·19개 동일이었다. 시작 성공은67/76→65/76, 공통 유효 게임의 정규화 평균은0.180976→0.177748, 반복 비율은15.2%→25.0%였다. 이에 따라 **정책1110을 시작 모델로 선택**했고 실제 체크포인트 해시를 확인했다.

후속 버전1은 GPU를 배정받았지만 모델 로딩 전 `AssertionError: curated-learning-v3.zip`으로 종료됐다. Kaggle API의 실제 Input 목록에서 `curated-learning-v3/actor/...`가 확인됐다. Kaggle이 내부 ZIP을 폴더로 펼쳤는데 ZIP 파일 자체를 요구한 것이 원인이다. 학습 전 평가0판·optimizer0단계였으며 데이터나 체크포인트 손상으로 확인된 오류는 아니다.

ZIP이 남아 있으면 기존 ZIP SHA를 검사하고, 자동으로 풀렸으면 외부에서 고정한 actor/auxiliary manifest SHA와 모든 내부 파일 SHA를 검사하도록 고쳤다. 손상된 ZIP이 존재할 때 펼친 폴더로 조용히 우회하지 않는다. 실제 Input 구조를 재현한 검사에서 학습 파일3,588개·기타 입력333개의 해시를 확인했고, 변경된 실제 노트북 설정 셀 실행과 관련44개 테스트를 통과했다.

**버전2를2026-12-26 14:16:31 UTC에 제출했다.** 제출 직후 상태는 QUEUED/GPU 배정 대기이며 SFT0단계다. 선택 모델·데이터·시드·학습량·PPO 보류 조건은 유지하고 기존 Dataset을 재사용했다. 최신 진행은 **`.tools/curated-followup-layout-fix-v2/round-state.json`**, 제출은 같은 폴더의 `run-upload.json`을 확인한다. 버전1과 그 실패 로그는 이전 폴더에 보존한다.

## 실행 연결

기존 [GGA Efficient Model SFT](https://www.kaggle.com/code/flowkite/gga-efficient-model-sft)의 버전1을 API로 확인하며 대기한다. 이 실행은 SFT546단계·정책1656을 저장하고38게임×2시드 평가를 수행 중이다. 12:12:35 UTC에 후속 실행기가 시작됐으며, 그때 확인한 평가 완료 수는43/76판이었다. 제출·모델 선택·학습 시작은 서로 다른 단계다.

후속 실행기는 전체 평가의 COMPLETE 상태와 실제76개 전후 결과를 확인한 뒤 다음 순서로 진행한다.

1. 정책1110과1656을 동일한 완료 평가에서 비교한다. 시작 성공률, 공통 유효 게임의 정규화 점수, 반복 행동 순으로 선택한다. 판독 실패를0점으로 바꾸지 않는다.
2. 선택한 체크포인트의 모든 파일 SHA와 보고서의 실제 가중치 해시를 대조한다.
3. 선택 모델·정제 데이터·관측 상대 자료를 비공개 Input으로 묶고 구체적인 노트북을 생성한다.
4. 최종 파일·출처·문법·split 검사를 다시 통과한 경우에만 새 SFT를 한 번 제출한다.
5. 완료 후 비교 보고서·체크포인트·Pong/Tower 원본 관측 ZIP을 받는다.

API 호출만 사용한다. 브라우저·공식 대회 제출·기존 실행 취소는 하지 않는다. 업로드/실행 intent와 영수증으로 중복 제출을 막고, 변조된 소스·불완전한 평가·실패한 검사는 실행을 차단한다. 사용한 노트북 기반과 새 핵심 모듈6개는 `.tools/curated-followup-sft-v1/`에 복사해 고정했다.

후속 Kaggle 대상은 `flowkite/gga-curated-human-opponent-sft`, 비공개 Input은 `flowkite/gga-curated-followup-input-v1`이다. 실제 제출 여부는 `run-upload.json`으로 확인한다. 문서에 대상 이름이 있다는 이유로 제출·GPU 배정이 완료된 것으로 보지 않는다.

## 학습 자료와 조건

| 출처 | 고유 행 | 학습 노출 |
|---|---:|---:|
| 기존37게임 시연 | 2,940 | 2,940 |
| 정제 사람10게임 행동 | 1,289 | 1,289 |
| 정제 OCR 판독 | 144 | 144 |
| 상대 패들 움직임 예측 | 140 | 140 |
| 실제 모델의 정상 추적 시연 | 41 | 82 |
| 기존/사람 Tower 추가 복습 | 위 출처와 중복 | 366 |
| 합계 | **4,554** | **4,961** |

예정1epoch·batch8·621 optimizer step, 학습률2e-6이다. OCR와 상대 움직임 예측은 실제 supervised loss의 가중치를0.25로 적용하고 다른 자료는1.0이다. 복제 노출 수를 고유 시연 수로 세지 않는다. Tower는 실제로 존재하는128개 기존 시연과55개 정제 사람 입력을 추가 복습하며, 실패 클릭에 새 좌표를 임의로 붙이지 않는다.

모델은 기존 Qwen3-VL-4B-Thinking 언어 LoRA를 사용한다. RTX Pro6000·Internet OFF·최대11시간, 출력 상한512토큰, 추론 시 기존 자동 제어기를 유지한다. 학습 후 평가에4시간을 남기도록 SFT 중단 시각을 둔다. GPU 기한이나 드라이버 문제로 완주하지 못하면 부분 체크포인트와 실제 진행 수를 남긴다.

## Pong 상대방 자료의 의미

기존 사람 녹화에서 이미 보이는 오른쪽 상대 패들과 공의 위치를 기존 public-pixel 판독기로 읽었다. 이전·현재 이미지만 모델 입력으로 주고, 약0.2초 뒤의 관측된 상대 패들 위치/방향을 coach의 짧은 예측 정답으로 만들었다. 미래 이미지는 입력에 넣지 않았다.

- 아래 이동48개·위 이동48개·거의 정지44개, 총140개다.
- 장면을 읽지 못한7구간과 공의 큰 위치 불연속/리셋 의심28구간은 건너뛰었다.
- 두 입력 프레임이 미래 정답 프레임보다 앞서는지, 실제 이미지 이름이 그 프레임과 같은지 검사한다.
- 상대의 실제 키 입력은 기록되지 않았다. 따라서 행동 BC·사람 도구 사용·native 검증 또는 PPO 경험으로 표시하지 않는다.
- 화면을 좌우 반전하거나 상대의 동작을 내 패들의 입력으로 무조건 바꾸지 않는다. 이번 자료는 상대 반응의 시각적 예측을 보완하는 보조 학습이다.

실제로 정상 작동한 모델의 `track_paddle`41개를2회 복습해 도구 선택 경로도 유지한다. 혼합 SFT 전후 비교는 전체 혼합의 효과이며, 상대 자료만의 기여를 분리한 A/B 실험은 아니다.

## 실제 성능 비교

1. 새 시드2925101·2925102에서38게임을 학습 전후 각각76판 평가한다.
2. Pong·Tower에는 새 시드2925201~2925204를 추가해 전후 각각8판을 더 수행한다.
3. 총168판은 같은 GPU·하네스·토큰 상한·제어기·시간·샘플링 조건으로 대응 비교한다. 모델 선택에 사용한 시드는 다시 쓰지 않는다.
4. 고정 검증은 기존 시연64개·정제 사람70개·OCR23개, 총157개다. 출처별·역할별 CE를 구분해 기록한다. 상대 자료에는 독립 검증 녹화가 없어 held-out 성능으로 주장하지 않는다.

Pong은 내 점수뿐 아니라 native 상대 점수, 실제 move/sequence/추적 도구, 반복·입력 거부·지연도 본다. Tower는 시작 여부, native 최대 타워 수·웨이브·kill points를 나눠 기록해 버튼 실패와 배치/진행 실패를 구분한다. 원본 관측과 trace를 ZIP으로 묶어 사후 확인할 수 있게 한다. 숨겨진 이벤트나 공 접촉 횟수를 만들어 넣지 않는다.

## 파일과 상태

- [후속 실행기](../scripts/continue_curated_followup.py), [노트북 준비](../scripts/prepare_curated_followup.py)
- [상대 관측 자료 생성](../scripts/prepare_opponent_aux.py), [SFT·실제 평가](../kaggle/curated_followup_cycle.py)
- [최종 검사](../scripts/preflight_curated_followup.py)
- [펼친 ZIP 검증](../kaggle/followup_input.py), [버전2 준비·재현 검사](../scripts/repair_curated_followup_layout.py), [버전2 단일 제출·모니터](../scripts/run_curated_layout_fix.py)
- [실행기 초기화 교정·별도 프로세스 검사](../scripts/repair_curated_bootstrap.py), [버전3 제출·모니터](../scripts/run_curated_bootstrap_fix.py)
- `.tools/curated-followup-sft-v1/preparation-check.json`: 실제 자료·문법·노트북 컴파일 검사 통과. 준비 때의 정책1110 값은 검사 fixture이며 최종 선택이 아니다.
- `continuation-state.json`: 현재 대기/선택/제출/실패 단계.
- `selection.json`: 완료 평가 후에만 기록하는 실제 선택.
- `run-upload.json`, `round-state.json`: 새 Kaggle 제출과 실제 학습/평가 진행.
- `output/comparison.json`, `output/focused/comparison.json`, `output/focus-control-analysis.json`: 전체·집중 비교.

위 원래 실행 폴더의 버전1과 버전2는 종료됐다. 최신 버전3의 `output/`·`round-state.json`은 `.tools/curated-followup-bootstrap-fix-v3/` 아래에 저장한다. 이전 버전2 자료는 `.tools/curated-followup-layout-fix-v2/`에 남긴다.

관련37개 단위 검사가 통과했다. 후속 실행기는 이 컴퓨터의 로컬 프로세스로 대기하며, 컴퓨터가 꺼지거나 프로세스가 종료되면 자동 진행도 멈춘다. 이 경우 상태와 intent를 확인한 뒤 재개하며 같은 GPU 실행을 임의로 중복 제출하지 않는다.
