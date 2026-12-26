# Generalist Gaming Agent

사람 플레이 도구는 **[human_play/](human_play/README.md)**에서 별도 관리한다. [Record.cmd](human_play/Record.cmd)로 직접 플레이를 저장하고, [Segment.cmd](human_play/Segment.cmd)로 episode·상황을 나눈 뒤 [Convert.cmd](human_play/Convert.cmd)로 화면·행동열을 변환한다. 원본·분할 근거·변환 자료는 각각 `recordings/`·`annotations/`·`converted/`에 저장하며 Git에서 제외한다. 녹화·변환 경로는 성공 여부를 검사하거나 선별하지 않는다.

[사람 플레이+기존 시연 SFT](docs/human_mixed_sft.md)는 사람 제어 구간1,087개와 기존37게임 시연2,940개를 섞고, 정책1110에서38게임×동일2시드의 학습 전후 실제 플레이를 비교한다. 제출 기록과 실제 학습 단계·평가 완료 수는 해당 문서와 `.tools/human-mixed-sft-v1/round-state.json`의 기록 시각·버전을 기준으로 확인한다.

최신 전체 게임 구성은 [UI 교정·전체 게임 SFT 노트북](kaggle/ui_expansion_learning.ipynb)이다. 실행38종·학습37종, SFT2,940행·검증772행을 사용한다. 실제 학습 모델은 로컬 **Qwen3-VL-4B-Thinking**이며 Internet OFF / RTX Pro6000 환경을 사용한다. [자료 구성](docs/ui_expansion_round.md) · [배포·완료 결과](docs/ui_expansion_kaggle.md).

후속 [분기 교정 SFT](docs/branch_recovery_sft.md)는 같은 동결 모델이 후보 이후에도 직접 플레이한 결과로 교정 정답을 고르고, 기존 사실 궤적·성공 시연·기준 평가를 검증해 재사용한다. PPO는 보류한다. [모델 선택과 구성](docs/branch_sft_round.md) · [별도 계정 실행 안내](docs/ui_expansion_flowkite.md). 실행 상태는 해당 문서와 `.tools/branch-sft-recovery-v1/round-state.json`의 기록 시각·버전을 기준으로 확인한다.

모델 생성 후보의 후속 구성은 [분기 재생 시간 교정·자료 재사용](docs/model_tool_replay_repair.md)이다. 이전 [수집 기록](docs/model_tool_branch_sft.md)의85→105초 예산 불일치를 교정하고, 유효한 후속 행동130행·사실 궤적32판을 재사용한다.8종 집중 교정·37종 복습·38종 실제 평가를 연결하며, 실제 수집·SFT 단계는 `.tools/model-tool-replay-v1/round-state.json`의 기록 시각·버전을 기준으로 확인한다. 준비·회귀 검사 결과와 실제 모델의 학습·성능 결과는 각 보고서에서 구분한다.

기존 [전체 게임 기본 노트북](kaggle/game_learning_pipeline.ipynb)은15종 학습/16종 평가 템플릿이다. 기본 모델 설정은 로컬 Qwen3.5-4B이고, 실제 Kaggle `GGA V1`에 연결되어 학습된 모델은 Qwen3-VL-4B-Thinking이었다. [Kaggle 배포 및 평가 기록](docs/kaggle_gga_v1.md).

모델은 [게임 에이전트 하네스](docs/agent_harness.md)에서 실행한다. 역할·응답 형식·도구 사용법을 시스템 프롬프트로 제공하고, 모든 게임 입력과 보조 도구를 `{"op":"tool","name":...,"args":...}`로 호출한다. main/sub-agent 호출·복귀, 현재 장면에서 가능한 도구, 확대 이미지·좌표 변환, 결과·오류 피드백과 기억을 함께 제공한다. 기본 학습·평가에 같은 하네스를 적용한다.

별도의 [진단 노트북](kaggle/model_execution_harness.ipynb)은 실제 응답·오류·화면을 확인하는 보조 도구다. [진단 사용법](docs/model_harness.md).

## 추가 학습·평가 구성

실험별 상세 상태와 이전 비교 결과는 [실험과 검증 기록](docs/experiments.md)에 모았다.

| 구성 | 확인된 상태 | 안내 |
|---|---|---|
| 사람 플레이 녹화·변환 | 원본·정지 시간·episode 경계·입력 문맥을 보존, 자료는 Git 제외 | [실행·저장 형식](human_play/README.md) |
| 사람 자료 혼합 SFT | 사람1,087개·기존 시연2,940개, 별도 로더로 학습·38게임 비교 | [구성·실행 기록](docs/human_mixed_sft.md) |
| 모델 후보·도구 행동열 | 기록별 재생 시간 복원·무효 baseline 조기 중단, SFT 개선 미확정 | [재생 교정](docs/model_tool_replay_repair.md) · [도구 사용 조사](docs/current_tool_usage_audit.md) |
| UI 교정·독립 게임 성공 시연 |텍스트 버튼6→40/42, Painter 전체 표시·Tower 실제 시작, Diegeist·Phaser 각3학습/2검증 성공 구간 | [최신 ZIP·노트북](docs/ui_expansion_round.md) |
| 다양성·실제 UI 점검 |학습 행82%가 공통 원본, 텍스트 버튼42개 중6개 위치 반환, 별도2게임 오프라인 표시·입력 확인 | [화면·원인·추가 후보](docs/diversity_ui_audit.md) |
| 성공 시연·장르 확장 |시연 공백10개 해결·추가6개, 35종SFT2,682행·검증577행 준비 | [이번 수집 결과·ZIP](docs/genre_collection_round.md) |
| 보유 게임 장르 분류 |최신 등록36개·원본108개, 같은 컬렉션77.8%·학습 대상 시연 공백0개 | [분류 기준·이전 조사](docs/game_genres.md) · [수집 후 분포](docs/genre_collection_round.md) |
| 게임 다양성 확장 | 실행 환경14개 추가·총30개 시작 검사, 새 SFT140행·검증32행, 기존 포함19종1,854행 준비 | [수집 범위·파일](docs/data_diversity.md) |
| 공식 Kaggle 제출 | 정책1110 제출60389549 점수 없음·원인 미확정, 같은 Qwen의 공개 RPC 검사 정상 | [제출 기록](docs/official_submission.md) |
| 공통 게임 기반 점수 추정 | 시작·판독기 교정3게임 재검증, 점수 개선 미확인·off_line 시간 상한으로 미완료 | [기존 결과](docs/score_estimate.md) · [교정 비교](docs/repaired_comparison.md) |
| 실패 원인 조사 | UI 오검출·반복 경고 손실·입력 의미 차이 확인, 동일 첫1분의3게임 점수는 전후 동일 | [증거·학습 범위](docs/failure_cause_audit.md) |
| 수집 최적화·기록 재사용 | SFT284개·검증85개·우열81쌍 준비, 새 GPU 학습 없음 | [검증·사용법](docs/collection_reuse.md) |
| 공개 객체 기반 교정 SFT+PPO | SFT166step·PPO6step·32판 완료, SFT1110 권장 | [결과·구성](docs/grounded_learning.md) · [후속 노트북](kaggle/grounded_budget_pipeline.ipynb) |
| 실제 궤적 분기 학습 | 첫 24판에서 기존 그룹 PPO 대비 개선 없음 | [결과](docs/branch_learning_results.md) · [노트북](kaggle/branch_learning_pipeline.ipynb) |
| 자동 제어기를 보존한 도구 학습 | SFT 정책944 저장, 장기 PPO 재개 보류 | [구성](docs/tool_learning.md) |
| 문맥·입력 교정 | 최종 4판 오류0회, 일관된 성능 회복 미확인 | [진단](docs/context_trace_results.md) |
| 범용 상호작용 하네스 후보 | 실제 64판에서 전체 퇴행, 기본 하네스 유지 | [결과](docs/interaction_harness_results.md) |
| 평가 병렬 실행 | 처리량 증가와 게임별 퇴행을 함께 확인 | [결과](docs/evaluation_throughput_results.md) |

## 기본 15게임 템플릿 실행 흐름

아래는 기본 노트북 템플릿의 동작이다. Kaggle 버전4 실험은 [11시간 구성](docs/long_training.md)과 확장 Dataset을 사용했다.

1. **지도학습부터:**연결한 시연을 모두 섞어 공용 LoRA를 SFT 2epoch 학습한다. main/sub-agent·도구 호출·반환 후 행동의 정답 응답에 CE loss를 적용한다. 게임별 표집량을 균형 있게 맞춘다.
2. **체크포인트 저장:**10optimizer step마다, 각 epoch 끝과 SFT 완료 시 adapter·optimizer·RNG·학습 위치를 저장한다. PPO는 기본 실행하지 않는다.
3. **실제 플레이 분석:**학습한 모델로16게임(평가 전용 Cavebots 포함)×2시드를 플레이해 점수·시작·유효 행동·skip·fallback 원인·도구·지연·화면을 확인한다. 기존 bundle의 지도 정답은7게임분이며, 나머지8게임은 아직 지도 정답이 없다.

SFT 평가 후 `TRAINING_STAGE='ppo'`와 저장한 `INITIAL_CHECKPOINT`를 새 출력 경로에 지정하면15게임×4후보를 생성해 공동 PPO로 이어갈 수 있다. `sft_ppo`는 SFT 후 PPO까지 연속 실행한다.

## 기본 15게임 템플릿의 Kaggle 입력

- [노트북](kaggle/game_learning_pipeline.ipynb)
- 실행 자산 `.tools/game-pipeline-v1/game-runtime.zip` — 학습15종+평가 전용1종, 코드와 점수 판독기 포함
- 기존 GGA data bundle — 초기 SFT 자료. 기존 업로드를 그대로 사용
- `.tools/kaggle-offline-wheels/bitsandbytes-0.51.0-py3-none-manylinux_2_24_x86_64.whl` — 약50MB. Input에 직접 연결하면 노트북이 SHA를 확인하고 이 패키지만 설치
- `.tools/kaggle-playwright-offline/playwright-offline-flat.zip` — Python3.13 Linux용 Playwright·greenlet wheel과 펼쳐진 Chromium Headless Shell·FFmpeg. 기존 playwright-offline.zip과 Kaggle이 풀어 둔 입력도 지원. Input에 연결하면 파일별 SHA 검증·오프라인 설치·브라우저 검사를 실행
- `.tools/kaggle-chromium-system-libs/chromium-system-libs.zip` — Chromium의 누락된 ATK·AT-SPI·XComposite 라이브러리와 Xi/Xfixes 하위 의존성. 필요한 것만 working에 복사하고 브라우저 프로세스의 검색 경로로 연결
- 로컬 Qwen 모델 Dataset

[설정·저장·재개·검증 범위](docs/game_pipeline.md). 기본은 SFT 후 평가32판이며, 학습 전 모델 평가는 생략한다. 결과는 `/kaggle/working/gga-sft-results`에 저장한다. 실제 Qwen GPU SFT와 점수 개선은 로컬에서 실행·검증하지 않았다. 이전 모델1474 가중치는 로컬에 없어 기본은 명시적인 fresh/base이며 정책71 유지나 이전 학습 재개라고 주장하지 않는다.

## 현재 파일 구조

| 경로 | 용도 |
|---|---|
| `kaggle/ui_expansion_learning.ipynb` | 확장38종 평가·37종 SFT |
| `kaggle/ui_expansion_flowkite.ipynb` | 별도 계정의 독립 입력 구성 |
| `kaggle/branch_recovery_sft.ipynb` | 모델 직접 후속 분기 수집·SFT |
| `kaggle/game_learning_pipeline.ipynb` | 기본15종 학습·16종 평가 템플릿 |
| `kaggle/agent_runtime.py` | 모델에 제공할 프롬프트·도구 설명·crop/help·실행 루프 |
| `kaggle/model_execution_harness.ipynb` | 학습 전 모델·프롬프트·실행기 A/B 진단 |
| `kaggle/model_harness.py` | backend·응답 trace·공개 화면·실제 입력·보고서 |
| `kaggle/game_pipeline.py` | 생성·공동 학습·평가 제어 |
| `kaggle/pipeline_policy.py` | 오프라인 공용 모델과 streaming CE/PPO |
| `kaggle/sft_stage.py` | 게임 균형 SFT·주기 저장·학습 위치 재개 |
| `config/game_pipeline.json` | 게임·시드·예산·KL 조건 |
| `docs/experiments.md` | 추가 학습·평가의 상태와 실제 결과 |
| `scripts/build_game_pipeline.py` | 오프라인 실행 자산 ZIP·노트북 재생성 |
| `training/`, `submission/`, `generalist-gaming-agent/` | 재사용하는 실행기·도구·보상·공식 입력 규약 |
| `tests/` | 실행·학습·데이터 검증 |
| `archive/2026-12-22/` | 이전 HANDOFF·실험 문서·SFT 전용 노트북 |

기존 코드·설정·데이터·원격 결과 기록은 재현을 위해 보존한다. 이전 문서의 실행 중 주장과 D: 경로는 현재 상태로 사용하지 않는다. 현재 컴퓨터의 작업 루트는 `C:\Users\HOME\Documents\GitHub\Generalist-Gaming-Agent`다.

수집 toolkit은 `data/Start.cmd`와 [안내](docs/PORTABLE_COLLECTOR.md)를 유지한다. 학습 노트북은 수집기를 자동 시작하지 않는다. 모델·원본 데이터·생성 결과는 Git에 포함하지 않는다.
