# Generalist Gaming Agent

주 실행 파일은 [전체 게임 학습 노트북](kaggle/game_learning_pipeline.ipynb)이다. 기본 모델 설정은 로컬 Qwen3.5-4B이며 Internet OFF / RTX Pro6000 환경을 사용한다. 실제 Kaggle `GGA V1`에 연결되어 학습된 모델은 **Qwen3-VL-4B-Thinking**이다. 해당 노트북 재평가에는 이 모델과 정책258 가중치를 그대로 사용한다. [Kaggle 배포 및 평가 기록](docs/kaggle_gga_v1.md).

모델은 [게임 에이전트 하네스](docs/agent_harness.md)에서 실행한다. 역할·응답 형식·도구 사용법을 시스템 프롬프트로 제공하고, 모든 게임 입력과 보조 도구를 `{"op":"tool","name":...,"args":...}`로 호출한다. main/sub-agent 호출·복귀, 현재 장면에서 가능한 도구, 확대 이미지·좌표 변환, 결과·오류 피드백과 기억을 함께 제공한다. 기본 학습·평가에 같은 하네스를 적용한다.

별도의 [진단 노트북](kaggle/model_execution_harness.ipynb)은 실제 응답·오류·화면을 확인하는 보조 도구다. [진단 사용법](docs/model_harness.md).

## 추가 학습·평가 구성

실험별 상세 상태와 이전 비교 결과는 [실험과 검증 기록](docs/experiments.md)에 모았다.

| 구성 | 확인된 상태 | 안내 |
|---|---|---|
| 공개 객체 기반 교정 SFT+PPO | 학습·32판 비교 결과 미확정 | [구성](docs/grounded_learning.md) · [노트북](kaggle/grounded_learning_pipeline.ipynb) |
| 실제 궤적 분기 학습 | 첫 24판에서 기존 그룹 PPO 대비 개선 없음 | [결과](docs/branch_learning_results.md) · [노트북](kaggle/branch_learning_pipeline.ipynb) |
| 자동 제어기를 보존한 도구 학습 | SFT 정책944 저장, 장기 PPO 재개 보류 | [구성](docs/tool_learning.md) |
| 문맥·입력 교정 | 최종 4판 오류0회, 일관된 성능 회복 미확인 | [진단](docs/context_trace_results.md) |
| 범용 상호작용 하네스 후보 | 실제 64판에서 전체 퇴행, 기본 하네스 유지 | [결과](docs/interaction_harness_results.md) |
| 평가 병렬 실행 | 처리량 증가와 게임별 퇴행을 함께 확인 | [결과](docs/evaluation_throughput_results.md) |

## 기본 실행 흐름

아래는 기본 노트북 템플릿의 동작이다. Kaggle 버전4 실험은 [11시간 구성](docs/long_training.md)과 확장 Dataset을 사용했다.

1. **지도학습부터:**연결한 시연을 모두 섞어 공용 LoRA를 SFT 2epoch 학습한다. main/sub-agent·도구 호출·반환 후 행동의 정답 응답에 CE loss를 적용한다. 게임별 표집량을 균형 있게 맞춘다.
2. **체크포인트 저장:**10optimizer step마다, 각 epoch 끝과 SFT 완료 시 adapter·optimizer·RNG·학습 위치를 저장한다. PPO는 기본 실행하지 않는다.
3. **실제 플레이 분석:**학습한 모델로16게임(평가 전용 Cavebots 포함)×2시드를 플레이해 점수·시작·유효 행동·skip·fallback 원인·도구·지연·화면을 확인한다. 기존 bundle의 지도 정답은7게임분이며, 나머지8게임은 아직 지도 정답이 없다.

SFT 평가 후 `TRAINING_STAGE='ppo'`와 저장한 `INITIAL_CHECKPOINT`를 새 출력 경로에 지정하면15게임×4후보를 생성해 공동 PPO로 이어갈 수 있다. `sft_ppo`는 SFT 후 PPO까지 연속 실행한다.

## Kaggle에 연결할 것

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
| `kaggle/game_learning_pipeline.ipynb` | 주 실행 노트북 |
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
