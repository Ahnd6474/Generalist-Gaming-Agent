# Generalist Gaming Agent

공개 게임 화면과 조작 설명을 받아 모델이 입력·도구·하위 에이전트 호출을 선택하는 학습·평가 프로젝트다. 기본 실행 경로는 [모델 소유 행동 하네스](docs/model_owned_actions.md)이며, 과거 자동 제어기를 포함한 점수와 구분한다.

후속 구성은 [정책230601 추가3라운드 PPO](docs/credit_long_ppo.md)다. 매 업데이트37게임·98판·전체 유효 호출을 유지하며 체크포인트·optimizer·critic·신호 통계·replay를 검증해 세션 간 이어간다. 기존3개·새3개 시드의4게임24판으로 비교한다. 실제 실행 단계는 `.tools/credit-long-ppo-v1/continuation-status.json`과 각 세션의 기록 시각·버전이 일치하는 영수증·로그를 확인한다.

앞선 [조회 귀속·Memory 교정 결과](docs/verified_call_credit.md#완료-결과), [저비용 신호 결과](docs/low_compute_signal_quality.md#후속-완료-결과), [전체 게임 PPO 결과](docs/outcome_cost_ppo_results.md)는 별도 보고서에 보존했다. 일부 게임의 회복과 전체 점수 퇴행을 구분하며 자동 모델 승격이나 새 학습 완료를 코드 준비만으로 주장하지 않는다.

실행 방법과 설정은 [파이프라인 안내](docs/game_pipeline.md), 완료·중단·재개 결과는 [실험 기록](docs/experiments.md)에 모았다. 각 보고서의 모델 번호·계정·시드·시간 조건을 확인하며 서로 다른 하네스·배속의 점수를 직접 비교하지 않는다.

## 실행 경로

| 목적 | 실행 파일 | 설명 |
|---|---|---|
| 정책230601 연속3라운드 PPO | [credit_long_ppo.ipynb](kaggle/credit_long_ppo.ipynb) | [세션 인계·평가 조건](docs/credit_long_ppo.md) |
| 조회·Memory 보상 귀속 | [verified_credit_ppo.ipynb](kaggle/verified_credit_ppo.ipynb) | [귀속 기준·실제 결과](docs/verified_call_credit.md) |
| 전체 배치·신호 진단 | [full_buffer_ppo.ipynb](kaggle/full_buffer_ppo.ipynb) · [signal_quality_ppo.ipynb](kaggle/signal_quality_ppo.ipynb) | [배치 안정성](docs/ppo_batch_stability.md) · [신호 품질](docs/low_compute_signal_quality.md) |
| 전체 게임 PPO·potential·seed replay | [outcome_cost_ppo.ipynb](kaggle/outcome_cost_ppo.ipynb) | [보상·수집·저장 조건](docs/outcome_cost_ppo.md) |
| 순차 MC PPO·재개 | [sequential_mc_ppo.ipynb](kaggle/sequential_mc_ppo.ipynb) | [전체 게임 순차 실행](docs/sequential_mc_ppo.md) · [공간 복구](docs/sequential_ppo_storage_recovery.md) |
| 게임 균형·main 사슬 SFT | [balanced_chain_sft.ipynb](kaggle/balanced_chain_sft.ipynb) · [chain_replay_repair_sft.ipynb](kaggle/chain_replay_repair_sft.ipynb) | [균형 학습](docs/balanced_chain_sft.md) · [엄격한 재생 복구](docs/chain_replay_repair.md) |
| 새 과제 SFT·장기 재개 | [novel_skill_sft.ipynb](kaggle/novel_skill_sft.ipynb) · [novel_skill_long_sft.ipynb](kaggle/novel_skill_long_sft.ipynb) | [완료 결과](docs/novel_skill_sft.md) · [재개 설정](docs/novel_skill_long_sft.md) |
| 사람 자료 혼합 SFT | [human_mixed_sft.ipynb](kaggle/human_mixed_sft.ipynb) | [혼합 학습](docs/human_mixed_sft.md) · [입력 표현 교정](docs/human_input_repair.md) |
| 확장37게임 SFT·38게임 평가 | [ui_expansion_learning.ipynb](kaggle/ui_expansion_learning.ipynb) | [데이터 구성](docs/ui_expansion_round.md) · [실제 결과](docs/ui_expansion_kaggle.md) |
| 기본15게임 템플릿 | [game_learning_pipeline.ipynb](kaggle/game_learning_pipeline.ipynb) | [설정·입력·저장·검증 범위](docs/game_pipeline.md#기본-15게임-템플릿) |
| 모델·하네스 진단 | [model_execution_harness.ipynb](kaggle/model_execution_harness.ipynb) | [진단 안내](docs/model_harness.md) · [문맥 복구](docs/context_recovery_results.md) |

실제 모델은 실험별 로컬 Input으로 연결한다. 최근 Qwen3-VL-4B-Thinking 실행과 기본 템플릿의 Qwen3.5-4B 설정을 구분하고, 정책 번호만으로 다른 모델의 가중치를 재개하지 않는다. 모델·브라우저·wheel·실행 자산의 연결과 고정 SHA는 각 준비 스크립트·manifest를 따른다.

## 사람 플레이와 자료

[human_play/README.md](human_play/README.md)의 [Record.cmd](human_play/Record.cmd) → [Segment.cmd](human_play/Segment.cmd) → [Convert.cmd](human_play/Convert.cmd)로 녹화·상황 분할·형식 변환을 수행한다. 이 기본 경로는 성공 여부로 선별하지 않는다. 이후의 명시적 [정제](docs/human_data_curation.md)·[게임별 결과 단위](docs/game_outcome_data.md)·[Tower 구간 분석](docs/tower_burst_data.md)은 원본과 별도 산출물을 사용한다.

개인 녹화·주석·변환·SFT 자료는 `human_play/recordings/`, `annotations/`, `converted/`, `sft/`에 저장하며 Git에서 제외한다. 모델 가중치·생성 데이터·실험 출력·로컬 인증 정보도 Git에 넣지 않는다. 수집 도구는 `data/Start.cmd`와 [안내](docs/PORTABLE_COLLECTOR.md)를 유지한다.

## 파일 구조

| 경로 | 역할 |
|---|---|
| `kaggle/` | 오프라인 노트북, 하네스, 데이터 로더, SFT/PPO·평가 worker |
| `scripts/` | 묶음 준비·검증·제출·결과 회수·보고 도구 |
| `training/`, `submission/`, `generalist-gaming-agent/` | 공용 실행기·도구·보상·공식 입력 규약 |
| `human_play/` | 사람 플레이 기록·변환·별도 정제 도구 |
| `config/` | 수집 잠금 manifest·게임·실험 설정 |
| `tests/`, `human_play/tests/` | 합성 자료·CPU·명시적 브라우저 회귀 검사 |
| `docs/` | 사용법·설계·실제 측정 결과·감사 자료 |
| `archive/2026-12-22/` | 이전 HANDOFF·실험 문서·전용 노트북 |
| `.tools/`, `runs/` | Git 제외 로컬 준비물·로그·체크포인트·실행 결과 |

작업 루트는 `C:\Users\HOME\Documents\GitHub\Generalist-Gaming-Agent`다. 과거 문서의 D: 경로는 이전 컴퓨터 기록이며 프로젝트 상대 경로로 해석한다. 이전 실행의 중단·재개와 원본 체크포인트 보존 조건은 [프로젝트 지침](AGENTS.md)을 따른다.
