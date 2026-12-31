# 게임별 조작·결과 자료를 사용한 혼합 SFT

**완료:** 버전1은2epoch·882/882step와 전후168판을 완료해 정책1992를 저장했다. [고정 검증 loss·실제 점수·Tower 배치/처치 trace 점검](game_outcome_sft_audit.md)을 확인한다. 아래 제출 직후 QUEUED 기록은 이력이며 현재 대기 중이라는 의미가 아니다. 기본 정책 자동 교체와 PPO는 보류한다.

사용자 요청에 따라 새 사람 자료로 기존 사람 actor를 교체하고, 기존 37게임 시연과 섞어 Kaggle SFT와 전후 비교를 실행한다. **PPO는 보류**하며 이 실행기는 PPO 경로를 허용하지 않는다. 실제 제출·배정·SFT 단계는 `.tools/game-outcome-sft-v2/run-upload.json`, `round-state.json`의 버전과 확인 시각으로 판단한다. 아래 구성 자체가 제출·학습 완료를 의미하지 않는다.

**실제 제출:** 2026-12-27 05:36:44 UTC, [GGA Outcome Human SFT](https://www.kaggle.com/code/flowkite/gga-outcome-human-sft) 버전1. 새 비공개 Input 업로드·처리를 마친 뒤 제출했고, 제출 직후 API는 `QUEUED`, 오류 없음, SFT0단계·실제 평가0판을 반환했다. RTX Pro6000 / Internet OFF / 최대39,600초다. 이후 상태는 위 영수증·API 상태 확인 시각을 기준으로 갱신하며 배정 대기를 모델 로딩/학습 시작으로 세지 않는다. 최종28개 관련 검사·3,525개 학습 출처/문법·306개 고정 loss 자료·112개 긴 요청의 CPU 토큰 추산·새 별도 프로세스 초기화를 통과했다. API 조회·완료 산출물 수신 전용 모니터를 별도 hidden 프로세스로 실행했다.

## 고정한 학습 구성

- 시작 가중치: 검증된 정책1110, trainable SHA256 `a629b2d4ae0835661ee4a9dbe731a7afb93dbadff3b4c654f6b284e8fedc5a4d`. 이전 완전 비교에서 기본 정책으로 선택된 모델이며, Tower 반복 퇴행이 남은 정책1731은 별도로 보존한다. optimizer는 새로 초기화한다.
- 새 사람 actor: `human_play/sft/game-outcomes-v4/actor`의 학습585개·검증151개. 기존 `curated-learning-v3/actor`는 이번 학습에 넣지 않는다.
- 기존 시연: `.tools/ui-expansion-training-v1/data`의 37게임2,940행을 모두 유지한다. 합계 **3,525개/epoch, 2epoch, 예정882 optimizer step**이다. 배치8, learning rate2e-6, language LoRA rank8/NF4, 출력512token, 문맥8192token, 이미지당 최대65,536pixel이다.
- 일반 관찰 조작1.0, 모호한 초점 이동 복원·국소 이동0.5, Tower 관측 대기0.25. 실제 손실은 `sum(source_weight * row_mean_assistant_CE) / sum(source_weight)`다. 기존 updater의 token-count 분모와 맞추기 위해 내부 weight는 source_weight/응답 token 수로 변환한다. CPU의 실제 production updater 수치 검사로 길이 편향·가중치 적용을 확인한다.
- Tower 사람·기존 시연의 추가3배 복습을 제거한다. 이번에는 OCR·상대 움직임 보조 자료나 추가 tracking 복습을 혼합하지 않아, 사람 actor 교체+기존 시연의 효과를 확인한다. 기존 시연에 실제 기록된 도구·하위 에이전트 정답은 유지한다.
- RTX Pro6000 1장, Internet OFF, 최대11시간. 25update마다 완전한 adapter·optimizer·RNG를 저장하며 학습 후 검증·실제 평가용4시간을 예약한다. 10단계마다 모두 보존하면 중간 체크포인트만 약17.7GB가 필요하므로, 이번2epoch 실행은25단계 주기로 약7.1GB까지 줄인다. 과거 실행이나 원본 체크포인트를 삭제하지 않는다. 시간 제한 때문에 끝까지 학습하지 못하면 `sft_training_complete=false`로 보고한다.

## loss 비교

학습 전후 **동일한 고정 요청·정답**으로 CE를 계산한다. 게임·자료 출처·검증 성격별 N/CE와 action 선택·좌표·인자·memory·문법/EOS의 token CE와 example CE를 남긴다. 평균을 낼 때 학습 진단과 검증을 한 값으로 섞지 않는다. 자료에 없는 memory/좌표 필드는 0점으로 만들지 않고 해당 없음으로 남긴다.

1. 새 사람 검증151개: Tower는 녹화 분리, 나머지는 같은 녹화의 시도 또는 시간 블록 분리라는 한계를 유지한다.
2. 기존 시연의 validation에는 **16게임**만 있어 게임당 고정4개를 사용한다. 37게임 학습이 곧 37게임 별도 검증이라는 뜻은 아니다.
3. 예전 별도 시드 loss 자료106개 중 실제 후속 검증이 없는 도구 조회/노트 교정26개와, 현재 학습 정답 ID와 겹친8개를 빼고72개를 재사용한다.
4. 학습과 같은 화면이 있는 항목은 `shared-pixels-diagnostic`으로 구분한다. 별도 검증 정답이 없는 게임은 현재 학습 자료의 고정 probe를 `train-diagnostic-not-validation`으로 보고한다. 새 검증으로 재명명하지 않고 모델 선택 기준으로도 쓰지 않는다. Cavebots는 실제 플레이 평가 전용이며 지도 정답이 없어 loss를 만들지 않는다.

원본 사람 자료 일부는 앞선 정책1731 학습에 사용됐다. 이번 학습은1110에서 새로 시작하지만 그 자료를 미래의 독립 벤치마크로 설명하지 않는다. 시작·진행 실제 성능은 아래 새 시드 비교로 확인한다.

## 실제 게임 비교

학습 전후 동일한 하네스·자동 제어기·해상도·게임 시드·모델 sampling seed·실시간 예산을 사용한다. 전체38게임×2시드×전후=152판에 Tower·Target 각 추가4시드×전후=16판, **총168판**을 계획한다. 전체 시드는2945101/2945102, 집중 시드는2945201~2945204다. 학습 데이터 시드와 겹치면 실행을 거부한다.

게임별 원점수·유효한 대응 정규화 점수·시작 성공·반복 행동·fallback·입력 거부·도구 사용·추론 지연을 비교한다. Tower는 타워 배치·웨이브 진입·처치 점수를 함께 확인한다. Target은 native 판독기가 제공하는 명중·실패 정보와 실제 입력 trace를 보존하며 없는 항목은 null로 둔다. 원점수 누락을0점으로 바꾸지 않는다. 각 게임6시드인 Tower·Target 비교도 통계적 우위를 보장하는 표본은 아니다. 공식 Kaggle 대회 점수는 아니다.

출력은 `/kaggle/working/gga-outcome-sft-results/`에 저장한다.

| 파일 | 내용 |
|---|---|
| `training-plan.json`, `sft-progress.json`, `sft-training.json` | 실제 학습 출처·가중치·진행 loss·예정/완료 단계 |
| `fixed-loss-cases.json` | 시작 전에 고정한 ID·게임·출처·검증 성격 |
| `validation-before-sft.json`, `validation-after-sft.json` | 실제 teacher-forced 행별·필드별 CE |
| `loss-comparison.json`, `.md` | 게임·출처·검증 성격별 loss 전후 |
| `comparison.json`, `analysis.md`, `.html` | 전체38게임 실제 플레이 전후 |
| `focused/comparison.json`, `focus-control-analysis.json` | Tower·Target 추가 시드 및 실제 제어 결과 |
| `focus-original-observations.zip` | Tower·Target 원본 화면·행동·판독 trace |
| `checkpoints/sft-final/` | 실제 최종 adapter·optimizer·RNG·manifest |

## 실행과 보존

새 노트북은 `kaggle/game_outcome_sft.ipynb`, 실행기는 `kaggle/game_outcome_cycle.py`다. `.tools/game-outcome-sft-v2/`에 exact source를 고정한 controller·배포 notebook·Input ZIP·검사·API 영수증을 둔다. 입력은 ZIP 또는 Kaggle이 펼친 폴더 모두 marker SHA와 모든 내부 파일 SHA를 확인한다. 모델·라이브러리·브라우저는 기존 연결된 오프라인 Input을 사용한다. API 인증 정보는 notebook·Dataset에 넣지 않는다.

API 대상은 `flowkite/gga-outcome-human-sft`, 비공개 Dataset은 `flowkite/gga-outcome-human-input-v2`다. 이전 노트북을 변경하거나 취소하지 않고 별도 slug로 한 번만 제출한다. mutation intent와 영수증이 있으면 자동 중복 제출을 거부한다. 로컬 준비v1은 별도 검증 ID 중복을 발견한 미제출 산출물로 보존했다.

```powershell
python -m scripts.prepare_game_outcome_sft
python -m scripts.preflight_game_outcome_sft
python -m scripts.run_game_outcome_sft
python -m scripts.run_game_outcome_sft --monitor
```

처음 명령은 기존 배포가 있으면 덮어쓰지 않는다. 검사에 통과한 concrete notebook만 업로드한다. 깨끗한 별도 worker의 runtime bootstrap·자료 로더와 전체 정답 문법을 검사한다. 로컬 CPU에는 torchvision/video processor가 없어, 새 Memory 전체와 게임/출처별 긴 요청은 저장된 PIL 이미지 처리기·동일 tokenizer/chat template로 이미지 grid token 수와 문맥 크기를 추산한다. Linux의 전체 모델 processor를 로컬에서 검증했다고 주장하지 않으며 실제 worker는 업데이트 전에 진짜 processor로 고정 검증을 처리한다. 실행 결과·최종 체크포인트는 완료 뒤 API로 받고 파일별 SHA를 확인한다.
